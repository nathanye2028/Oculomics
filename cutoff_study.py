#!/usr/bin/env python3
"""
cutoff_study.py
===============
Which cutoff should a retrained model deploy with, when the audit that could set it holds
only a handful of graded patients? A check on the score distributions the models actually
produce, before the labelled arms of ``deployment_stream.py`` are run::

    python cutoff_study.py --predictions exp_patient_cutoff/predictions.csv

It reads the saved per-photo scores of the phone-trained ``mixed`` models on the phone
VALIDATION split (``patient_cutoff.py``'s output; no test row, no patient listed) and
replays them as a deployment: patients drawn from those scores with a small jitter, 107
per chunk, ``--audit`` of them graded per chunk, cumulative. At every chunk three cutoffs
are set on the simulated stream and read against the distribution the stream was drawn
from (so sensitivity and specificity are exact, without held-out noise):

rate        ``deployment_stream.rate_cut``: the cutoff that refers the same share of the
            captured patients as the shipped device does. The shipped device's referrals are
            drawn patient by patient at its sensitivity / specificity on this camera
            (``--champion-sens`` / ``--champion-spec``, the validation operating point of the
            dress rehearsal), independently of the retrained model's scores, so the share
            carries its sampling noise; the cutoff sees the referrals, never a label.
calibrated  ``deployment_stream.calibrated_cut``: Firth-penalised Platt scaling of the
            patient scores on the audited patients, then the highest cutoff at which the
            expected sensitivity over every captured patient reaches ``--target-sens``.
audit       the Weibull position of ``patient_cutoff`` on the audited patients, once
            ``--min-audit-pos`` of them are referable.

The table is the mean and spread of the realised per-patient sensitivity and specificity at
chunks 2, 3, 4 and 6, over the seeds and ``--reps`` streams, with the share of streams whose
specificity fell below 0.6 or whose sensitivity fell below 0.75. Scenarios: ``stationary``
(0.28 referable per chunk, the phone validation rate) and ``step`` (0.13, then 0.40 in
chunks 4-6).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deployment_stream import calibrated_cut, logit, rate_cut  # noqa: E402

CHUNK = 107
SCENARIOS = {"stationary": [0.28] * 6, "step": [0.13] * 3 + [0.40] * 3}


def patient_pools(pred: pd.DataFrame, arm: str = "mixed") -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Per seed, (labels, patient scores) of the validation patients: the highest gradable
    photo, the refer-if-any rule's score."""
    d = pred[(pred["part"] == "val") & (pred["arm"] == arm)]
    out = {}
    for seed, dd in d.groupby("seed"):
        g = dd[dd["gradable"].astype(bool)]
        per = pd.DataFrame({"s": g.groupby("patient")["p"].max(),
                            "t": dd.groupby("patient")["truth"].max()}).dropna()
        out[int(seed)] = (per["t"].astype(int).to_numpy(), per["s"].to_numpy())
    return out


def jitter(s: np.ndarray, bw: float, rng: np.random.Generator) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(logit(s) + rng.normal(0, bw, len(s)))))


def population(pool: Tuple[np.ndarray, np.ndarray], n: int, bw: float, rng: np.random.Generator):
    """A large draw from the pool's smoothed class distributions: (positive, negative scores)."""
    y, s = pool
    return jitter(rng.choice(s[y == 1], n), bw, rng), jitter(rng.choice(s[y == 0], n), bw, rng)


def stream_chunk(pool: Tuple[np.ndarray, np.ndarray], prev: float, n: int, bw: float,
                 rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One chunk of ``n`` patients (labels, scores) at referable rate ``prev``."""
    y0, s0 = pool
    k = rng.binomial(n, prev)
    y = np.concatenate([np.ones(k, int), np.zeros(n - k, int)])
    s = np.concatenate([rng.choice(s0[y0 == 1], k), rng.choice(s0[y0 == 0], n - k)])
    perm = rng.permutation(n)
    return y[perm], jitter(s, bw, rng)[perm]


def study(pools: Dict[int, Tuple[np.ndarray, np.ndarray]], prevs: Sequence[float], audit: int, min_audit_pos: int,
          champion: Tuple[float, float], reps: int, target: float, bw: float, seed: int) -> List[dict]:
    """One row per (pool seed, rep, chunk, rule): the realised sensitivity and specificity."""
    from patient_cutoff import cutoff_at
    rng = np.random.default_rng(seed)
    sens_f, spec_f = champion
    rows = []
    for pseed, pool in pools.items():
        pos_big, neg_big = population(pool, 40_000, bw, rng)
        for rep in range(reps):
            ys, ss, aud_idx, flags = [], [], [], []
            for t, prev in enumerate(prevs, 1):
                y, s = stream_chunk(pool, prev, CHUNK, bw, rng)
                flags.append(rng.random(CHUNK) < np.where(y == 1, sens_f, 1 - spec_f))     # the shipped device's referrals
                aud_idx.append(CHUNK * (t - 1) + rng.choice(CHUNK, audit, replace=False))
                ys.append(y)
                ss.append(s)
                Y, S, idx = np.concatenate(ys), np.concatenate(ss), np.concatenate(aud_idx)
                labels = np.full(len(S), np.nan)
                labels[idx] = Y[idx]
                n_pos = int(Y[idx].sum())
                share = float(np.concatenate(flags).mean())
                cuts = {"rate": rate_cut(S, share), "calibrated": calibrated_cut(S, labels, target),
                        "audit": float(cutoff_at(Y[idx], S[idx], target)) if n_pos >= min_audit_pos else float("nan")}
                for rule, c in cuts.items():
                    if c == c:
                        rows.append({"pool": pseed, "rep": rep, "chunk": t, "rule": rule, "audit_pos": n_pos,
                                     "sens": float((pos_big >= c).mean()), "spec": float((neg_big < c).mean())})
    return rows


def table(rows: List[dict], chunks: Sequence[int]) -> str:
    """Realised sensitivity and specificity per rule at each chunk, as text."""
    d = pd.DataFrame(rows)
    out = []
    for rule in ("rate", "calibrated", "audit"):
        line = f"  {rule:<11}"
        for t in chunks:
            g = d[(d["rule"] == rule) & (d["chunk"] == t)]
            if g.empty:
                line += f"  t{t}: none"
                continue
            line += (f"  t{t} (n={len(g)}, audit referable {g['audit_pos'].mean():.0f}) sens {g['sens'].mean():.2f}"
                     f"+-{g['sens'].std():.2f} spec {g['spec'].mean():.2f}+-{g['spec'].std():.2f} "
                     f"[spec<.60 {100 * (g['spec'] < 0.6).mean():.0f}%, sens<.75 {100 * (g['sens'] < 0.75).mean():.0f}%]")
        out.append(line)
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Which cutoff should a retrained model deploy with, when its audit is small?")
    p.add_argument("--predictions", default="exp_patient_cutoff/predictions.csv",
                   help="patient_cutoff.py's per-photo scores (the phone validation rows of --arm)")
    p.add_argument("--arm", default="mixed")
    p.add_argument("--audit", type=int, nargs="+", default=[10, 15], help="graded audit patients per chunk")
    p.add_argument("--min-audit-pos", type=int, default=8)
    p.add_argument("--target-sens", type=float, default=0.85)
    p.add_argument("--champion-sens", type=float, default=0.806, help="the shipped device on this camera (val rehearsal)")
    p.add_argument("--champion-spec", type=float, default=0.871)
    p.add_argument("--reps", type=int, default=60)
    p.add_argument("--jitter", type=float, default=0.25, help="SD of the logit jitter around the saved scores")
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", default=None, help="also write the rows as a CSV")
    a = p.parse_args(argv)
    pools = patient_pools(pd.read_csv(a.predictions), a.arm)
    if not pools:
        raise SystemExit(f"[fatal] no {a.arm} validation rows in {a.predictions}")
    for seed, (y, s) in pools.items():
        print(f"pool seed {seed}: {len(y)} validation patients, {int(y.sum())} referable")
    frames = []
    for k in a.audit:
        for name, prevs in SCENARIOS.items():
            rows = study(pools, prevs, k, a.min_audit_pos, (a.champion_sens, a.champion_spec), a.reps,
                         a.target_sens, a.jitter, a.seed)
            frames.append(pd.DataFrame(rows).assign(audit=k, scenario=name))
            print(f"\n{name}, {k} audited patients per chunk (mean over {len(pools)} seeds x {a.reps} streams; the "
                  f"rate rule's shipped device: sens {a.champion_sens:.3f} / spec {a.champion_spec:.3f}):")
            print(table(rows, (2, 3, 4, 6)))
    if a.out:
        pd.concat(frames, ignore_index=True).to_csv(a.out, index=False)
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
