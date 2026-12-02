#!/usr/bin/env python3
"""
audit_power.py
==============
How many audited patients does ``deployment_stream.py``'s release gate need before it can
tell a worse model from the one it would replace? ::

    python audit_power.py --predictions exp_patient_cutoff/predictions.csv

The gate accepts a retrained model whose audit patient AUROC is no more than ``--margins``
below the champion's, on the same audited patients. Pairs of the phone-trained ``mixed``
models (different seeds, so the two models' scores on one patient are correlated the way
two real models' are) score the phone VALIDATION patients (``patient_cutoff.py``'s saved
scores; no test row is used and no patient is listed). The second model of each pair gets
logit noise, its size solved for, until its AUROC over the whole pool is a chosen ``gap``
below the first one's. Audits of ``k`` patients per chunk after 3 and 6 chunks are then
drawn from the pool (with replacement, ``--prev`` referable) and the gate is applied.

The table is the share of audits on which the gate ACCEPTS the second model. At a gap of
0.04 an acceptance is a mistake; at a negative gap (the challenger is the better model) it
is the right call. The pool is 129 patients, so the gaps are exact for these patients only.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deployment_stream import logit  # noqa: E402

TILES = 40                          # noisy copies of each patient when a gap is solved for and sampled


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank AUROC with ties at half."""
    r = pd.Series(s).rank().to_numpy()
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def patient_matrix(pred: pd.DataFrame, arm: str = "mixed") -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """(labels, {seed: logit patient scores}) of the validation patients every seed scored."""
    d = pred[(pred["part"] == "val") & (pred["arm"] == arm)]
    g = d[d["gradable"].astype(bool)]
    s = g.groupby(["seed", "patient"])["p"].max().unstack("seed")
    t = d.groupby("patient")["truth"].max().reindex(s.index)
    ok = s.notna().all(axis=1) & t.notna()
    return t[ok].astype(int).to_numpy(), {int(k): logit(s.loc[ok, k].to_numpy()) for k in s.columns}


def noise_for_gap(y: np.ndarray, a: np.ndarray, b: np.ndarray, gap: float, rng: np.random.Generator
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Tiled (labels, champion, challenger, achieved gap): noise added to whichever model must
    be worse so that AUROC(champion) - AUROC(challenger) is ``gap`` over the pool."""
    Y, A, B = np.tile(y, TILES), np.tile(a, TILES), np.tile(b, TILES)
    z = rng.normal(size=len(Y))
    worse_b = auroc(Y, A) - auroc(Y, B) < gap
    lo, hi = 0.0, 30.0
    for _ in range(30):
        mid = (lo + hi) / 2
        got = auroc(Y, A) - auroc(Y, B + mid * z) if worse_b else auroc(Y, A + mid * z) - auroc(Y, B)
        if (got < gap) == worse_b:
            lo = mid
        else:
            hi = mid
    if worse_b:
        B = B + lo * z
    else:
        A = A + lo * z
    return Y, A, B, auroc(Y, A) - auroc(Y, B)


def accept_table(y: np.ndarray, scores: Dict[int, np.ndarray], sizes: Sequence[int], chunks: Sequence[int],
                 gaps: Sequence[float], margins: Sequence[float], prev: float, reps: int, seed: int) -> pd.DataFrame:
    """One row per (k, chunk, gap, margin): the share of audits on which the gate accepts."""
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    for gap in gaps:
        pairs = [noise_for_gap(y, scores[i], scores[j], gap, rng) for i, j in itertools.permutations(sorted(scores), 2)]
        for k, t in itertools.product(sizes, chunks):
            diffs: List[float] = []
            n_pos: List[int] = []
            for Y, A, B, _ in pairs:
                pos, neg = np.flatnonzero(Y == 1), np.flatnonzero(Y == 0)
                for _ in range(reps):
                    m = int(rng.binomial(k * t, prev))
                    if m == 0 or m == k * t:
                        continue
                    idx = np.concatenate([rng.choice(pos, m), rng.choice(neg, k * t - m)])
                    diffs.append(auroc(Y[idx], B[idx]) - auroc(Y[idx], A[idx]))
                    n_pos.append(m)
            d = np.asarray(diffs)
            for mg in margins:
                rows.append({"k": k, "chunk": t, "audited": k * t, "referable": float(np.mean(n_pos)), "gap": gap,
                             "achieved": float(np.mean([p[3] for p in pairs])), "margin": mg,
                             "accept": float((d >= -mg).mean()), "sd_diff": float(d.std())})
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="How large an audit does the release gate need?")
    p.add_argument("--predictions", default="exp_patient_cutoff/predictions.csv")
    p.add_argument("--arm", default="mixed")
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 40], help="audited patients per chunk")
    p.add_argument("--chunks", type=int, nargs="+", default=[3, 6])
    p.add_argument("--gaps", type=float, nargs="+", default=[-0.04, 0.0, 0.02, 0.04, 0.06])
    p.add_argument("--margins", type=float, nargs="+", default=[0.02, 0.0])
    p.add_argument("--prev", type=float, default=0.23, help="referable share of the stream's patients")
    p.add_argument("--reps", type=int, default=150, help="audits per model pair")
    p.add_argument("--seed", type=int, default=20261129)
    a = p.parse_args(argv)
    y, scores = patient_matrix(pd.read_csv(a.predictions), a.arm)
    if len(scores) < 2:
        raise SystemExit(f"[fatal] fewer than two {a.arm} seeds in {a.predictions}")
    print(f"{len(y)} validation patients, {int(y.sum())} referable; {len(scores)} models; AUROC "
          + " ".join(f"{auroc(y, s):.3f}" for s in scores.values()))
    t = accept_table(y, scores, a.sizes, a.chunks, a.gaps, a.margins, a.prev, a.reps, a.seed)
    print("achieved gaps: " + " ".join(f"{g:+.2f}->{v:+.3f}" for g, v in t.groupby("gap")["achieved"].mean().items()))
    for mg, d in t.groupby("margin", sort=False):
        print(f"\nshare of audits on which the gate accepts, margin -{mg:g} (columns: true AUROC loss of the challenger):")
        pos = d.groupby(["chunk", "k"])["referable"].mean().round(0).astype(int)
        tb = d.pivot_table(index=["chunk", "k"], columns="gap", values="accept")
        tb.insert(0, "referable", pos)
        print(tb.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nSD of the audit AUROC difference at gap 0: " + " ".join(
        f"k={r.k},chunk {r.chunk}: {r.sd_diff:.3f}" for r in t[(t.gap == 0) & (t.margin == t.margin.iloc[0])].itertuples()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
