#!/usr/bin/env python3
"""
deployment_stream.py
====================
Does the model get better with use -- and does it stay safe while it does? A simulated
deployment: a Canon-trained RetinaReach checkpoint is installed at a phone clinic, and the
clinic's patients arrive in chunks, in order. Between chunks each ARM updates the model its
own way; after every chunk each arm is scored on the same held-out phone patients::

    python deployment_stream.py --ckpt ck_rr_canon/seed0.pt \\
        --reference mixed=ck_phone_mixed/seed0.pt --reference phone=ck_phone_ceiling/seed0.pt \\
        --out exp_stream/seed0                  # GPU, ~1-2 h: both scenarios, every arm
    python deployment_stream.py --summarize exp_stream [--plot]     # mean over seed*/, no GPU

Why
---
A model that "learns by itself" from the photos it screens has no labels to learn from, so
everything it can do without them is a guess about its own mistakes. Two label-free updates
are on record (REPORT 10.8 / 10.10): full AdaBN raises phone AUROC but CUTS sensitivity at
the shipped threshold (the clinic's higher disease rate is normalised away), and shallow
BatchNorm recalibration + the em2 threshold is the best label-free device (sensitivity
0.766 on the camera ladder, still below 0.85). Models that saw phone LABELS rank phone
photos far better (oracle specificity at 0.85 sensitivity: mixed 0.889 vs Canon-only
0.801). This run asks how a deployed model should be allowed to change over time: which
updates improve it, which quietly make it unsafe, and how many grader labels it takes.

The stream
----------
The clinic's patients are the checkpoint's handheld TRAIN split (``--stream-part``; the
checkpoint never saw a phone label), cut into chunks of about ``--chunk-patients``
patients. The held-out patients are the handheld TEST split (``--eval-part``; ``val`` while
settings are being chosen -- the val read is a dress rehearsal, the test read is the
result). Scenarios (``--scenarios``):

stationary        the patients in random order
prevalence_step   the first half of the chunks at ``--low-factor`` x the clinic's referable
                  rate, the second half at whatever is left (~3x higher): an outreach
                  camp becomes a diabetic clinic. Labels build the order and nothing else.

Each ``--orders`` repeat draws a fresh order; the checkpoint seed sets the rest.

The pre-registered lockbox test (REPORT 10.16) was drawn from the old training patients, so
``--exclude-split-file lockbox/split_handheld_lockbox.csv`` is part of every real run
(``run_deployment_stream.sh`` refuses to start without it): its test patients are dropped
from the stream (903 -> 645 patients) and never scored, graded or trained on, and a held-out
split holding any of them is refused. The old test split, development data since 10.16, is
the held-out set.

Arms (``--arms``; every one starts as the device ships: tabletop BN statistics and the
shipped threshold, so all arms are identical at chunk 0)
--------------------------------------------------------------------------------------
frozen             never changes (the locked algorithm, as IDx-DR ships)
adabn              full AdaBN on every capture so far, shipped threshold: the naive
                   label-free self-update
shallow_em2        the first ``--shallow-frac`` of the BN layers recalibrated on every
                   capture so far, threshold re-set by em2 (``retinareach.
                   label_free_threshold``): RetinaReach's current label-free design
shallow_em2_guard  shallow_em2 behind a label-free drift guard. Each new chunk is compared
                   with the captures already accepted, on the tabletop-statistics model's
                   scores (which never change): the EM prevalence estimate (alarm when the
                   difference exceeds ``--guard-z`` patient-bootstrap SEs) and the score
                   distribution (alarm when PSI > ``--guard-psi``). An alarmed chunk is
                   held out of the calibration pool and nothing changes; ``--guard-patience``
                   alarms in a row mean the clinic itself changed, and the pool restarts
                   from the alarmed chunks (re-baseline). A lone odd chunk stays out for good.
selftrain          self-training, the literal "self-learning" model: each chunk's photos
                   pseudo-labelled by the deployed model itself (``--pl-margin`` logits
                   either side of its threshold; the rest unused), then the checkpoint
                   fine-tuned on the Canon training photos it came with (true labels, the
                   developer holds them) plus every pseudo-labelled phone photo so far;
                   em2 threshold. No labels, so no gate: every update ships.
label_random       a grader labels ``--k-train`` random patients of each chunk; the
                   checkpoint is fine-tuned the same way on them; gated release (below)
label_active       the same budget spent on the borderline patients instead: those whose
                   highest photo sits nearest the deployed cutoff (in logits)

The labelled arms also need an AUDIT: ``--k-audit`` random patients per chunk, graded and
never trained on (the same patients for both arms). Two things rest on it:

release   releases are HELD until the audit holds ``--min-audit-pos`` referable patients (and
          one that is not); until then the arm is the shipped device. From then on a
          retrained challenger replaces the champion only if its patient AUROC on the
          audited patients is no more than ``--gate-margin`` below the champion's.
cutoff    (``--cutoff``) a released model refers the same share of the clinic's captured
          patients (without its own training patients) as the shipped device does (``rate``,
          the default; label-free, re-set after every chunk on every capture so far). At a fixed share of the SAME
          patients, sensitivity and specificity rise or fall together. That holds on the
          patients the share was matched on, not on new ones: in the validation rehearsal
          the released models referred up to 12 points fewer held-out patients than the
          shipped device, and sensitivity and specificity moved in opposite directions in
          7 of 35 evaluations (REPORT 10.18). Two label-based cutoffs are
          computed on the same models as diagnostics: ``calibrated`` (Firth-penalised Platt
          scaling of the patient scores on the audited patients, then the highest cutoff at
          which the expected sensitivity over every captured patient reaches
          ``--target-sens``) and ``audit`` (the Weibull position of ``patient_cutoff``, once
          the audit holds ``--min-audit-pos`` referable patients). At 8-17 audited referable
          patients they are far noisier (REPORT 10.18), so they are logged, not deployed.

Training patients never set a cutoff, because a model's own training patients score
optimistically.

Every fine-tune restarts from the checkpoint (no update compounds the last one): AdamW
``--ft-lr``, warm-up + cosine, batches of ``--ft-batch`` with ``--ft-share`` phone photos
(``dr_referable`` balanced within each camera, the mixed recipe), BatchNorm in train mode,
GPU augmentation (random resized crop 0.85-1 + flips on the cached 384 px photo, then
``dataset.DeviceAug``), ``--ft-epochs`` passes over the phone photos within
[``--ft-min-steps``, ``--ft-max-steps``] steps, loss on ``dr_referable`` only. No EMA and
no early stopping: there is no labelled validation set at a clinic.

What is measured
----------------
After each chunk, on the held-out patients (``curve.csv``; ``rule``: the arm's own
``deployed`` threshold, ``shipped``, and ``em2`` from every capture so far; for the labelled
arms also ``rate``, ``calibrated`` and ``audit`` (above); all on the arm's current model): per-patient sensitivity / specificity (refer if any gradable photo
reaches the cutoff; ``referral_outcomes`` counting), patient AUROC and patient
oracle specificity (where these patients' own ROC crosses ``--target-sens``: the ranking,
threshold-free, a ceiling), and the same at image level. Before each update, the chunk's
own patients as the deployed model actually decided them (``prequential.csv``: what the
clinic's patients experienced), with the audited patients counted separately -- the audit
monitor: does a small random audit catch a sensitivity loss, and when? (Wilson upper 95 %
bound below ``--floor``.) ``events.csv``: guard verdicts, gate decisions, pseudo-label
accuracy (read against the true labels for the report; the arm never sees them).
``references.csv``: ``--reference`` checkpoints (phone-only, mixed: every phone training
label at once) on the same held-out patients at their own cutoffs -- the labelled ceiling.

Photos are decoded once into memory (the eval transform's tensors; ``--bank-dtype``), so
every score is exact for float32 and the whole stream runs at GPU speed.

Outputs (``--out``): ``curve.csv``, ``prequential.csv``, ``events.csv``,
``references.csv``, ``run.json``, ``stream_summary.txt``; ``--summarize DIR`` writes
``DIR/stream_summary.txt`` (and ``stream_<scenario>.png`` with ``--plot``).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# torch and the project's modules (which pull in torchvision) are imported where they are
# used, so --summarize and --plot run on any Python with numpy, pandas and matplotlib.

PRIMARY = "dr_referable"
ARMS = ("frozen", "adabn", "shallow_em2", "shallow_em2_guard", "selftrain", "label_random", "label_active")
LABELLED = ("label_random", "label_active")
TRAINED = ("selftrain",) + LABELLED
SCENARIOS = ("stationary", "prevalence_step")
RULES = ("deployed", "shipped", "em2")
LABEL_RULES = ("rate", "calibrated", "audit")       # the labelled arms' cutoff rules; also the --cutoff choices
# (arm, versus): the paired comparisons the summary reads at the last chunk
PAIRS = (("adabn", "frozen"), ("shallow_em2", "frozen"), ("shallow_em2_guard", "shallow_em2"),
         ("selftrain", "shallow_em2"), ("label_random", "frozen"), ("label_random", "selftrain"),
         ("label_active", "label_random"))


# --------------------------------------------------------------------------- #
# Small numeric helpers (numpy only)
# --------------------------------------------------------------------------- #
def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def wilson_upper(x: int, n: int, z: float = 1.645) -> float:
    """One-sided 95 % Wilson upper bound of a proportion x / n (NaN for n = 0)."""
    if n <= 0:
        return float("nan")
    p = x / n
    c = z * z / n
    return float((p + c / 2 + z * math.sqrt(p * (1 - p) / n + c / (4 * n))) / (1 + c))


def derive_seed(*parts) -> int:
    """A reproducible 31-bit seed from ints and strings (no Python hash randomisation)."""
    ints = [p if isinstance(p, (int, np.integer)) else sum((i + 1) * ord(ch) for i, ch in enumerate(str(p)))
            for p in parts]
    return int(np.random.SeedSequence([int(i) % (2 ** 32) for i in ints]).generate_state(1)[0] % (2 ** 31))


# --------------------------------------------------------------------------- #
# Cutoffs for a retrained model
# --------------------------------------------------------------------------- #
def rate_cut(scores: np.ndarray, share: float) -> float:
    """The cutoff that ``share`` of ``scores`` reach: the k-th highest, k = ceil(share * n)
    (at least 1, at most n; NaN scores are left out; NaN when none is left)."""
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    s = s[np.isfinite(s)]
    if not len(s) or not (share == share):
        return float("nan")
    return float(s[int(np.clip(math.ceil(share * len(s) - 1e-9), 1, len(s))) - 1])


def firth_logit(x: np.ndarray, y: np.ndarray, iters: int = 200, tol: float = 1e-8) -> Tuple[float, float]:
    """Firth-penalised logistic regression of ``y`` on ``x`` (Jeffreys prior): (slope,
    intercept). Finite on perfectly separated labels, where maximum likelihood diverges, and
    close to unbiased with a few dozen labels. NaN with fewer than two classes."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    mu, sd = float(x.mean()), float(max(x.std(), 1e-9))
    z = (x - mu) / sd
    X = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        W = np.maximum(p * (1 - p), 1e-9)
        inv = np.linalg.inv(X.T @ (X * W[:, None]) + 1e-9 * np.eye(2))
        h = np.einsum("ij,jk,ik->i", X, inv, X) * W                      # leverages
        step = np.clip(inv @ (X.T @ (y - p + h * (0.5 - p))), -1.0, 1.0)
        w = w + step
        if np.abs(step).max() < tol:
            break
    return float(w[0] / sd), float(w[1] - w[0] * mu / sd)


def calibrated_cut(scores: np.ndarray, labels: np.ndarray, target_sens: float) -> float:
    """A cutoff placed on every scored patient from the few that are labelled (the audit).

    ``scores`` one per patient, ``labels`` 0 / 1 for the audited ones and NaN for the rest.
    The audited labels calibrate the scores (:func:`firth_logit` on their logits); the others
    get that calibrated probability as a soft label, the audited ones their true label, and
    the cutoff is the highest at which the expected sensitivity over all of them reaches
    ``target_sens``. NaN while the audit holds one class or calibrates backwards (a slope
    <= 0: a noisy handful; not an operating point)."""
    from retinareach import expected_sensitivity_threshold
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=float)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    lab = np.isfinite(y)
    a, b = firth_logit(logit(s[lab]), y[lab]) if lab.any() else (float("nan"), float("nan"))
    if not (a == a) or a <= 0:
        return float("nan")
    soft = 1.0 / (1.0 + np.exp(-np.clip(a * logit(s) + b, -30, 30)))
    soft[lab] = y[lab]
    return float(expected_sensitivity_threshold(s, soft, target_sens))


# --------------------------------------------------------------------------- #
# The stream
# --------------------------------------------------------------------------- #
def patient_truth(rows: pd.DataFrame) -> pd.Series:
    """Referable in any photo, per patient (NaN when no photo carries a grade)."""
    return rows.groupby("patient", sort=False)["truth"].max()


def chunk_sizes(n: int, chunk: int) -> List[int]:
    """``n`` patients in round(n / chunk) chunks whose sizes differ by at most one."""
    if chunk < 1:
        raise ValueError("--chunk-patients must be at least 1")
    k = max(1, int(round(n / chunk)))
    return [len(c) for c in np.array_split(np.arange(n), k)]


def stream_chunks(truth: pd.Series, scenario: str, chunk: int, rng: np.random.Generator,
                  low_factor: float = 0.5) -> List[np.ndarray]:
    """Patient ids per chunk, in arrival order. ``prevalence_step``: the first half of the
    chunks (by count) hold ``low_factor`` x the overall referable rate, the rest the
    remainder; a patient without a grade counts as not referable for the ordering only."""
    pats = truth.index.to_numpy()
    n = len(pats)
    sizes = chunk_sizes(n, chunk)
    if scenario == "stationary":
        order = pats[rng.permutation(n)]
    elif scenario == "prevalence_step":
        if len(sizes) < 2:
            raise ValueError("prevalence_step needs at least two chunks")
        n1 = int(sum(sizes[: len(sizes) // 2]))
        pos_mask = truth.fillna(0).to_numpy() == 1
        pos, neg = pats[pos_mask], pats[~pos_mask]
        r1 = int(round(low_factor * len(pos) / max(n, 1) * n1))
        r1 = max(min(r1, len(pos), n1), n1 - len(neg))
        first = np.concatenate([rng.choice(pos, r1, replace=False), rng.choice(neg, n1 - r1, replace=False)])
        first = first[rng.permutation(len(first))]
        taken = set(first.tolist())
        rest = np.array([x for x in pats if x not in taken], dtype=pats.dtype)
        order = np.concatenate([first, rest[rng.permutation(len(rest))]])
    else:
        raise ValueError(f"scenario {scenario!r}; known: {SCENARIOS}")
    out, i = [], 0
    for s in sizes:
        out.append(order[i:i + s])
        i += s
    return out


# --------------------------------------------------------------------------- #
# Label-free drift guard (reference scores only: the tabletop-statistics model)
# --------------------------------------------------------------------------- #
def em_prev(r: np.ndarray, ref) -> float:
    """EM prevalence (Saerens et al.) of captures scored under the reference statistics."""
    from retinareach import _platt_posteriors
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    return float(_platt_posteriors(r, ref)[0]) if len(r) else float("nan")


def boot_prev(r: np.ndarray, patients: np.ndarray, ref, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """``em_prev`` over ``n_boot`` patient-cluster bootstrap resamples (a patient's photos together)."""
    codes, uniq = pd.factorize(pd.Series(patients).astype(str))
    order = np.argsort(codes, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(codes, minlength=len(uniq)))[:-1])
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        out[b] = em_prev(r[np.concatenate([members[i] for i in pick])], ref)
    return out


def psi(pool: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population stability index of ``new`` against ``pool`` on logit scores, the pool's
    quantile bins (0.1 small, 0.25 large shift by the usual reading)."""
    lp, ln = logit(pool[np.isfinite(pool)]), logit(new[np.isfinite(new)])
    if len(lp) < bins or not len(ln):
        return float("nan")
    edges = np.unique(np.quantile(lp, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(lp, edges)[0] / len(lp)
    q = np.histogram(ln, edges)[0] / len(ln)
    eps = 1e-4
    return float(np.sum((q - p) * np.log((q + eps) / (p + eps))))


def psi_null(r_pool: np.ndarray, pat_pool: np.ndarray, r_new: np.ndarray, pat_new: np.ndarray,
             rng: np.random.Generator, n_perm: int, bins: int = 10) -> np.ndarray:
    """PSI when the patients are dealt between pool and chunk at random (chunk size kept,
    a patient's photos together): what chance alone gives at these sizes. A small chunk
    has a large PSI with no shift at all (~(bins - 1) x (1/n_new + 1/n_pool) photos-wise,
    more with four correlated photos per patient)."""
    r = np.concatenate([r_pool, r_new])
    codes, uniq = pd.factorize(pd.Series(np.concatenate([pat_pool, pat_new])).astype(str))
    n_new = len(pd.unique(pd.Series(pat_new).astype(str)))
    out = np.empty(n_perm)
    for b in range(n_perm):
        mask = np.isin(codes, rng.permutation(len(uniq))[:n_new])
        out[b] = psi(r[~mask], r[mask], bins)
    return out


@dataclass
class GuardConfig:
    z: float = 3.0
    psi: float = 0.25
    patience: int = 2
    n_boot: int = 200           # bootstrap resamples (prevalence) and permutations (scores)
    bins: int = 10
    alpha: float = 0.01         # the score alarm also needs PSI beyond chance: permutation p <= alpha


def guard_check(r_pool: np.ndarray, pat_pool: np.ndarray, r_new: np.ndarray, pat_new: np.ndarray, ref,
                rng: np.random.Generator, cfg: GuardConfig) -> Dict[str, object]:
    """Is the new chunk the same clinic as the accepted pool? Prevalence: the EM estimates
    differ by more than ``cfg.z`` combined patient-bootstrap SEs. Scores: PSI above
    ``cfg.psi`` AND beyond chance (patient-permutation p <= ``cfg.alpha``)."""
    pi_new, pi_pool = em_prev(r_new, ref), em_prev(r_pool, ref)
    se = math.sqrt(np.nanvar(boot_prev(r_new, pat_new, ref, rng, cfg.n_boot))
                   + np.nanvar(boot_prev(r_pool, pat_pool, ref, rng, cfg.n_boot)))
    diff = abs(pi_new - pi_pool)
    z = diff / se if se > 0 else (float("inf") if diff > 0 else 0.0)
    s = psi(r_pool, r_new, cfg.bins)
    p_psi = float("nan")
    if s == s and s > cfg.psi:
        null = psi_null(r_pool, pat_pool, r_new, pat_new, rng, cfg.n_boot, cfg.bins)
        p_psi = float((1 + np.sum(null >= s)) / (1 + len(null)))
    why = [w for w, hit in (("prevalence", z > cfg.z), ("scores", p_psi == p_psi and p_psi <= cfg.alpha)) if hit]
    return {"alarm": bool(why), "reasons": "+".join(why), "pi_new": pi_new, "pi_pool": pi_pool,
            "z": float(z), "psi": s, "psi_p": p_psi}


# --------------------------------------------------------------------------- #
# Labels: pseudo-labels, borderline patients, the audit
# --------------------------------------------------------------------------- #
def pseudo_labels(p: np.ndarray, threshold: float, margin: float) -> np.ndarray:
    """1 where logit(p) is at least ``margin`` above the threshold's logit, 0 where at
    least ``margin`` below, NaN in between (unused)."""
    out = np.full(len(p), np.nan)
    if not (threshold == threshold):
        return out
    d = logit(p) - logit(threshold)
    out[d >= margin] = 1.0
    out[d <= -margin] = 0.0
    return out


def pseudo_label_report(pl: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """How right the model's own labels were (the arm never reads this)."""
    t = np.asarray(truth, dtype=float)
    lab = ~np.isnan(t)
    pos, neg = (pl == 1) & lab, (pl == 0) & lab
    div = lambda a, b: float(a / b) if b else float("nan")
    return {"pl_photos": int(len(pl)), "pl_pos": int((pl == 1).sum()), "pl_neg": int((pl == 0).sum()),
            "pl_coverage": div(int((~np.isnan(pl)).sum()), len(pl)),
            "pl_precision": div(int((t[pos] == 1).sum()), int(pos.sum())),
            "pl_npv": div(int((t[neg] == 0).sum()), int(neg.sum())),
            "pl_recall_of_referable": div(int(((pl == 1) & (t == 1)).sum()), int((t == 1).sum()))}


def borderline(candidates: Sequence[str], score: pd.Series, threshold: float, k: int,
               rng: np.random.Generator) -> List[str]:
    """The ``k`` candidates whose patient score sits nearest the threshold in logits
    (ties broken at random; a NaN threshold falls back to random)."""
    cands = list(candidates)
    if k <= 0 or not cands:
        return []
    if not (threshold == threshold):
        return list(rng.choice(cands, min(k, len(cands)), replace=False))
    d = np.abs(logit(score.reindex(cands).to_numpy(dtype=float)) - logit(threshold))
    d = np.where(np.isfinite(d), d, np.inf) + rng.random(len(cands)) * 1e-9
    return [cands[i] for i in np.argsort(d, kind="stable")[:k]]


def gradeable_patients(rows: pd.DataFrame, patients: Sequence[str]) -> List[str]:
    """Patients a grader can label: at least one gradable photo and a grade (sorted)."""
    sub = rows[rows["patient"].isin(set(patients))]
    g = sub.groupby("patient").agg(gradable=("gradable", "any"), truth=("truth", "max"))
    return sorted(g.index[g["gradable"].astype(bool) & g["truth"].notna()].astype(str).tolist())


# --------------------------------------------------------------------------- #
# Outcomes on a set of photos
# --------------------------------------------------------------------------- #
def outcomes(rows: pd.DataFrame, p: np.ndarray, threshold: float, target_sens: float) -> Dict[str, float]:
    """Per patient (any gradable photo at or above the threshold refers) and per photo."""
    from metadata_model import _auc, operating_point, threshold_at_sensitivity
    from patient_cutoff import _labelled
    from patient_rule import oracle_spec, patient_scores, refer
    p = np.asarray(p, dtype=float)
    y = rows["truth"].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    yy, pp = y[ok].astype(int), p[ok]
    out: Dict[str, float] = {"image_auroc": _auc(yy, pp) if len(yy) else float("nan")}
    if (yy == 1).any() and (yy == 0).any():
        out["image_oracle_spec"] = operating_point(yy, pp, threshold_at_sensitivity(yy, pp, target_sens))["specificity"]
        if threshold == threshold:
            op = operating_point(yy, pp, threshold)
            out.update(image_sens=op["sensitivity"], image_spec=op["specificity"], image_flagged=op["flagged_fraction"])
    per = patient_scores(rows.assign(p=p), "any")
    yl, sl = _labelled(per)
    out["patient_auroc"] = _auc(yl, sl) if len(yl) else float("nan")
    out["patient_oracle_spec"] = oracle_spec(per, target_sens)
    if threshold == threshold:
        o = refer(per, threshold, 0, 0)
        out.update({k: o.get(k, float("nan")) for k in ("tp", "fn", "fp", "tn", "referred")},
                   patient_sens=o.get("sensitivity", float("nan")), patient_spec=o.get("specificity", float("nan")))
    return out


def patient_counts(rows: pd.DataFrame, p: np.ndarray, threshold: float) -> Dict[str, int]:
    """TP / FN / FP / TN / retakes of these patients' referrals at ``threshold``."""
    from patient_rule import patient_scores, refer
    per = patient_scores(rows.assign(p=np.asarray(p, dtype=float)), "any")
    o = refer(per, threshold, 0, 0) if threshold == threshold else {}
    return {k: int(o.get(k, 0)) for k in ("tp", "fn", "fp", "tn", "retakes")}


# --------------------------------------------------------------------------- #
# Photos in memory
# --------------------------------------------------------------------------- #
@dataclass
class Bank:
    """Decoded photos ``x`` [N, 3, S, S] (the eval transform's normalised tensors) and one
    row per photo (file, patient, eye, gradable, truth), index 0..N-1."""
    x: torch.Tensor
    rows: pd.DataFrame

    def __len__(self) -> int:
        return len(self.rows)


def build_bank(df: pd.DataFrame, images_dir: str, size: int, batch_size: int, num_workers: int,
               dtype=None, name: str = "bank") -> Bank:
    import torch
    from torch.utils.data import DataLoader
    from fundus_utils import seed_worker
    from patient_rule import photo_frame
    from train_retinareach import MultiTargetDataset
    dtype = torch.float32 if dtype is None else dtype
    ds = MultiTargetDataset(df, images_dir, [PRIMARY], "val", size)
    if len(ds) == 0:
        raise SystemExit(f"[fatal] {name}: no images on disk under {images_dir}")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, worker_init_fn=seed_worker)
    x = torch.empty((len(ds), 3, size, size), dtype=dtype)
    i, t0 = 0, time.time()
    for b in dl:
        n = int(b["image"].shape[0])
        x[i:i + n] = b["image"].to(dtype)
        i += n
    if i != len(ds):
        raise RuntimeError(f"{name}: decoded {i} of {len(ds)} photos")
    rows = photo_frame(ds.df, ds.label_array()[:, 0], np.full(len(ds), np.nan)).drop(columns="p")
    print(f"[bank] {name}: {len(ds)} photos / {rows['patient'].nunique()} patients decoded in "
          f"{time.time() - t0:.0f}s ({dtype}, {x.element_size() * x.nelement() / 2 ** 30:.2f} GiB)", flush=True)
    return Bank(x, rows.reset_index(drop=True))


def score(model, bank: Bank, dev: torch.device, k: int, batch: int = 256, idx=None) -> np.ndarray:
    """Sigmoid probability of head ``k`` for the bank's photos (all, or ``idx``)."""
    import torch
    model.eval()
    sel = torch.arange(len(bank)) if idx is None else torch.as_tensor(np.asarray(idx, dtype=np.int64))
    out = []
    with torch.no_grad():
        for i in range(0, len(sel), batch):
            x = bank.x[sel[i:i + batch]].to(dev, dtype=torch.float32, non_blocking=dev.type == "cuda")
            out.append(torch.sigmoid(model(x)[:, k].float()).cpu())
    return torch.cat(out).numpy().astype(float) if out else np.zeros(0)


def calibrate(base, bank: Bank, idx: Sequence[int], dev: torch.device, batch: int, seed: int,
              adapt: Optional[Sequence[str]] = None):
    """``retinareach.calibrate_blended`` (alpha 0 = AdaBN; ``adapt`` = the layers to
    recalibrate) on the bank's photos ``idx`` in a seeded random order."""
    import torch
    from retinareach import calibrate_blended
    order = np.random.default_rng(seed).permutation(np.asarray(idx, dtype=np.int64))

    def batches():
        for i in range(0, len(order), batch):
            yield {"image": bank.x[torch.as_tensor(order[i:i + batch])].float()}
    return calibrate_blended(base, batches(), dev, adapt=adapt)[0]


# --------------------------------------------------------------------------- #
# Fine-tuning (the retrained arms)
# --------------------------------------------------------------------------- #
@dataclass
class FTConfig:
    lr: float = 1e-4
    wd: float = 1e-4
    batch: int = 32
    share: float = 0.5
    epochs: float = 4.0
    min_steps: int = 100
    max_steps: int = 600
    amp: bool = True


def ft_steps(n_phone: int, cfg: FTConfig, phone_per_batch: int) -> int:
    """``cfg.epochs`` passes over the phone photos, within [min_steps, max_steps]."""
    if n_phone <= 0:
        return 0
    return int(min(cfg.max_steps, max(cfg.min_steps, math.ceil(cfg.epochs * n_phone / max(1, phone_per_batch)))))


def random_resized_crop_flip(x01: torch.Tensor, size: int, gen: torch.Generator) -> torch.Tensor:
    """Per-sample RandomResizedCrop(scale 0.85-1, ratio 0.9-1.1) + h/v flips, as the training
    transform's geometric part, done on the batch with ``roi_align``."""
    import torch
    from torchvision.ops import roi_align
    b, _, h, w = x01.shape
    area = torch.empty(b).uniform_(0.85, 1.0, generator=gen)
    ratio = torch.exp(torch.empty(b).uniform_(math.log(0.9), math.log(1.1), generator=gen))
    bw = (torch.sqrt(area * ratio) * w).clamp(max=w)
    bh = (torch.sqrt(area / ratio) * h).clamp(max=h)
    x0 = torch.rand(b, generator=gen) * (w - bw)
    y0 = torch.rand(b, generator=gen) * (h - bh)
    boxes = torch.stack([torch.arange(b, dtype=torch.float32), x0, y0, x0 + bw, y0 + bh], 1)
    out = roi_align(x01, boxes.to(x01.device, x01.dtype), output_size=(size, size), spatial_scale=1.0,
                    sampling_ratio=2, aligned=True)
    hf = (torch.rand(b, generator=gen) < 0.5).to(out.device)
    vf = (torch.rand(b, generator=gen) < 0.5).to(out.device)
    out = torch.where(hf.view(-1, 1, 1, 1), out.flip(-1), out)
    return torch.where(vf.view(-1, 1, 1, 1), out.flip(-2), out)


def finetune(base, k: int, phone: Bank, phone_idx: Sequence[int], phone_y: Sequence[float],
             replay: Optional[Bank], replay_y: Optional[np.ndarray], cfg: FTConfig, dev: torch.device,
             seed: int) -> Tuple[object, int]:
    """A copy of ``base`` fine-tuned on phone photos ``phone_idx`` (labels ``phone_y``) mixed
    with the replay photos; returns (model, steps). No phone photo: ``base`` unchanged."""
    import torch
    import torch.nn.functional as F
    from dataset import IMAGENET_MEAN, IMAGENET_STD, DeviceAug
    from train_retinareach import balanced_weights
    phone_idx = np.asarray(phone_idx, dtype=np.int64)
    py = np.asarray(phone_y, dtype=float)
    if len(phone_idx) == 0:
        return base, 0
    use_replay = replay is not None and replay_y is not None and len(replay) > 0 and cfg.share < 1
    n_ph = int(round(cfg.batch * cfg.share)) if use_replay else cfg.batch
    n_ph = max(1, min(cfg.batch, n_ph))
    n_tab = cfg.batch - n_ph if use_replay else 0
    steps = ft_steps(len(phone_idx), cfg, n_ph)
    torch.manual_seed(seed)                       # DeviceAug draws from torch's global RNG
    gen = torch.Generator().manual_seed(seed)
    m = copy.deepcopy(base).to(dev)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aug = DeviceAug()
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    w_ph = balanced_weights(py)
    pidx_t, py_t = torch.as_tensor(phone_idx), torch.as_tensor(py, dtype=torch.float32)
    if n_tab:
        w_tab = balanced_weights(np.asarray(replay_y, dtype=float))
        ry_t = torch.as_tensor(np.asarray(replay_y, dtype=float), dtype=torch.float32)
    size = int(phone.x.shape[-1])
    for _ in range(steps):
        sel = torch.multinomial(w_ph, n_ph, replacement=True, generator=gen)
        xs, ys = [phone.x[pidx_t[sel]]], [py_t[sel]]
        if n_tab:
            st = torch.multinomial(w_tab, n_tab, replacement=True, generator=gen)
            xs.append(replay.x[st])
            ys.append(ry_t[st])
        x = torch.cat([t.to(dev, dtype=torch.float32) for t in xs])
        y = torch.cat(ys).to(dev)
        x01 = (x * std + mean).clamp(0, 1)
        x = aug(random_resized_crop_flip(x01, size, gen))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out = m(x)[:, k]
        loss = F.binary_cross_entropy_with_logits(out.float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
    m.eval()
    return m, steps


# --------------------------------------------------------------------------- #
# One deployment
# --------------------------------------------------------------------------- #
@dataclass
class Arm:
    name: str
    model: object
    threshold: float
    rule: str
    p_stream: np.ndarray
    p_eval: np.ndarray
    version: int = 0
    est_prev: float = float("nan")
    pool: List[int] = field(default_factory=list)            # guard: the accepted captures
    held: List[List[int]] = field(default_factory=list)      # guard: photos of the alarmed chunks
    train_idx: List[int] = field(default_factory=list)       # labelled / pseudo-labelled photos
    train_y: List[float] = field(default_factory=list)
    audit: List[str] = field(default_factory=list)           # audited patients (labelled arms)
    graded: List[str] = field(default_factory=list)          # training-labelled patients
    released: bool = False                                   # labelled arms: a retrained model has replaced the shipped one


@dataclass
class Ctx:
    a: argparse.Namespace
    dev: torch.device
    k: int
    base: object                     # the checkpoint under tabletop statistics: the device as shipped
    shallow: List[str]
    shipped: float
    ref: object                      # retinareach.ThresholdReference
    calib_batch: int
    stream: Bank
    evalb: Bank
    replay: Optional[Bank]
    replay_y: Optional[np.ndarray]
    r_stream: np.ndarray             # every stream photo under the tabletop statistics (em2's reference)
    p_eval0: np.ndarray
    photos_of: Dict[str, np.ndarray]
    target_sens: float
    target_spec: float
    floor: float
    ft: FTConfig
    guard: GuardConfig
    seed: int


def _install(ctx: Ctx, arm: Arm, model) -> None:
    arm.model = model
    arm.p_stream = score(model, ctx.stream, ctx.dev, ctx.k, ctx.a.batch_size)
    arm.p_eval = score(model, ctx.evalb, ctx.dev, ctx.k, ctx.a.batch_size)
    arm.version += 1


def em2_threshold(ctx: Ctx, p_stream: np.ndarray, idx: Sequence[int]) -> Tuple[float, float]:
    """em2 from the captures ``idx``: EM on their reference scores, posteriors carried to
    ``p_stream`` (the arm's own scores of the same captures)."""
    from retinareach import label_free_threshold
    idx = np.asarray(idx, dtype=np.int64)
    if not len(idx):
        return float(ctx.shipped), float("nan")
    thr, est = label_free_threshold(p_stream[idx], ctx.ref, "em2", q_reference=ctx.r_stream[idx])
    return float(thr), float(est.get("est_prev", float("nan")))


def _photos(ctx: Ctx, patients: Sequence[str]) -> np.ndarray:
    return np.concatenate([ctx.photos_of[str(p)] for p in patients]) if len(patients) else np.zeros(0, np.int64)


def _patient_max(ctx: Ctx, p_stream: np.ndarray, patients: Sequence[str]) -> pd.Series:
    from patient_rule import patient_scores
    idx = _photos(ctx, patients)
    rows = ctx.stream.rows.iloc[idx]
    return patient_scores(rows.assign(p=p_stream[idx]), "any")["score"]


def _patient_table(ctx: Ctx, p_stream: np.ndarray, photo_idx: Sequence[int]) -> pd.DataFrame:
    """One row per patient of the photos ``photo_idx`` scored by ``p_stream``: ``score`` (the
    highest gradable photo, NaN without one) and ``truth``."""
    from patient_rule import patient_scores
    idx = np.asarray(photo_idx, dtype=np.int64)
    return patient_scores(ctx.stream.rows.iloc[idx].assign(p=np.asarray(p_stream, dtype=float)[idx]), "any")


def audit_classes(ctx: Ctx, audit: Sequence[str]) -> Tuple[int, int]:
    """(referable, not referable) audited patients."""
    rows = ctx.stream.rows
    t = rows[rows["patient"].isin(set(audit))].groupby("patient")["truth"].max()
    return int((t == 1).sum()), int((t == 0).sum())


def _untrained(ctx: Ctx, seen: Sequence[int], graded: Sequence[str]) -> np.ndarray:
    """The photos ``seen`` of patients not among the training-graded ones: a retrained model
    scores its own training patients optimistically, so they set no cutoff."""
    idx = np.asarray(seen, dtype=np.int64)
    own = set(str(g) for g in graded)
    if not own or not len(idx):
        return idx
    pats = ctx.stream.rows["patient"].astype(str).to_numpy()[idx]
    return idx[~np.isin(pats, list(own))]


def rate_cutoff(ctx: Ctx, p_stream: np.ndarray, seen: Sequence[int], graded: Sequence[str] = ()) -> Tuple[float, float]:
    """(cutoff, share): the model scores a captured patient set ``seen`` (without the
    training-graded ones) refers the same share of them as the device as shipped does
    (``ctx.r_stream`` at the shipped threshold). No label is read."""
    idx = _untrained(ctx, seen, graded)
    share = float((_patient_table(ctx, ctx.r_stream, idx)["score"].dropna() >= ctx.shipped).mean())
    return rate_cut(_patient_table(ctx, p_stream, idx)["score"].to_numpy(dtype=float), share), share


def calibrated_cutoff(ctx: Ctx, p_stream: np.ndarray, audit: Sequence[str], seen: Sequence[int],
                      graded: Sequence[str] = ()) -> float:
    """:func:`calibrated_cut` on the captured patients (without the training-graded ones),
    labelled by the audit only."""
    per = _patient_table(ctx, p_stream, _untrained(ctx, seen, graded))
    known = per.index.astype(str).isin(set(str(a) for a in audit))
    labels = np.where(known, per["truth"].to_numpy(dtype=float), np.nan)
    return calibrated_cut(per["score"].to_numpy(dtype=float), labels, ctx.target_sens)


def weibull_cutoff(ctx: Ctx, p_stream: np.ndarray, audit: Sequence[str]) -> float:
    """``patient_cutoff``'s Weibull cutoff on the audited patients, NaN while they hold fewer
    than ``--min-audit-pos`` referable ones."""
    from patient_cutoff import patient_cutoff
    if audit_classes(ctx, audit)[0] < ctx.a.min_audit_pos:
        return float("nan")
    return float(patient_cutoff(_patient_table(ctx, p_stream, _photos(ctx, audit)), ctx.target_sens))


def label_cutoffs(ctx: Ctx, p_stream: np.ndarray, audit: Sequence[str], seen: Sequence[int],
                  graded: Sequence[str] = ()) -> Dict[str, float]:
    """Every cutoff rule a labelled arm could deploy on a model scoring ``p_stream``."""
    return {"rate": rate_cutoff(ctx, p_stream, seen, graded)[0],
            "calibrated": calibrated_cutoff(ctx, p_stream, audit, seen, graded),
            "audit": weibull_cutoff(ctx, p_stream, audit)}


def audit_auroc(ctx: Ctx, p_stream: np.ndarray, audit: Sequence[str]) -> float:
    from metadata_model import _auc
    from patient_cutoff import _labelled
    from patient_rule import patient_scores
    idx = _photos(ctx, audit)
    if not len(idx):
        return float("nan")
    y, s = _labelled(patient_scores(ctx.stream.rows.iloc[idx].assign(p=p_stream[idx]), "any"))
    return _auc(y, s) if len(y) else float("nan")


def update(ctx: Ctx, arm: Arm, t: int, pats_t: np.ndarray, photos_t: np.ndarray, audit_t: List[str],
           seen: np.ndarray, tag: str) -> Dict[str, object]:
    """Arm ``arm`` after chunk ``t`` (1-based). Returns the chunk's event row."""
    a, ev = ctx.a, {"event": "update"}
    s = derive_seed(ctx.seed, tag, arm.name, t)
    s_ft = derive_seed(ctx.seed, tag, "finetune", t)       # the same for every retrained arm: only the data differ
    if arm.name == "frozen":
        return {"event": "none"}
    if arm.name == "adabn":
        _install(ctx, arm, calibrate(ctx.base, ctx.stream, seen, ctx.dev, ctx.calib_batch, s))
        arm.threshold, arm.rule = ctx.shipped, "shipped"
        return ev
    if arm.name == "shallow_em2":
        _install(ctx, arm, calibrate(ctx.base, ctx.stream, seen, ctx.dev, ctx.calib_batch, s, ctx.shallow))
        (arm.threshold, arm.est_prev), arm.rule = em2_threshold(ctx, arm.p_stream, seen), "em2"
        return ev
    if arm.name == "shallow_em2_guard":
        pats = ctx.stream.rows["patient"].to_numpy()
        if not arm.pool:
            action, verdict = "first", {}
            arm.pool = list(photos_t)
        else:
            pool = np.asarray(arm.pool, dtype=np.int64)
            verdict = guard_check(ctx.r_stream[pool], pats[pool], ctx.r_stream[photos_t], pats[photos_t], ctx.ref,
                                  np.random.default_rng(s), ctx.guard)
            if verdict["alarm"]:
                arm.held.append(list(photos_t))
                if len(arm.held) >= ctx.guard.patience:
                    action = "rebaseline"
                    arm.pool = [i for h in arm.held for i in h]
                    arm.held = []
                else:
                    action = "hold"
            else:
                action = "accept"
                arm.held = []
                arm.pool = arm.pool + list(photos_t)
        if action != "hold":
            pool = np.asarray(arm.pool, dtype=np.int64)
            _install(ctx, arm, calibrate(ctx.base, ctx.stream, pool, ctx.dev, ctx.calib_batch, s, ctx.shallow))
            (arm.threshold, arm.est_prev), arm.rule = em2_threshold(ctx, arm.p_stream, pool), "em2"
        return {"event": "guard", "action": action, "pool_photos": len(arm.pool),
                **{k: v for k, v in verdict.items() if k != "alarm"}, "alarm": bool(verdict.get("alarm", False))}
    if arm.name == "selftrain":
        pl = pseudo_labels(arm.p_stream[photos_t], arm.threshold, a.pl_margin)
        rep = pseudo_label_report(pl, ctx.stream.rows["truth"].to_numpy(dtype=float)[photos_t])
        keep = ~np.isnan(pl)
        arm.train_idx += [int(i) for i in photos_t[keep]]
        arm.train_y += [float(v) for v in pl[keep]]
        model, steps = finetune(ctx.base, ctx.k, ctx.stream, arm.train_idx, arm.train_y, ctx.replay, ctx.replay_y,
                                ctx.ft, ctx.dev, s_ft)
        _install(ctx, arm, model)
        (arm.threshold, arm.est_prev), arm.rule = em2_threshold(ctx, arm.p_stream, seen), "em2"
        return {"event": "pseudo_labels", **rep, "train_photos": len(arm.train_idx), "steps": steps}
    if arm.name in LABELLED:
        rng = np.random.default_rng(derive_seed(ctx.seed, tag, "train-draw", t))
        audited = set(audit_t)
        cands = [p for p in gradeable_patients(ctx.stream.rows, pats_t) if p not in audited]
        if arm.name == "label_random":
            chosen = [str(p) for p in rng.choice(cands, min(a.k_train, len(cands)), replace=False)] if cands else []
        else:
            chosen = borderline(cands, _patient_max(ctx, arm.p_stream, cands), arm.threshold, a.k_train, rng)
        arm.audit += list(audit_t)
        arm.graded += chosen
        idx = _photos(ctx, chosen)
        y = ctx.stream.rows["truth"].to_numpy(dtype=float)[idx]
        arm.train_idx += [int(i) for i in idx[~np.isnan(y)]]
        arm.train_y += [float(v) for v in y[~np.isnan(y)]]
        n_pos, n_neg = audit_classes(ctx, arm.audit)
        ready = n_pos >= a.min_audit_pos and n_neg >= 1             # the audit can judge a release
        model, steps = finetune(ctx.base, ctx.k, ctx.stream, arm.train_idx, arm.train_y, ctx.replay, ctx.replay_y,
                                ctx.ft, ctx.dev, s_ft)
        chal = Arm(arm.name, model, float("nan"), "", score(model, ctx.stream, ctx.dev, ctx.k, a.batch_size),
                   score(model, ctx.evalb, ctx.dev, ctx.k, a.batch_size)) if steps else None
        auc_champ = audit_auroc(ctx, arm.p_stream, arm.audit)
        auc_chal = audit_auroc(ctx, chal.p_stream, arm.audit) if chal is not None else float("nan")
        checked = auc_champ == auc_champ and auc_chal == auc_chal
        accept = chal is not None and ready and checked and auc_chal >= auc_champ - a.gate_margin
        if accept:
            arm.model, arm.p_stream, arm.p_eval = chal.model, chal.p_stream, chal.p_eval
            arm.version += 1
            arm.released = True
        share = float("nan")
        if arm.released:                 # the shipped device keeps its cutoff; a retrained one takes the rule's, re-set each chunk
            cut, share = rate_cutoff(ctx, arm.p_stream, seen, arm.graded)
            if a.cutoff != "rate":
                lab_cut = {"calibrated": calibrated_cutoff(ctx, arm.p_stream, arm.audit, seen, arm.graded),
                           "audit": weibull_cutoff(ctx, arm.p_stream, arm.audit)}[a.cutoff]
                cut = lab_cut if lab_cut == lab_cut else cut        # no label-based cutoff yet: the shipped device's share
                rule = a.cutoff if lab_cut == lab_cut else "rate"
            else:
                rule = "rate"
            arm.threshold, arm.rule, arm.est_prev = float(cut), rule, float("nan")
        return {"event": "gate", "accepted": bool(accept), "checked": bool(checked), "held": bool(not ready),
                "auroc_champion": auc_champ, "auroc_challenger": auc_chal, "audit_patients": len(arm.audit),
                "audit_referable": n_pos, "train_patients": len(arm.graded), "train_photos": len(arm.train_idx),
                "steps": steps, "rule": arm.rule, "released": bool(arm.released), "referral_share": share}
    raise ValueError(f"unknown arm {arm.name!r}")


def simulate(ctx: Ctx, chunks: List[np.ndarray], scenario: str, order: int,
             arms: Sequence[str]) -> Tuple[List[dict], List[dict], List[dict]]:
    """Every arm through one ordered stream. Returns (curve, prequential, events) rows."""
    a, tag = ctx.a, f"{scenario}/{order}"
    rows_s = ctx.stream.rows
    state = {n: Arm(n, ctx.base, ctx.shipped, "shipped", ctx.r_stream, ctx.p_eval0) for n in arms}
    curve, preq, events = [], [], []
    seen = np.zeros(0, np.int64)
    base = {"seed": ctx.seed, "order": order, "scenario": scenario}

    def log_eval(arm: Arm, t: int, n_pat: int) -> None:
        thr_em2, prev_em2 = em2_threshold(ctx, arm.p_stream, seen) if len(seen) else (ctx.shipped, float("nan"))
        rules = [("deployed", arm.threshold), ("shipped", ctx.shipped), ("em2", thr_em2)]
        if arm.name in LABELLED and len(seen):
            rules += [(r, c) for r, c in label_cutoffs(ctx, arm.p_stream, arm.audit, seen, arm.graded).items() if c == c]
        for rule, thr in rules:
            curve.append({**base, "arm": arm.name, "chunk": t, "patients_seen": n_pat, "photos_seen": int(len(seen)),
                          "labels_audit": len(arm.audit), "labels_train": len(arm.graded),
                          "labels_total": len(arm.audit) + len(arm.graded), "rule": rule,
                          "rule_used": arm.rule if rule == "deployed" else rule, "threshold": thr,
                          "est_prev": arm.est_prev if rule == "deployed" else (prev_em2 if rule == "em2" else np.nan),
                          "version": arm.version, **outcomes(ctx.evalb.rows, arm.p_eval, thr, ctx.target_sens)})

    for arm in state.values():
        log_eval(arm, 0, 0)
    n_pat = 0
    for t, pats_t in enumerate(chunks, 1):
        t0 = time.time()
        photos_t = _photos(ctx, pats_t)
        rows_t = rows_s.iloc[photos_t]
        truth_t = patient_truth(rows_t)
        cands = gradeable_patients(rows_s, pats_t)
        rng_a = np.random.default_rng(derive_seed(ctx.seed, tag, "audit", t))
        audit_t = [str(p) for p in rng_a.choice(cands, min(a.k_audit, len(cands)), replace=False)] if cands else []
        a_idx = _photos(ctx, audit_t)
        pi_ref = em_prev(ctx.r_stream[photos_t], ctx.ref)
        # 1. the chunk's patients, decided by each arm as it stands (prequential)
        for arm in state.values():
            c = patient_counts(rows_t, arm.p_stream[photos_t], arm.threshold)
            ca = patient_counts(rows_s.iloc[a_idx], arm.p_stream[a_idx], arm.threshold) if len(a_idx) else {}
            preq.append({**base, "arm": arm.name, "chunk": t, "patients": int(len(pats_t)),
                         "referable_rate": float(truth_t.mean()), "est_prev_reference": pi_ref,
                         "threshold": arm.threshold, "rule_used": arm.rule, **c,
                         **{f"audit_{k}": v for k, v in ca.items() if k != "retakes"}})
        # 2. every arm learns from the chunk
        seen = np.concatenate([seen, photos_t])
        n_pat += len(pats_t)
        for arm in state.values():
            ev = update(ctx, arm, t, pats_t, photos_t, audit_t, seen, tag)
            events.append({**base, "arm": arm.name, "chunk": t, **ev})
        # 3. the held-out patients, after the update
        for arm in state.values():
            log_eval(arm, t, n_pat)
        dep = {r["arm"]: r for r in curve if r["chunk"] == t and r["rule"] == "deployed" and r["scenario"] == scenario
               and r["order"] == order}
        print(f"  [{tag}] chunk {t}/{len(chunks)}: {len(pats_t)} patients, referable {truth_t.mean():.2f} "
              f"(EM {pi_ref:.2f}) [{time.time() - t0:.0f}s]  " + "  ".join(
                  f"{n} {dep[n].get('patient_sens', np.nan):.2f}/{dep[n].get('patient_spec', np.nan):.2f}" for n in arms),
              flush=True)
    return curve, preq, events


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def _final(d: pd.DataFrame) -> pd.DataFrame:
    last = d.groupby(["seed", "order", "scenario"])["chunk"].transform("max")
    return d[d["chunk"] == last]


def _ordered(index, order: Sequence[str]) -> List[str]:
    return [x for x in order if x in set(index)] + sorted(x for x in index if x not in set(order))


def _as_float(v) -> float:
    """True / False (also as read back from a CSV) -> 1.0 / 0.0; anything else NaN."""
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    return {"True": 1.0, "False": 0.0}.get(str(v), float("nan"))


def summarise(curve: pd.DataFrame, preq: pd.DataFrame, events: pd.DataFrame, refs: pd.DataFrame,
              target_sens: float, target_spec: float, floor: float) -> str:
    f3 = lambda v: f"{v:.3f}" if abs(v) <= 1 else f"{v:.1f}"
    events = events.copy()
    for col in ("accepted", "checked", "alarm", "held", "released"):
        if col in events.columns:
            events[col] = events[col].map(_as_float)
    dep = curve[curve["rule"] == "deployed"]
    runs = dep.groupby(["seed", "order"]).ngroups
    lines = [f"DEPLOYMENT STREAM: Canon checkpoint installed at a phone clinic, patients arriving in chunks "
             f"({runs} run(s) = checkpoint seeds x stream orders; held-out phone patients; targets sens >= "
             f"{target_sens}, spec >= {target_spec}; floor {floor})",
             "deployed = each arm's own cutoff (frozen / adabn: shipped; shallow_em2 / guard / selftrain: em2; "
             "label arms: the shipped device's cutoff until the first release, then its referral share on every "
             "captured patient: rate). oracle = specificity where the held-out patients' own ROC crosses the "
             "target sensitivity (the ranking; a ceiling, not a device). All per patient unless marked image."]
    for scen, d in dep.groupby("scenario", sort=False):
        arms = _ordered(d["arm"].unique(), ARMS)
        lines.append(f"\n================ scenario: {scen} ================")
        for metric, label in (("patient_sens", "sensitivity"), ("patient_spec", "specificity"),
                              ("patient_oracle_spec", "oracle specificity (ranking)")):
            pv = d.pivot_table(index="arm", columns="chunk", values=metric, aggfunc="mean").reindex(arms)
            lines += [f"\n{label} after each chunk (mean over runs; chunk 0 = as shipped):",
                      pv.to_string(float_format=f3)]
        labels = d.pivot_table(index="arm", columns="chunk", values="labels_total", aggfunc="mean").reindex(arms)
        if labels.to_numpy().max() > 0:
            lines += ["\ngraded patients so far (audit + training):", labels.to_string(float_format=lambda v: f"{v:.0f}")]
        fin, start = _final(d).set_index(["arm", "seed", "order"]), d[d["chunk"] == 0].set_index(["arm", "seed", "order"])
        cols = ["patient_sens", "patient_spec", "patient_oracle_spec", "patient_auroc", "image_auroc", "labels_total"]
        g = fin.groupby(level="arm")
        tab = g[cols].mean().reindex(arms)
        meets = (fin["patient_sens"] >= target_sens) & (fin["patient_spec"] >= target_spec)
        tab["meet"] = meets.groupby(level="arm").sum().reindex(arms).astype(int)
        worst = d.groupby(["arm", "seed", "order"])["patient_sens"].min()
        tab["min_sens"] = worst.groupby(level="arm").min().reindex(arms)
        tab["below_floor"] = (worst < floor).groupby(level="arm").sum().reindex(arms).astype(int)
        lines += [f"\nat the last chunk (mean over runs; meet = runs meeting both targets; min_sens = lowest "
                  f"sensitivity at any chunk in any run; below_floor = runs that fell below {floor} at some chunk):",
                  tab.to_string(float_format=f3)]
        ch = []
        for arm in arms:
            if arm not in fin.index.get_level_values(0):
                continue
            dd = fin.loc[arm][["patient_sens", "patient_spec", "patient_oracle_spec"]] - \
                start.loc[arm][["patient_sens", "patient_spec", "patient_oracle_spec"]]
            ch.append({"arm": arm, **{f"d_{c.split('_', 1)[1]}": dd[c].mean() for c in dd.columns},
                       "oracle_up_runs": int((dd["patient_oracle_spec"] > 0).sum()),
                       "spec_up_runs": int((dd["patient_spec"] > 0).sum()), "runs": int(len(dd))})
        if ch:
            lines += ["\nchange with use: last chunk minus chunk 0, paired by run (does it improve?):",
                      pd.DataFrame(ch).set_index("arm").to_string(float_format=lambda v: f"{v:+.3f}")]
        pr = []
        for arm, vs in PAIRS:
            if arm in fin.index.get_level_values(0) and vs in fin.index.get_level_values(0):
                dd = (fin.loc[arm][["patient_sens", "patient_spec", "patient_oracle_spec"]]
                      - fin.loc[vs][["patient_sens", "patient_spec", "patient_oracle_spec"]]).dropna(how="all")
                pr.append({"arm": arm, "versus": vs, "d_sens": dd["patient_sens"].mean(),
                           "d_spec": dd["patient_spec"].mean(), "d_oracle": dd["patient_oracle_spec"].mean(),
                           "oracle_above_0": int((dd["patient_oracle_spec"] > 0).sum()), "runs": int(len(dd)),
                           "per_run_oracle": " ".join(f"{v:+.3f}" for v in dd["patient_oracle_spec"])})
        if pr:
            lines += ["\npaired at the last chunk (same held-out patients, same stream):",
                      pd.DataFrame(pr).to_string(index=False, float_format=lambda v: f"{v:+.3f}")]
        q = preq[preq["scenario"] == scen]
        if len(q):
            tot = q.groupby(["arm", "seed", "order"])[["tp", "fn", "fp", "tn"]].sum()
            tot["sens"] = tot["tp"] / (tot["tp"] + tot["fn"])
            tot["spec"] = tot["tn"] / (tot["tn"] + tot["fp"])
            pt = tot.groupby(level="arm")[["sens", "spec", "fn", "fp"]].mean().reindex(arms)
            pt.columns = ["sens", "spec", "missed_referable", "unnecessary_referrals"]
            lines += ["\nthe stream's own patients as the deployed model decided them (prequential; whole stream; "
                      "mean over runs):", pt.to_string(float_format=f3)]
            mon = []
            if {"audit_tp", "audit_fn"} <= set(q.columns):
                for (arm, seed, order), r in q.sort_values("chunk").groupby(["arm", "seed", "order"]):
                    tp, fn = r["audit_tp"].fillna(0).cumsum(), r["audit_fn"].fillna(0).cumsum()
                    hi = [wilson_upper(int(x), int(x + y)) for x, y in zip(tp, fn)]
                    first = next((int(c) for c, h in zip(r["chunk"], hi) if h == h and h < floor), None)
                    mon.append({"arm": arm, "alarm": first is not None, "first_alarm_chunk": first,
                                "audit_sens_end": float(tp.iloc[-1] / max(tp.iloc[-1] + fn.iloc[-1], 1))})
                if mon:
                    m = pd.DataFrame(mon).groupby("arm").agg(runs_alarmed=("alarm", "sum"),
                                                             first_alarm_chunk=("first_alarm_chunk", "mean"),
                                                             audit_sens_end=("audit_sens_end", "mean")).reindex(arms)
                    lines += [f"\naudit monitor: the random audit's referable patients, as each arm decided them "
                              f"(cumulative); alarm = Wilson upper 95 % bound below {floor} (a passive monitor: it "
                              f"changes no arm):", m.to_string(float_format=f3)]
        e = events[(events["scenario"] == scen)] if len(events) else events
        if len(e) and "action" in e.columns and (e["arm"] == "shallow_em2_guard").any():
            gd = e[e["arm"] == "shallow_em2_guard"]
            acts = gd.pivot_table(index="chunk", columns="action", values="seed", aggfunc="count").fillna(0)
            lines += ["\ndrift guard (shallow_em2_guard): runs per action at each chunk "
                      "(first / accept / hold / rebaseline):", acts.astype(int).to_string()]
        if len(e) and "accepted" in e.columns and e["event"].eq("gate").any():
            g_ev = e[e["event"] == "gate"]
            agg = {"accept_rate": ("accepted", "mean"), "checked_rate": ("checked", "mean"),
                   "final_audit": ("audit_patients", "max"), "final_train": ("train_patients", "max")}
            if "held" in g_ev.columns:
                agg["held_rate"] = ("held", "mean")
            if "referral_share" in g_ev.columns:
                agg["referral_share"] = ("referral_share", "mean")
            gt = g_ev.groupby("arm").agg(**agg)
            lines += ["\nrelease gate (labelled arms; held = chunks with too few audited referable patients to "
                      "release; referral_share = the shipped device's share of captured patients, the released "
                      "models' target):", gt.to_string(float_format=f3)]
        lab = curve[curve["scenario"].eq(scen) & curve["arm"].isin(LABELLED)]
        lab_rules = ["deployed"] + [r for r in LABEL_RULES if r in set(lab["rule"])] + [
            r for r in ("shipped", "em2") if r in set(lab["rule"])] if len(lab) else []
        if len(lab):
            ft = _final(lab)
            tb = ft[ft["rule"].isin(lab_rules)].groupby(["arm", "rule"])[["patient_sens", "patient_spec"]].agg(
                ["mean", "min"]).reindex(pd.MultiIndex.from_product([LABELLED, lab_rules]))
            tb = tb[[("patient_sens", "mean"), ("patient_sens", "min"), ("patient_spec", "mean"), ("patient_spec", "min")]]
            tb.columns = ["sens", "min_sens", "spec", "min_spec"]
            lines += ["\ncutoff rules on the labelled arms' current models at the last chunk (deployed = what the arm "
                      "used; rate = the shipped device's referral share; calibrated / audit = from the audit's "
                      "labels; mean and worst run):", tb.dropna(how="all").to_string(float_format=f3)]
        if len(e) and "pl_precision" in e.columns and e["event"].eq("pseudo_labels").any():
            pl = e[e["event"] == "pseudo_labels"][["pl_coverage", "pl_precision", "pl_npv",
                                                   "pl_recall_of_referable"]].mean()
            lines += ["\nselftrain's own labels against the truth (mean over chunks and runs; the arm never sees "
                      "this): " + ", ".join(f"{k[3:]} {v:.3f}" for k, v in pl.items())]
    if len(refs):
        rt = refs.groupby(["reference", "rule"])[["patient_sens", "patient_spec", "patient_oracle_spec",
                                                  "patient_auroc"]].mean()
        lines += ["\nreferences on the same held-out patients (every phone training label at once; mean over "
                  "seeds; rule photo = cutoff set on validation photos, patient = on validation patients):",
                  rt.to_string(float_format=f3)]
    lines += ["\nReading (fixed before the run, REPORT 10.18): improves = oracle specificity and specificity both "
              "rise from chunk 0 to the last chunk in most runs; safe = no run below the floor at any chunk and "
              "mean last-chunk sensitivity >= the target; labels vs self-labels = label_random minus selftrain; "
              "active vs random = label_active minus label_random; the labelled arms' releases are held until the audit "
              "holds enough referable patients and keep the shipped device's referral share; the guard is judged by "
              "its holds on the "
              "stationary stream (false alarms) and by when it re-baselines after the step."]
    return "\n".join(lines)


def load_outputs(d: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """A run directory, or every ``seed*/`` run under ``d``, concatenated."""
    dirs = [d] if os.path.isfile(os.path.join(d, "curve.csv")) else sorted(
        os.path.dirname(f) for f in glob.glob(os.path.join(d, "seed*", "curve.csv")))
    if not dirs:
        raise SystemExit(f"[fatal] no curve.csv in {d} or {d}/seed*/")

    def cat(name: str) -> pd.DataFrame:
        parts = []
        for r in dirs:
            try:
                parts.append(pd.read_csv(os.path.join(r, name)))
            except (FileNotFoundError, pd.errors.EmptyDataError):
                continue
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    with open(os.path.join(dirs[0], "run.json")) as f:
        meta = json.load(f)
    return cat("curve.csv"), cat("prequential.csv"), cat("events.csv"), cat("references.csv"), meta


def plot(curve: pd.DataFrame, refs: pd.DataFrame, out_dir: str, target_sens: float, target_spec: float) -> List[str]:
    """One figure per scenario: per-patient sensitivity, specificity and oracle specificity
    of each arm's deployed cutoff against patients seen (mean over runs)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#d9d8d4"
    series = {"adabn": "#2a78d6", "shallow_em2": "#eb6834", "shallow_em2_guard": "#1baf7a",
              "selftrain": "#eda100", "label_random": "#e87ba4", "label_active": "#008300"}
    names = {"frozen": "frozen (as shipped)", "adabn": "AdaBN", "shallow_em2": "shallow + em2",
             "shallow_em2_guard": "shallow + em2 + guard", "selftrain": "self-training",
             "label_random": "graded: random", "label_active": "graded: borderline"}
    dep = curve[curve["rule"] == "deployed"]
    written = []
    for scen, d in dep.groupby("scenario", sort=False):
        m = d.groupby(["arm", "chunk"])[["patients_seen", "patient_sens", "patient_spec",
                                         "patient_oracle_spec"]].mean().reset_index()
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True)
        ref = pd.DataFrame()
        if len(refs) and {"reference", "rule"} <= set(refs.columns):
            mixed = refs[refs["reference"] == "mixed"]
            # its patient cutoff where the checkpoint stores one, else its photo cutoff
            ref = mixed[mixed["rule"] == "patient"] if (mixed["rule"] == "patient").any() else mixed[mixed["rule"] == "photo"]
        for ax, col, title, tgt in ((axes[0], "patient_sens", "Sensitivity", target_sens),
                                    (axes[1], "patient_spec", "Specificity", target_spec),
                                    (axes[2], "patient_oracle_spec", "Ranking: oracle specificity", target_spec)):
            for arm in _ordered(m["arm"].unique(), ARMS):
                r = m[m["arm"] == arm].sort_values("chunk")
                if arm == "frozen":
                    ax.plot(r["patients_seen"], r[col], color=muted, lw=2, ls="-", label=names[arm], zorder=2)
                else:
                    # the guard arm dashed on top: where it never held a chunk it lies on shallow + em2
                    ax.plot(r["patients_seen"], r[col], color=series.get(arm, muted), lw=2, marker="o", ms=4,
                            ls="--" if arm == "shallow_em2_guard" else "-", label=names.get(arm, arm),
                            zorder=4 if arm == "shallow_em2_guard" else 3)
            ax.axhline(tgt, color=muted, lw=1, ls="--", zorder=1)
            if len(ref) and col in ref.columns:
                ax.axhline(float(ref[col].mean()), color=muted, lw=1, ls=":", zorder=1)
            ax.set_title(f"{title} (target {tgt:g})", color=ink, fontsize=11, loc="left")
            ax.set_xlabel("patients seen", color=muted, fontsize=9)
            ax.grid(True, color=grid, lw=0.6)
            ax.tick_params(colors=muted, labelsize=8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(grid)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(7, len(labels)), frameon=False, fontsize=8,
                   labelcolor=ink)
        fig.suptitle(f"Simulated deployment, {scen.replace('_', ' ')} stream, per patient on held-out phone patients "
                     f"(dashed line = target; dotted = mixed model, every phone label at once)", color=ink,
                     fontsize=11, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        path = os.path.join(out_dir, f"stream_{scen}.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)
    return written


def summarize_dir(d: str, do_plot: bool = False) -> int:
    curve, preq, events, refs, meta = load_outputs(d)
    txt = summarise(curve, preq, events, refs, meta["target_sens"], meta["target_spec"], meta["floor"])
    print(txt)
    with open(os.path.join(d, "stream_summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(f"\nwrote {d}/stream_summary.txt")
    if do_plot:
        try:
            for p in plot(curve, refs, d, meta["target_sens"], meta["target_spec"]):
                print(f"wrote {p}")
        except ImportError:
            print("[note] no matplotlib in this Python: --plot skipped (the system python3 has it)")
    return 0


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _reference_rows(specs: Sequence[str], ctx: Ctx, size: int, in_sample: bool) -> List[dict]:
    import torch
    from retinareach import build_from_checkpoint
    rows = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"[fatal] --reference {spec!r}: expected NAME=CHECKPOINT")
        name, path = spec.split("=", 1)
        if not os.path.isfile(path):
            print(f"[note] --reference {name}: no {path}; skipped")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if int(ck["config"].get("image_size", 384)) != size:
            print(f"[note] --reference {name}: {ck['config'].get('image_size')} px, the bank is {size} px; skipped")
            continue
        net = build_from_checkpoint(ck).to(ctx.dev)
        p = score(net, ctx.evalb, ctx.dev, net.targets.index(PRIMARY), ctx.a.batch_size)
        thr = ck.get("thresholds", {})
        for rule, t in (("photo", thr.get("trained", {}).get(PRIMARY)), ("patient", thr.get("patient", {}).get(PRIMARY))):
            if t is not None:
                rows.append({"seed": ctx.seed, "reference": name, "path": path, "rule": rule, "threshold": float(t),
                             "in_sample": in_sample, **outcomes(ctx.evalb.rows, p, float(t), ctx.target_sens)})
        del net
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Simulated deployment: which model updates improve a deployed "
                                            "screener, which make it unsafe, and what labels cost.")
    p.add_argument("--summarize", default=None, metavar="DIR", help="summarise DIR (a run, or seed*/ runs) and exit")
    p.add_argument("--plot", action="store_true", help="with --summarize: one PNG per scenario (needs matplotlib)")
    p.add_argument("--ckpt", help="a train_retinareach.py checkpoint (the Canon sweep's ck_rr_canon/seed<s>.pt)")
    p.add_argument("--target-root", default=None, help="override the checkpoint's handheld (mBRSET) root")
    p.add_argument("--source-root", default=None, help="override the checkpoint's tabletop (BRSET) root (replay)")
    p.add_argument("--split-file", default=None,
                   help="handheld split (default: <the checkpoint's run>/split_handheld.csv, else recomputed)")
    p.add_argument("--tabletop-split-file", default=None,
                   help="tabletop split (default: <the checkpoint's run>/split_tabletop.csv, else recomputed)")
    p.add_argument("--stream-part", default="train", choices=["train", "val", "test"])
    p.add_argument("--eval-part", default="test", choices=["train", "val", "test"])
    p.add_argument("--exclude-split-file", default=None, metavar="CSV",
                   help="patients in this file's --exclude-part are never touched: dropped from the stream, and "
                        "the run refuses a held-out split that holds any (the pre-registered lockbox test, "
                        "REPORT 10.16: lockbox/split_handheld_lockbox.csv)")
    p.add_argument("--exclude-part", default="test")
    p.add_argument("--exclude-sha256", default=None,
                   help="refuse an --exclude-split-file whose SHA-256 differs (the lockbox CSV's is in REPORT 10.16)")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--orders", type=int, default=1, help="stream orders per scenario")
    p.add_argument("--chunk-patients", type=int, default=100)
    p.add_argument("--low-factor", type=float, default=0.5, help="prevalence_step: first-half rate / overall rate")
    p.add_argument("--shallow-frac", type=float, default=0.5)
    p.add_argument("--k-audit", type=int, default=10, help="graded audit patients per chunk (labelled arms)")
    p.add_argument("--k-train", type=int, default=20, help="graded training patients per chunk (labelled arms)")
    p.add_argument("--min-audit-pos", type=int, default=8,
                   help="labelled arms: no release until the audit holds this many referable patients")
    p.add_argument("--cutoff", default="rate", choices=list(LABEL_RULES),
                   help="a released model's cutoff: rate (the shipped device's referral share, label-free), "
                        "calibrated or audit (from the audit's labels; until they can, rate)")
    p.add_argument("--gate-margin", type=float, default=0.02, help="challenger may trail on audit AUROC by this much")
    p.add_argument("--pl-margin", type=float, default=1.0, help="selftrain: logits either side of the threshold")
    p.add_argument("--guard-z", type=float, default=3.0)
    p.add_argument("--guard-psi", type=float, default=0.25)
    p.add_argument("--guard-patience", type=int, default=2)
    p.add_argument("--guard-boot", type=int, default=200)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--ft-wd", type=float, default=1e-4)
    p.add_argument("--ft-batch", type=int, default=32)
    p.add_argument("--ft-share", type=float, default=0.5, help="phone share of each fine-tuning batch")
    p.add_argument("--ft-epochs", type=float, default=4.0)
    p.add_argument("--ft-min-steps", type=int, default=100)
    p.add_argument("--ft-max-steps", type=int, default=600)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--replay-n", type=int, default=4000,
                   help="tabletop training photos kept for replay (every referable one, then random)")
    p.add_argument("--no-replay", action="store_true", help="fine-tune on phone photos only")
    p.add_argument("--reference", action="append", default=[], metavar="NAME=CKPT",
                   help="phone-trained checkpoints scored on the same held-out patients (e.g. mixed=...)")
    p.add_argument("--target-sens", type=float, default=None, help="default: the checkpoint's")
    p.add_argument("--target-spec", type=float, default=0.825)
    p.add_argument("--floor", type=float, default=None, help="default: target sens - the checkpoint's tolerance")
    p.add_argument("--bank-dtype", default="float32", choices=["float32", "float16"],
                   help="phone photos in memory (float32: scores exact; float16 halves the memory)")
    p.add_argument("--batch-size", type=int, default=256, help="scoring batch")
    p.add_argument("--load-batch", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--out", default=None, help="default exp_stream/seed<s>")
    a = p.parse_args(argv)
    if a.summarize:
        return summarize_dir(a.summarize, a.plot)
    if not a.ckpt:
        p.error("--ckpt is required unless --summarize")
    if a.stream_part == a.eval_part:
        p.error("--stream-part and --eval-part must be different splits")
    if not 0 < a.ft_share <= 1:
        p.error("--ft-share must be in (0, 1]")
    if a.guard_patience < 1:
        p.error("--guard-patience must be at least 1")

    import torch
    from brset_dataset import filter_camera, load_any
    from fundus_utils import seed_everything
    from metadata_model import load_table
    from retinareach import ThresholdReference, bn_layers, build_from_checkpoint, set_bn_stats, stats_from_lists
    from train_mbrset import pick_device
    from train_phone_ceiling import device_split

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args = ck["args"]
    seed = int(args.get("seed", 0))
    seed_everything(seed, deterministic=True)
    dev = pick_device() if a.device == "auto" else torch.device(a.device)
    out = a.out or os.path.join("exp_stream", f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    S = args.get("source_name", "tabletop")
    size = int(ck["config"].get("image_size", 384))
    target_sens = float(a.target_sens if a.target_sens is not None else args.get("target_sens", 0.85))
    floor = float(a.floor if a.floor is not None else target_sens - float(args.get("sens_tolerance", 0.10)))
    if PRIMARY not in ck.get("threshold_reference", {}):
        raise SystemExit(f"[fatal] {a.ckpt} stores no {PRIMARY} threshold reference (em2 needs one)")
    ref = ThresholdReference.from_dict(ck["threshold_reference"][PRIMARY])
    shipped = float(ck["thresholds"]["calibrated"][PRIMARY])
    base = build_from_checkpoint(ck).to(dev)
    set_bn_stats(base, stats_from_lists(ck["profiles"][S]["bn_stats"]))
    base.eval()
    k = base.targets.index(PRIMARY)
    names = [n for n, _ in bn_layers(base)]
    shallow = names[: int(round(a.shallow_frac * len(names)))]
    run_dir = args.get("out", "")

    def default_file(given: Optional[str], name: str) -> Optional[str]:
        if given:
            return given
        f = os.path.join(run_dir, name) if run_dir else ""
        if f and os.path.isfile(f):
            return f
        print(f"[note] no {f or name}: recomputing that split (split seed {args.get('split_seed', 42)})")
        return None

    # ---- the clinic (handheld) ------------------------------------------------ #
    t_root, t_ds = a.target_root or args["target_root"], args.get("target_dataset", "mbrset")
    table = load_table(t_root, t_ds)[0]
    img_dir = load_any(t_root, t_ds)["images_dir"]
    split, agrees = device_split(table, PRIMARY, int(args.get("split_seed", 42)),
                                 default_file(a.split_file, "split_handheld.csv"))
    if agrees is False:
        print("[warn] the handheld split file differs from the recomputed split: using the file")
    excluded, exclude_info = set(), None
    if a.exclude_sha256 and not a.exclude_split_file:
        raise SystemExit("[fatal] --exclude-sha256 without --exclude-split-file")
    if a.exclude_split_file:
        import hashlib
        with open(a.exclude_split_file, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        if a.exclude_sha256 and sha != a.exclude_sha256.strip().lower():
            raise SystemExit(f"[fatal] --exclude-split-file {a.exclude_split_file}: SHA-256 {sha} is not the expected "
                             f"{a.exclude_sha256} (a stale or rebuilt lockbox? check REPORT 10.16's fingerprints)")
        ex = pd.read_csv(a.exclude_split_file, dtype={"patient": str, "file": str})
        if not {"patient", "split"} <= set(ex.columns):
            raise SystemExit(f"[fatal] --exclude-split-file {a.exclude_split_file}: needs columns patient, split")
        excluded = set(ex.loc[ex["split"] == a.exclude_part, "patient"].astype(str))
        if not excluded:
            raise SystemExit(f"[fatal] --exclude-split-file {a.exclude_split_file}: no {a.exclude_part!r} patients")
        held = set(split[a.eval_part]["patient"].astype(str)) & excluded
        if held:
            raise SystemExit(f"[fatal] {len(held)} held-out ({a.eval_part}) patients are in {a.exclude_split_file}'s "
                             f"{a.exclude_part} split: this run would read them")
        before = split[a.stream_part]
        keep = ~before["patient"].astype(str).isin(excluded).to_numpy()
        split[a.stream_part] = before[keep].reset_index(drop=True)
        exclude_info = {"file": os.path.abspath(a.exclude_split_file), "sha256": sha, "part": a.exclude_part,
                        "patients": len(excluded),
                        "stream_patients_dropped": int(before.loc[~keep, "patient"].astype(str).nunique()),
                        "stream_photos_dropped": int((~keep).sum())}
        print(f"[exclude] {a.exclude_split_file} (sha256 {sha[:8]}...{sha[-4:]}): {len(excluded)} {a.exclude_part} "
              f"patients never touched; {exclude_info['stream_patients_dropped']} of them left the stream "
              f"({exclude_info['stream_photos_dropped']} photos), none is held out")
    dt = torch.float16 if a.bank_dtype == "float16" else torch.float32
    stream = build_bank(split[a.stream_part], img_dir, size, a.load_batch, a.num_workers, dt, f"stream ({a.stream_part})")
    evalb = build_bank(split[a.eval_part], img_dir, size, a.load_batch, a.num_workers, dt, f"held-out ({a.eval_part})")
    shared = set(stream.rows["patient"]) & set(evalb.rows["patient"])
    if shared:
        raise SystemExit(f"[fatal] {len(shared)} patients are in both the stream and the held-out split")

    # ---- the tabletop photos the developer keeps (replay) ----------------------- #
    replay, replay_y, n_replay_pos = None, None, 0
    if any(x in TRAINED for x in a.arms) and not a.no_replay:
        s_root, s_ds = a.source_root or args["source_root"], args.get("source_dataset", "brset")
        tab = load_table(s_root, s_ds)[0]
        if args.get("source_camera"):
            tab = filter_camera(tab, args["source_camera"].strip())
        tsplit, tagrees = device_split(tab, PRIMARY, int(args.get("split_seed", 42)),
                                       default_file(a.tabletop_split_file, "split_tabletop.csv"))
        if tagrees is False:
            print("[warn] the tabletop split file differs from the recomputed split: using the file")
        tr = tsplit["train"].reset_index(drop=True)
        from metadata_model import target_vector
        y_tr = target_vector(tr, PRIMARY)
        rng_r = np.random.default_rng(derive_seed(seed, "replay"))
        pos, rest = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr != 1)
        pos = pos[rng_r.permutation(len(pos))][: a.replay_n // 2]
        keep = np.concatenate([pos, rest[rng_r.permutation(len(rest))][: max(0, a.replay_n - len(pos))]])
        replay = build_bank(tr.iloc[np.sort(keep)].reset_index(drop=True), load_any(s_root, s_ds)["images_dir"], size,
                            a.load_batch, a.num_workers, torch.float16, "tabletop replay (train)")
        replay_y = replay.rows["truth"].to_numpy(dtype=float)
        ok = ~np.isnan(replay_y)
        replay = Bank(replay.x[torch.as_tensor(np.flatnonzero(ok))], replay.rows[ok].reset_index(drop=True))
        replay_y = replay_y[ok]
        n_replay_pos = int((replay_y == 1).sum())

    photos_of = {str(pid): np.asarray(ix, dtype=np.int64)
                 for pid, ix in stream.rows.groupby("patient", sort=False).indices.items()}
    print(f"[ckpt] {a.ckpt}: seed {seed}, {size} px, {len(names)} BN layers (shallow = first {len(shallow)}), "
          f"shipped threshold {shipped:.4f}, source prevalence {ref.prior:.3f}; device {dev}", flush=True)
    r_stream = score(base, stream, dev, k, a.batch_size)
    p_eval0 = score(base, evalb, dev, k, a.batch_size)
    ctx = Ctx(a, dev, k, base, shallow, shipped, ref, int(args.get("calib_batch", 16)), stream, evalb,
              replay, replay_y, r_stream, p_eval0, photos_of, target_sens, a.target_spec, floor,
              FTConfig(a.ft_lr, a.ft_wd, a.ft_batch, a.ft_share, a.ft_epochs, a.ft_min_steps, a.ft_max_steps,
                       not a.no_amp),
              GuardConfig(a.guard_z, a.guard_psi, a.guard_patience, a.guard_boot), seed)
    o0 = outcomes(evalb.rows, p_eval0, shipped, target_sens)
    print(f"[as shipped] held-out {a.eval_part}: patient sens {o0.get('patient_sens', np.nan):.3f} / spec "
          f"{o0.get('patient_spec', np.nan):.3f}, patient oracle spec {o0['patient_oracle_spec']:.3f}, image AUROC "
          f"{o0['image_auroc']:.3f}", flush=True)

    truth = patient_truth(stream.rows)
    curve, preq, events, chunk_info = [], [], [], []
    refs = pd.DataFrame(_reference_rows(a.reference, ctx, size, a.eval_part == "val"))
    refs.to_csv(os.path.join(out, "references.csv"), index=False)
    meta = {"ckpt": os.path.abspath(a.ckpt), "seed": seed, "args": vars(a), "target_sens": target_sens,
            "target_spec": a.target_spec, "floor": floor, "shipped_threshold": shipped,
            "threshold_reference": ref.to_dict(), "shallow_layers": len(shallow), "bn_layers": len(names),
            "split_file_agrees": agrees, "excluded": exclude_info,
            "n": {"stream_photos": len(stream), "stream_patients": int(stream.rows["patient"].nunique()),
                  "eval_photos": len(evalb), "eval_patients": int(evalb.rows["patient"].nunique()),
                  "replay_photos": 0 if replay is None else len(replay), "replay_referable": n_replay_pos},
            "chunks": chunk_info}

    def write() -> None:
        pd.DataFrame(curve).to_csv(os.path.join(out, "curve.csv"), index=False)
        pd.DataFrame(preq).to_csv(os.path.join(out, "prequential.csv"), index=False)
        pd.DataFrame(events).to_csv(os.path.join(out, "events.csv"), index=False)
        meta["minutes"] = (time.time() - t_start) / 60
        with open(os.path.join(out, "run.json"), "w") as f:
            json.dump(meta, f, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v))

    for scenario in a.scenarios:
        for order in range(a.orders):
            rng = np.random.default_rng(derive_seed(seed, scenario, order))
            chunks = stream_chunks(truth, scenario, a.chunk_patients, rng, a.low_factor)
            chunk_info.append({"scenario": scenario, "order": order, "patients": [len(c) for c in chunks],
                               "referable_rate": [float(truth.reindex(c).mean()) for c in chunks]})
            print(f"\n=== {scenario}, order {order}: {len(chunks)} chunks of {[len(c) for c in chunks]} patients; "
                  f"referable rate per chunk {[round(r, 2) for r in chunk_info[-1]['referable_rate']]} ===", flush=True)
            c, q, e = simulate(ctx, chunks, scenario, order, a.arms)
            curve += c
            preq += q
            events += e
            write()
    write()
    txt = summarise(pd.DataFrame(curve), pd.DataFrame(preq), pd.DataFrame(events), refs, target_sens,
                    a.target_spec, floor)
    with open(os.path.join(out, "stream_summary.txt"), "w") as f:
        f.write(txt + "\n")
    print("\n" + txt)
    print(f"\n[done] {out}/ in {(time.time() - t_start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
