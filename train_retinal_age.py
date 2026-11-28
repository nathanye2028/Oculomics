#!/usr/bin/env python3
"""
train_retinal_age.py
====================
**Retinal age** from a single fundus photograph, and the **retinal age gap**
(predicted minus chronological age) that the disease-association step needs.

Why a separate trainer and not ``train_mbrset.py --task age``
-------------------------------------------------------------
``train_mbrset.py`` is a classifier through and through: cross-entropy,
AUROC-based checkpoint selection, class-balanced sampling, softmax evaluation,
class-count checks against the external set. Retinal age is a regression with
its own selection metric (val MAE in years), its own cohort rule and its own
deliverable (a per-image prediction table), so it gets its own trainer that
*reuses* the classifier's parts rather than forking them: the same
:class:`dataset.MBRSETDataset` (so BRSET and mBRSET get the identical FOV crop,
resize, augmentation and normalisation — see ``brset_dataset.py`` for why that
matters), the same :class:`model.MBRSETClassifier` in ``regression=True`` mode,
the same EMA / AMP / warmup-cosine recipe, and the same label-free AdaBN.

Cohort: learn *healthy* ageing
------------------------------
Disease shifts the retinal age gap — that is the reason to measure it — so the
model is fit on retinas that are ageing normally and the diseased ones are held
back to be *scored*, never trained on.

``--healthy`` (image quality is always required except for ``all``):

* ``nodm`` (default) — the patient has no diabetes (BRSET ``diabetes`` column)
  AND every image of the patient is DR grade 0. Patient-level on purpose: one
  eye with retinopathy disqualifies the fellow eye too.
* ``dr0`` — every image of the patient is DR grade 0; diabetics without
  retinopathy are kept. Use it when a release has no ``diabetes`` column.
* ``normal`` — every image of the patient is read as "normal fundus" and
  nothing else (ODIR-5K's per-eye diagnostic keywords, ``normal_fundus``
  column from ``public_fundus.py``); a release without that column refuses.
* ``gradable`` — adequate quality only.
* ``all`` — no filter at all (ablation).

``--exclude-pathology`` additionally drops patients with any BRSET ophthalmic
flag set (AMD, drusen, increased cup-disc ratio, hypertensive retinopathy,
vascular occlusion, haemorrhage, myopic fundus, retinal detachment, scar,
nevus). Those columns are not part of the mBRSET schema, so they are read from
the raw BRSET CSV and joined on the image id.

Splits. The patient-grouped, age-stratified 70/10/20 split is drawn over ALL
patients first; the healthy filter is applied to train and val afterwards. So
every patient sits in exactly one split, the non-healthy patients of the train
and val partitions are simply never shown to the model, and every non-healthy
BRSET image can be scored without leakage (``cohort=nonhealthy`` in the
predictions table). Checkpoint selection uses the healthy val MAE.

What is reported
----------------
* MAE, RMSE, Pearson r, R², mean gap, and **MAE by age bin** — BRSET's age
  distribution skews 40-70, so the tails are where it is weak and the table
  says by how much. Patient-level MAE averages both eyes.
* mBRSET zero-shot and after AdaBN, with a DR-grade breakdown (grade 0
  diabetics / grade 1 / referable). Every mBRSET patient is diabetic and the
  camera differs, so the plain mBRSET MAE mixes device shift with a biological
  shift; the within-mBRSET breakdown is the cleaner signal.
* **Age-gap bias correction.** A regression's gap is anti-correlated with age
  (regression to the mean: the young are over-, the old under-predicted).
  Following Beheshti et al. (2019), ``gap = a + b*age`` is fit on the healthy
  VAL predictions and subtracted everywhere (``gap_corrected``). Any disease
  association must use the corrected gap; the raw one is age-confounded.
* **Device calibration of the external set.** The first real sweep showed that
  a BRSET-trained clock reads age on smartphone images at a compressed scale
  (about 0.5 predicted years per true year after AdaBN, versus 0.8 in-domain)
  with an offset — the age equivalent of the DR operating point not
  transferring. So the external set is also reported *device-calibrated*: a
  linear map ``age ≈ c + d·pred`` is fit on the external DR-grade-0 patients
  (``--recal-group``) in two patient-grouped folds, every calibration row is
  scored by the fold it was not in, and the non-DR-0 rows by the fit on all
  DR-0 rows. Age labels are free, so this is an honest "calibrated on the
  target device" number (``external_recal``), and it gets its own bias
  correction fit within the external set (``gap_recal_corrected``), which is
  the gap to use for any *within-mBRSET* association. ``--no-recalibrate``
  turns it off.
* ``<ckpt-dir>/<run>_predictions.csv`` — one row per scored image (BRSET test,
  BRSET non-healthy, mBRSET) with age, prediction, raw / corrected /
  device-calibrated gap and the clinical metadata that travels with the row.
  This is the input to the disease-association step.

Levers built after the first sweep (all off by default; ``run_retinal_age.sh``
exposes each as a knob):

* ``--head ldl`` — label-distribution head (Gaussian soft labels over 1-year
  bins, prediction = expectation), the standard face-age trick.
* ``--teacher <ckpt>`` — regression distillation: the student also matches the
  teacher's predicted age (L1 in standardised units, weight ``--kd-alpha``),
  optionally its embedding (``--distill-feat-weight``). Teacher = the same
  script with a large ``--backbone`` on the same seed / split.
* ``--tta`` — average the four flip views at evaluation.
* ``--phone-aug`` — smartphone-capture simulation in training (:class:`PhoneAug`).
* ``--extra-train-root <mBRSET> --extra-healthy dr0`` — mixed-domain training:
  the second dataset's healthy train/val rows join training (its own cohort
  rule, its own patient split on the same seed, its own bias correction); its
  test partition and non-healthy rows are only scored. When that root is also
  the ``--external-test-root``, the external numbers are computed on exactly
  those held-out rows, so nothing scored was trained on. This gives up the
  zero-shot framing, which is the right trade for a clock meant to run on phones.
* ``--aux-train-root <ODIR-5K> --aux-train-dataset odir --aux-healthy normal``
  (repeatable) — auxiliary training sets: more labelled-age retinas from other
  cameras. Same treatment as the mixed-in set (own cohort rule, own patient
  split on the seed, healthy train/val rows join training, val joins the
  checkpoint selection pool, test partition + non-healthy rows scored and
  reported under ``aux``) except that an auxiliary set can never be the
  external set: it is a data lever for the clock, not a domain being measured.
  ``--aux-weight`` is its sampling multiplier.

The in-domain ceiling for the phone domain is the same script trained on
mBRSET's DR-grade-0 patients (``--dataset mbrset --root <mBRSET> --healthy dr0
--external-test-root <BRSET> --external-test-dataset brset``;
``CEILING=1 bash run_retinal_age.sh``): it says whether the phone images carry
the age signal at all, or whether the transferred model just fails to read it.

Run::

    python train_retinal_age.py --root <BRSET> --external-test-root <mBRSET> --inspect
    python train_retinal_age.py --root <BRSET> --external-test-root <mBRSET> \\
        --seed 0 --bn-adapt --results-json exp_retinal_age/student_seed0.json

``run_retinal_age.sh`` runs the seeds; ``summarize_retinal_age.py`` aggregates.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message=r".*epoch parameter in `scheduler.step\(\)`.*")
import torch.nn as nn                                    # noqa: E402
import torch.nn.functional as F                          # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import MBRSETDataset, DeviceAug                       # noqa: E402
from model import MBRSETClassifier                                  # noqa: E402
from fundus_utils import seed_everything, seed_worker               # noqa: E402
from metrics import CSVLogger                                       # noqa: E402
from train_mbrset import ModelEMA, adapt_bn, pick_device, backbone_kwargs_for   # noqa: E402

TASK = "retinal_age"
HEALTHY_DEFS = ("nodm", "dr0", "normal", "gradable", "all")
# Datasets the trainer can name for --dataset / --extra-train-dataset / --aux-train-dataset
# (brset_dataset.load_any resolves each; odir goes through public_fundus.py).
DATASET_CHOICES = ("mbrset", "brset", "odir")
# Age bins for the per-bin MAE table. BRSET is 40-70 heavy; <30 and 80+ are thin.
AGE_BIN_EDGES = (30, 40, 50, 60, 70, 80)
AGE_BIN_LABELS = ("<30", "30-39", "40-49", "50-59", "60-69", "70-79", "80+")
# BRSET's ophthalmic flags beyond DR (raw CSV column names).
PATHOLOGY_COLS = ("amd", "drusens", "increased_cup_disc", "hypertensive_retinopathy",
                  "vascular_occlusion", "hemorrhage", "myopic_fundus", "retinal_detachment",
                  "scar", "nevus")
# Metadata carried into the predictions table when present (either schema).
META_COLS = ("sex", "laterality", "dr_grade", "gradable", "diabetes", "dm_time", "final_edema",
             "insulin", "systemic_hypertension", "nephropathy", "neuropathy",
             "acute_myocardial_infarction", "vascular_disease", "diabetic_foot", "obesity",
             "smoking", "alcohol_consumption", "camera")

_POS_TOKENS = frozenset({"yes", "y", "true", "t", "1", "1.0", "sim", "present", "positive"})
_NEG_TOKENS = frozenset({"no", "n", "false", "f", "0", "0.0", "nao", "não", "absent", "negative"})


def _flag(value) -> float:
    """Strict yes/no -> 1.0/0.0; anything unrecognised -> NaN (never a silent 0).

    Same contract as ``_binary_flag`` on the systemic branch: an unaudited
    encoding (a 2 from a 1/2 release, "unknown") must NOT become a confident
    negative, because here a false "no diabetes" puts a diabetic into the
    healthy training cohort.
    """
    if value is None:
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, str):
        t = value.strip().lower()
        if t in _POS_TOKENS:
            return 1.0
        if t in _NEG_TOKENS:
            return 0.0
        return np.nan
    try:
        f = float(value)
    except (TypeError, ValueError):
        return np.nan
    if np.isnan(f):
        return np.nan
    return 1.0 if f == 1.0 else (0.0 if f == 0.0 else np.nan)


def age_bin(age) -> np.ndarray:
    """Age -> bin index into AGE_BIN_LABELS."""
    return np.digitize(np.asarray(age, dtype=np.float64), AGE_BIN_EDGES)


# --------------------------------------------------------------------------- #
# Cohort
# --------------------------------------------------------------------------- #
def build_cohort(df: pd.DataFrame, healthy: str = "nodm", exclude_pathology: bool = False,
                 raw_csv: Union[str, pd.DataFrame, None] = None, image_ext: str = ".jpg",
                 min_age: Optional[float] = None, max_age: Optional[float] = None) -> pd.DataFrame:
    """Annotate an mBRSET-schema frame with the healthy-cohort decision.

    Returns a copy restricted to rows with a numeric age (and inside
    ``[min_age, max_age]`` if given) with these added columns:

    ``gradable`` (1/0/NaN), ``diabetes`` (1/0/NaN), ``dr_grade`` (float),
    ``pathology`` (1/0/NaN; only with ``exclude_pathology``),
    ``disease_free_image``, ``disease_free_patient`` (patient-level AND over its
    images), ``healthy`` (the training-eligibility flag) and ``exclusion``
    (the first reason a row is not healthy, "" if it is).

    Raises when the definition needs a column the release does not have, rather
    than silently training on everyone.
    """
    if healthy not in HEALTHY_DEFS:
        raise ValueError(f"healthy must be one of {HEALTHY_DEFS}, got {healthy!r}")
    for c in ("file", "patient", "age"):
        if c not in df.columns:
            raise KeyError(f"cohort needs column {c!r}; columns present: {sorted(df.columns)}")
    out = df.copy()
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out = out[out["age"].notna()]
    if min_age is not None:
        out = out[out["age"] >= min_age]
    if max_age is not None:
        out = out[out["age"] <= max_age]
    out = out.reset_index(drop=True)

    if "final_quality" in out.columns:
        out["gradable"] = out["final_quality"].map(_flag).astype(float)
    else:
        warnings.warn("no final_quality column: every image is treated as gradable")
        out["gradable"] = 1.0
    out["diabetes"] = (out["diabetes"].map(_flag).astype(float) if "diabetes" in out.columns
                       else np.nan)
    out["dr_grade"] = (pd.to_numeric(out["final_icdr"], errors="coerce")
                       if "final_icdr" in out.columns else np.nan)

    if exclude_pathology:
        if raw_csv is None:
            raise ValueError("--exclude-pathology needs the raw BRSET CSV (its ophthalmic flag "
                             "columns are not part of the mBRSET schema)")
        raw = pd.read_csv(raw_csv) if isinstance(raw_csv, str) else raw_csv
        cols = [c for c in PATHOLOGY_COLS if c in raw.columns]
        if not cols or "image_id" not in raw.columns:
            raise KeyError(f"raw CSV has none of the pathology columns {PATHOLOGY_COLS} "
                           f"(or no image_id); columns: {sorted(raw.columns)}")
        key = raw["image_id"].astype(str).map(
            lambda f: f if os.path.splitext(f)[1] else f + image_ext)
        flags = raw[cols].apply(lambda s: s.map(_flag))
        # max over flags: 1 if any flag set, 0 if all known-negative, NaN if all unknown
        any_path = flags.max(axis=1, skipna=True)
        out["pathology"] = out["file"].map(pd.Series(any_path.values, index=key.values)).astype(float)
    else:
        out["pathology"] = np.nan

    if healthy == "nodm":
        if out["diabetes"].isna().all():
            raise ValueError("--healthy nodm needs a usable 'diabetes' column (BRSET's "
                             "'diabetes' yes/no). None found or none parseable; use "
                             "--healthy dr0 or fix the mapping in brset_dataset.py.")
        img_ok = (out["dr_grade"] == 0) & (out["diabetes"] == 0)   # NaN -> False
    elif healthy == "dr0":
        img_ok = out["dr_grade"] == 0
    elif healthy == "normal":
        if "normal_fundus" not in out.columns or out["normal_fundus"].isna().all():
            raise ValueError("--healthy normal needs a 'normal_fundus' column (ODIR-5K's per-eye "
                             "diagnostic keywords via public_fundus.py). This release has none; "
                             "use --healthy dr0 / nodm for BRSET-schema sets.")
        img_ok = pd.to_numeric(out["normal_fundus"], errors="coerce") == 1.0   # NaN -> False
    else:
        img_ok = pd.Series(True, index=out.index)
    if exclude_pathology:
        img_ok = img_ok & (out["pathology"] == 0)                   # unknown -> excluded
    out["disease_free_image"] = img_ok.astype(bool)
    out["disease_free_patient"] = out.groupby("patient")["disease_free_image"].transform("all").astype(bool)

    if healthy == "all":
        out["healthy"] = True
    else:
        out["healthy"] = out["disease_free_patient"] & (out["gradable"] == 1.0)

    # First reason a row is not healthy, for the cohort report.
    reason = np.where(out["healthy"], "", "other")
    if healthy != "all":
        reason = np.where(~out["healthy"] & (out["gradable"] != 1.0), "ungradable", reason)
    if healthy == "nodm":
        reason = np.where(~out["healthy"] & (out["gradable"] == 1.0)
                          & out.groupby("patient")["diabetes"].transform(lambda s: (s != 0).any()),
                          "diabetes", reason)
    if healthy in ("nodm", "dr0"):
        has_dr = out.groupby("patient")["dr_grade"].transform(lambda s: (s != 0).any())
        reason = np.where((reason == "other") & has_dr, "dr", reason)
    if healthy == "normal":
        abn = out.groupby("patient")["normal_fundus"].transform(
            lambda s: (pd.to_numeric(s, errors="coerce") != 1.0).any())
        reason = np.where((reason == "other") & abn, "abnormal", reason)
    if exclude_pathology:
        has_p = out.groupby("patient")["pathology"].transform(lambda s: (s != 0).any())
        reason = np.where((reason == "other") & has_p, "pathology", reason)
    out["exclusion"] = reason
    return out


def split_by_patient(df: pd.DataFrame, seed: int, val_frac: float = 0.10,
                     test_frac: float = 0.20) -> pd.Series:
    """Patient-grouped 70/10/20 split, stratified on (age bin, healthy).

    Mirrors :func:`dataset.stratified_split` (two StratifiedGroupKFold stages,
    same seeding) but stratifies on the age decade rather than a class label,
    and on the healthy flag so each split holds a similar healthy fraction.
    Returns a Series of 'train' | 'val' | 'test' aligned with ``df``.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    if "patient" not in df.columns:
        raise ValueError("split_by_patient needs a 'patient' column; a per-image split would "
                         "let both eyes of a patient straddle train and test.")
    y = age_bin(df["age"].to_numpy()) * 2 + df["healthy"].astype(int).to_numpy()
    groups = df["patient"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # "least populated class" from thin bins
        n_splits = max(2, int(round(1.0 / max(test_frac, 1e-6))))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tv_idx, test_idx = next(sgkf.split(df, y, groups))
        rel_val = val_frac / (1.0 - test_frac)
        n_v = max(2, int(round(1.0 / max(rel_val, 1e-6))))
        sgkf_v = StratifiedGroupKFold(n_splits=n_v, shuffle=True, random_state=seed)
        tr_rel, val_rel = next(sgkf_v.split(df.iloc[tv_idx], y[tv_idx], groups[tv_idx]))
    split = np.empty(len(df), dtype=object)
    split[test_idx] = "test"
    split[tv_idx[tr_rel]] = "train"
    split[tv_idx[val_rel]] = "val"
    return pd.Series(split, index=df.index, name="split")



def split_by_patient_fold(df: pd.DataFrame, fold: int, n_folds: int = 5, seed: int = 42,
                          val_frac: float = 0.10) -> pd.Series:
    """Fold ``fold`` of a patient-grouped ``n_folds``-fold partition stratified on
    (age bin, healthy), as 'train' | 'val' | 'test' aligned with ``df``.

    test = that fold's patients; val = ``val_frac`` of all patients from the other
    folds; train = the rest (dataset.fold_split's design). ``seed`` fixes the
    partition, so folds 0 .. n_folds-1 test every patient exactly once: pooled,
    every patient's predicted age comes from a clock that never trained on them,
    and every non-healthy patient is scored by exactly one clock.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    if not 0 <= fold < n_folds:
        raise ValueError(f"split_by_patient_fold: fold {fold} is outside 0..{n_folds - 1}")
    if "patient" not in df.columns:
        raise ValueError("split_by_patient_fold needs a 'patient' column")
    y = age_bin(df["age"].to_numpy()) * 2 + df["healthy"].astype(int).to_numpy()
    groups = df["patient"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        folds = list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                     .split(df, y, groups))
        tv_idx, test_idx = folds[fold]
        rel_val = val_frac / (1.0 - 1.0 / n_folds)
        n_v = max(2, int(round(1.0 / max(rel_val, 1e-6))))
        tr_rel, val_rel = next(StratifiedGroupKFold(n_splits=n_v, shuffle=True, random_state=seed)
                               .split(df.iloc[tv_idx], y[tv_idx], groups[tv_idx]))
    split = np.empty(len(df), dtype=object)
    split[test_idx] = "test"
    split[tv_idx[tr_rel]] = "train"
    split[tv_idx[val_rel]] = "val"
    return pd.Series(split, index=df.index, name="split")

# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def regression_metrics(age, pred, patient=None) -> Dict[str, object]:
    """MAE / RMSE / Pearson r / R² / mean gap, MAE by age bin, patient-level MAE."""
    age = np.asarray(age, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    n = int(len(age))
    nan = float("nan")
    if n == 0:
        return {"n": 0, "mae": nan, "rmse": nan, "r": nan, "r2": nan, "mean_gap": nan,
                "sd_gap": nan, "gap_age_slope": nan, "by_bin": {}, "n_patients": 0,
                "patient_mae": nan}
    gap = pred - age
    ss_tot = float(((age - age.mean()) ** 2).sum())
    r = float(np.corrcoef(age, pred)[0, 1]) if n > 1 and age.std() > 0 and pred.std() > 0 else nan
    slope = float(np.polyfit(age, gap, 1)[0]) if n > 2 and age.std() > 0 else nan
    bins = age_bin(age)
    by_bin = {}
    for b, lab in enumerate(AGE_BIN_LABELS):
        m = bins == b
        by_bin[lab] = {"n": int(m.sum()),
                       "mae": float(np.abs(gap[m]).mean()) if m.any() else nan,
                       "mean_gap": float(gap[m].mean()) if m.any() else nan}
    out = {"n": n, "mae": float(np.abs(gap).mean()), "rmse": float(np.sqrt((gap ** 2).mean())),
           "r": r, "r2": (float(1.0 - (gap ** 2).sum() / ss_tot) if ss_tot > 0 else nan),
           "mean_gap": float(gap.mean()), "sd_gap": float(gap.std()),
           "gap_age_slope": slope, "by_bin": by_bin, "n_patients": 0, "patient_mae": nan}
    if patient is not None:
        pp = pd.DataFrame({"p": np.asarray(patient), "age": age, "pred": pred}).groupby("p").mean()
        out["n_patients"] = int(len(pp))
        out["patient_mae"] = float(np.abs(pp["pred"] - pp["age"]).mean())
    return out


def bias_fit(age, gap) -> Dict[str, float]:
    """Fit ``gap = a + b*age`` (Beheshti et al. 2019). Returns {a, b, n}."""
    age = np.asarray(age, dtype=np.float64)
    gap = np.asarray(gap, dtype=np.float64)
    n = int(len(age))
    if n < 3 or age.std() == 0:
        return {"a": float(gap.mean()) if n else 0.0, "b": 0.0, "n": n}
    b, a = np.polyfit(age, gap, 1)
    return {"a": float(a), "b": float(b), "n": n}


def bias_apply(age, gap, fit: Dict[str, float]) -> np.ndarray:
    """Corrected gap = gap - (a + b*age)."""
    age = np.asarray(age, dtype=np.float64)
    return np.asarray(gap, dtype=np.float64) - (fit["a"] + fit["b"] * age)


def _with_corrected(m: Dict[str, object], age, pred, fit) -> Dict[str, object]:
    if m["n"]:
        gc = bias_apply(age, np.asarray(pred) - np.asarray(age), fit)
        m["mean_gap_corrected"] = float(gc.mean())
        m["sd_gap_corrected"] = float(gc.std())
    else:
        m["mean_gap_corrected"] = m["sd_gap_corrected"] = float("nan")
    return m


def fmt_bins(by_bin: Dict[str, Dict[str, float]]) -> str:
    cells = []
    for lab in AGE_BIN_LABELS:
        b = by_bin.get(lab)
        if not b or not b["n"]:
            cells.append(f"{lab}: -")
        else:
            cells.append(f"{lab}: {b['mae']:.1f} (n={b['n']}, gap {b['mean_gap']:+.1f})")
    return "  ".join(cells)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Model: one wrapper for both heads, distillation and test-time flips
# --------------------------------------------------------------------------- #
class RetinalAgeModel(nn.Module):
    """``MBRSETClassifier`` trunk plus an age head; ``forward`` returns YEARS.

    ``head="linear"``: one output trained on standardised age (the mean / std
    live in buffers so a checkpoint is self-describing).
    ``head="ldl"``: K logits over age bins — label distribution learning (Gao et
    al. 2018): the prediction is the softmax expectation over the bin centres,
    the loss a KL to a Gaussian soft label around the true age plus an L1 on the
    expectation. Softer targets than one number; the standard trick in face-age
    estimation, worth 5-10 % of MAE there.
    ``tta=True`` averages the four flip views at inference (training uses both
    flips, so every view is in-distribution).
    """

    def __init__(self, backbone: str, image_size: int, head: str = "linear", centers=None,
                 mean: float = 0.0, std: float = 1.0, dropout: float = 0.2, pretrained: bool = True,
                 gcg: str = "off"):
        super().__init__()
        self.head_type = head
        self.backbone_name = backbone
        self.image_size = int(image_size)
        self.gcg = gcg or "off"
        if self.gcg != "off" and backbone != "mobilenetv3_small":
            raise ValueError(f"GCG ({self.gcg}) is a MobileNetV3-specific mid/deep gate; backbone "
                             f"{backbone!r} cannot carry it. Use --backbone mobilenetv3_small for the "
                             f"gcg arm (and its ctrl arm), or --gcg off.")
        kw = dict(pretrained=pretrained, use_gcg=(self.gcg != "off"),
                  gcg_variant=(self.gcg if self.gcg != "off" else "baseline"), dropout=dropout,
                  backbone=backbone, backbone_kwargs=backbone_kwargs_for(backbone, image_size))
        if head == "ldl":
            if centers is None or len(centers) < 2:
                raise ValueError("head='ldl' needs at least two bin centres")
            self.register_buffer("centers", torch.as_tensor(np.asarray(centers, dtype=np.float32)))
            self.net = MBRSETClassifier(num_classes=len(centers), regression=False, **kw)
        elif head == "linear":
            self.register_buffer("centers", torch.zeros(0))
            self.net = MBRSETClassifier(num_classes=None, regression=True, **kw)
        else:
            raise ValueError(f"unknown head {head!r}; use 'linear' or 'ldl'")
        self.register_buffer("t_mean", torch.tensor(float(mean)))
        self.register_buffer("t_std", torch.tensor(float(std)))
        self.tta = False
        self.feat_dim = self.net.feat_dim

    @property
    def n_bins(self) -> int:
        return int(self.centers.numel())

    def years_from(self, out: torch.Tensor) -> torch.Tensor:
        out = out.float()
        if self.head_type == "ldl":
            # expectation over the bin centres as mul + sum rather than `probs @ centers`:
            # identical value, and Core ML's matmul cannot type a 1-D right operand.
            return (torch.softmax(out, dim=1) * self.centers).sum(dim=1)
        return out * self.t_std + self.t_mean

    def forward_with_feat(self, x: torch.Tensor):
        """(years, raw head output, pooled embedding)."""
        out, feat = self.net.forward_with_feat(x)
        return self.years_from(out), out, feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.tta:
            return self.years_from(self.net(x))
        views = (x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2))
        return torch.stack([self.years_from(self.net(v)) for v in views], 0).mean(0)

    def head_spec(self) -> Dict[str, object]:
        return {"type": self.head_type, "centers": self.centers.tolist() if self.n_bins else None,
                "gcg": self.gcg}


def ldl_centers(lo: float, hi: float, step: float = 1.0) -> np.ndarray:
    return np.arange(float(lo), float(hi) + step / 2.0, step, dtype=np.float32)


def soft_labels(age: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian label distribution over the bin centres, one row per sample."""
    d = (centers[None, :] - age.float()[:, None]) / float(sigma)
    w = torch.exp(-0.5 * d * d)
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)


class PhoneAug:
    """Smartphone-capture simulation on a [3,H,W] float tensor in [0, 1], applied
    before normalisation: loss of effective resolution (downscale / upscale),
    heavier defocus, vignetting, a colour cast, JPEG re-compression and sensor
    noise. Each op fires with its own probability from torch's (seeded) RNG.
    The DR experiment's artefact augmentation already covers mild versions of
    the photometric ops; this is the stronger, phone-shaped version."""

    def __init__(self, p_down=0.5, p_blur=0.3, p_vignette=0.4, p_cast=0.5, p_jpeg=0.3, p_noise=0.3):
        self.p = dict(down=p_down, blur=p_blur, vig=p_vignette, cast=p_cast, jpeg=p_jpeg, noise=p_noise)

    @staticmethod
    def _u(a: float, b: float) -> float:
        return float(torch.empty(1).uniform_(a, b))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        import torchvision.transforms.functional as TF
        H, W = int(x.shape[-2]), int(x.shape[-1])
        r = torch.rand(6).tolist()
        if r[0] < self.p["down"]:
            s = self._u(0.35, 0.8)
            y = F.interpolate(x[None], scale_factor=s, mode="bilinear", align_corners=False, antialias=True)
            x = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)[0]
        if r[1] < self.p["blur"]:
            x = TF.gaussian_blur(x, kernel_size=7, sigma=self._u(0.5, 3.0))
        if r[2] < self.p["vig"]:
            yy = torch.linspace(-1, 1, H)[:, None]
            xx = torch.linspace(-1, 1, W)[None, :]
            x = x * (1.0 - self._u(0.2, 0.6) * (yy * yy + xx * xx) / 2.0)
        if r[3] < self.p["cast"]:
            x = x * torch.empty(3, 1, 1).uniform_(0.85, 1.15)
        if r[4] < self.p["jpeg"]:
            from torchvision.io import decode_jpeg, encode_jpeg
            q = int(torch.randint(30, 81, (1,)))
            u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8)
            x = decode_jpeg(encode_jpeg(u8, quality=q)).float() / 255.0
        if r[5] < self.p["noise"]:
            x = x + torch.randn_like(x) * self._u(0.01, 0.04)
        return x.clamp(0.0, 1.0)


def make_train_transform(image_size: int, phone_aug: bool, cpu_full: bool):
    """Crop + flips (dataset.build_transforms, un-normalised) -> optional PhoneAug ->
    the photometric / normalise / erase chain on the CPU when the GPU is not doing it."""
    from dataset import T, build_transforms
    ops = [build_transforms(split="train", image_size=image_size, device_aug=True)]
    if phone_aug:
        ops.append(PhoneAug())
    if cpu_full:
        ops.append(DeviceAug().pipeline)
    return T.Compose(ops)


def load_age_model(path: str, device, bn_stats: str = "source"):
    """Rebuild a train_retinal_age.py checkpoint. ``bn_stats="adapted"`` loads the
    AdaBN weights saved as ``model_bnadapt`` when the run used --bn-adapt.
    Returns (model in eval mode, checkpoint dict)."""
    ck = torch.load(path, map_location="cpu")
    if ck.get("task") != TASK:
        raise SystemExit(f"[fatal] {path} is a {ck.get('task')!r} checkpoint, not {TASK!r}")
    a = ck.get("args", {})
    head = ck.get("head") or {"type": "linear", "centers": None}
    tn = ck["target_norm"]
    m = RetinalAgeModel(a["backbone"], int(a.get("image_size", 384)), head["type"], head.get("centers"),
                        tn["mean"], tn["std"], dropout=float(a.get("dropout", 0.2)), pretrained=False,
                        gcg=head.get("gcg", a.get("gcg", "off")))
    key = "model"
    if bn_stats == "adapted":
        if "model_bnadapt" not in ck:
            raise SystemExit(f"[fatal] {path} has no 'model_bnadapt' weights (run used no --bn-adapt)")
        key = "model_bnadapt"
    m.net.load_state_dict(ck[key])
    m.tta = bool(a.get("tta", False))
    m.eval().to(device)
    return m, ck


def load_age_teacher(path: str, device, dataset: str, root: str, extra_root: Optional[str] = None,
                     aux_roots: Optional[Sequence[str]] = None):
    """Rebuild a train_retinal_age.py checkpoint as a frozen teacher.

    Refuses a checkpoint of another task; refuses a teacher trained on another
    ``--dataset`` (unrelated patient split: its predictions could carry this run's
    test images); warns on a different root, seed or mixed-domain setting."""
    ck = torch.load(path, map_location="cpu")
    if ck.get("task") != TASK:
        raise SystemExit(f"[fatal] teacher {path} is a {ck.get('task')!r} checkpoint, not {TASK!r}")
    a = ck.get("args", {})
    if a.get("dataset") != dataset:
        raise SystemExit(f"[fatal] teacher {path} trained on --dataset {a.get('dataset')!r}, student on "
                         f"{dataset!r}: unrelated patient splits, the teacher may have seen this run's test images")
    if a.get("root") and os.path.realpath(a["root"]) != os.path.realpath(root):
        print(f"[warn] teacher root {a['root']} != student root {root}")
    if bool(a.get("extra_train_root")) != bool(extra_root):
        print("[warn] teacher and student differ in mixed-domain training (--extra-train-root)")
    if sorted(map(str, a.get("aux_train_root") or [])) != sorted(map(str, aux_roots or [])):
        print("[warn] teacher and student differ in auxiliary training sets (--aux-train-root)")
    t, _ = load_age_model(path, device)
    t.tta = False                                   # the teacher scores the same augmented batch, 1x
    for q in t.parameters():
        q.requires_grad_(False)
    return t, a, ck.get("val", {})


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model: nn.Module, loader, device) -> np.ndarray:
    """Predicted age (years) in loader order; the wrapper's forward returns years."""
    model.eval()
    outs = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        outs.append(model(x).float().cpu().numpy().reshape(-1))
    return np.concatenate(outs) if outs else np.zeros(0)


def score_frame(model, ds: MBRSETDataset, frame: pd.DataFrame, loader, device) -> pd.DataFrame:
    """Score ``ds`` (built from ``frame``) and return the rows that were actually
    scored (the dataset drops missing files) with ``pred_age`` and ``gap``."""
    preds = predict(model, loader, device)
    got = pd.DataFrame({"file": np.asarray(ds.files, dtype=object), "pred_age": preds})
    merged = frame.merge(got, on="file", how="inner")
    merged["gap"] = merged["pred_age"] - merged["age"]
    return merged


def cohort_report(df: pd.DataFrame, split: Optional[pd.Series], healthy: str, title: str) -> str:
    L = [f"\n--- {title}: {len(df)} images, {df['patient'].nunique()} patients "
         f"(healthy={healthy}) ---"]
    if split is not None and "healthy" in df.columns:      # training set only
        h = df[df["healthy"]]
        L.append(f"  healthy (training-eligible): {len(h)} images, {h['patient'].nunique()} patients")
        ex = df.loc[~df["healthy"], "exclusion"].value_counts()
        if len(ex):
            L.append("  excluded: " + ", ".join(f"{k}={v}" for k, v in ex.items()))
    if split is not None:
        for sp in ("train", "val", "test"):
            m = split == sp
            hm = m & df["healthy"]
            hist = np.bincount(age_bin(df.loc[hm, "age"]), minlength=len(AGE_BIN_LABELS))
            L.append(f"  {sp:<5} all={int(m.sum()):>6} imgs/{df.loc[m, 'patient'].nunique():>5} pts   "
                     f"healthy={int(hm.sum()):>6} imgs/{df.loc[hm, 'patient'].nunique():>5} pts   "
                     f"healthy age bins " + " ".join(f"{l}:{c}" for l, c in zip(AGE_BIN_LABELS, hist)))
    else:
        hist = np.bincount(age_bin(df["age"]), minlength=len(AGE_BIN_LABELS))
        L.append("  age bins " + " ".join(f"{l}:{c}" for l, c in zip(AGE_BIN_LABELS, hist)))
        if "dr_grade" in df.columns:
            vc = df["dr_grade"].value_counts(dropna=False).sort_index()
            L.append("  DR grade " + " ".join(f"{k}:{v}" for k, v in vc.items()))
    L.append(f"  age: mean={df['age'].mean():.1f} sd={df['age'].std():.1f} "
             f"min={df['age'].min():.0f} max={df['age'].max():.0f}")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
_OOM = getattr(torch, "OutOfMemoryError", getattr(torch.cuda, "OutOfMemoryError", RuntimeError))


def train_step(model, teacher, proj, x, y, age_loss, mean, std, args, use_amp, amp_dtype, device):
    """One forward/backward-ready loss for a micro-batch (returned un-scaled). Kept as a
    function so a CUDA OOM raised inside releases every intermediate when it unwinds."""
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        years, out, feat = model.forward_with_feat(x)
        t_years = t_feat = None
        if teacher is not None:
            with torch.no_grad():
                t_years, _, t_feat = teacher.forward_with_feat(x)
    loss = age_loss(years, out, y)                                   # fp32, outside autocast
    if teacher is not None:
        kd = F.l1_loss((years.float() - mean) / std, (t_years.float() - mean) / std)
        loss = (1.0 - args.kd_alpha) * loss + args.kd_alpha * kd
        if proj is not None:
            cosd = F.cosine_similarity(proj(feat.float()), t_feat.float(), dim=1)
            loss = loss + args.distill_feat_weight * (1.0 - cosd).mean()
    return loss


def fits_in_memory(model, teacher, proj, opt, bs, image_size, device, age_loss, mean, std, args,
                   use_amp, amp_dtype, use_cl) -> Tuple[bool, float]:
    """Run one full training step (forward, backward, optimizer state allocation) on a
    random batch of ``bs`` and report (fits, peak GiB). lr is set to 0 for the probe step
    and the optimizer state cleared afterwards, so weights and Adam moments are untouched;
    the RNG is forked so the training stream is unchanged."""
    if device.type != "cuda":
        return True, 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    lrs = [g["lr"] for g in opt.param_groups]
    ok = True
    try:
        with torch.random.fork_rng(devices=[device]):
            x = torch.rand(bs, 3, image_size, image_size, device=device)
            if use_cl:
                x = x.to(memory_format=torch.channels_last)
            y = torch.full((bs,), float(mean), device=device)
            for g in opt.param_groups:
                g["lr"] = 0.0
            model.train()
            loss = train_step(model, teacher, proj, x, y, age_loss, mean, std, args, use_amp, amp_dtype, device)
            loss.backward()
            opt.step()
    except _OOM:
        ok = False
    finally:
        for g, lr in zip(opt.param_groups, lrs):
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        opt.state.clear()
        torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    return ok, peak


class Domain:
    """One training dataset: cohort, patient split, the frames that are trained on
    (healthy train / val) and the frame that is only ever scored (test partition
    plus the never-trained non-healthy rows)."""

    def __init__(self, name: str, root: str, dataset: str, healthy: str, seed: int, image_ext: str,
                 exclude_pathology: bool = False, min_age=None, max_age=None,
                 fold: Optional[int] = None, n_folds: int = 5, fold_seed: int = 42):
        from brset_dataset import load_any                      # noqa: E402
        src = load_any(root, dataset, image_ext=image_ext)
        self.name, self.root, self.dataset, self.healthy = name, root, dataset, healthy
        self.images_dir, self.csv = src["images_dir"], src["csv"]
        self.cohort = build_cohort(src["df"], healthy=healthy, exclude_pathology=exclude_pathology,
                                   raw_csv=(src["csv"] if exclude_pathology else None),
                                   image_ext=image_ext, min_age=min_age, max_age=max_age)
        if self.cohort["healthy"].sum() == 0:
            raise SystemExit(f"[fatal] {dataset} @ {root}: no healthy images under --healthy {healthy}; "
                             f"run --inspect and check the exclusion reasons.")
        # --fold: a fixed K-fold partition (fold_seed), independent of the training seed
        self.cohort["split"] = (split_by_patient(self.cohort, seed=seed) if fold is None else
                                split_by_patient_fold(self.cohort, fold, n_folds, seed=fold_seed))
        c = self.cohort
        self.tr = c[(c["split"] == "train") & c["healthy"]].reset_index(drop=True)
        self.va = c[(c["split"] == "val") & c["healthy"]].reset_index(drop=True)
        self.sc = c[(c["split"] == "test") | ~c["healthy"]].reset_index(drop=True)
        self.sc["cohort"] = np.where(self.sc["healthy"], "healthy", "nonhealthy")
        self.fit: Optional[Dict[str, float]] = None
        self.train_ds = self.val_ds = self.sc_ds = None
        self.val_loader = self.sc_loader = None

    def report(self) -> str:
        return cohort_report(self.cohort, self.cohort["split"], self.healthy, f"{self.dataset} @ {self.root}")

    def build(self, mk, dl) -> None:
        self.train_ds = mk(self.tr, "train", self.images_dir)
        self.val_ds = mk(self.va, "val", self.images_dir)
        self.sc_ds = mk(self.sc, "val", self.images_dir)
        self.val_loader, self.sc_loader = dl(self.val_ds, shuffle=False), dl(self.sc_ds, shuffle=False)
        if len(self.train_ds) == 0 or len(self.val_ds) == 0:
            raise SystemExit(f"[fatal] {self.dataset}: empty healthy train ({len(self.train_ds)}) or val "
                             f"({len(self.val_ds)}) set: either the images are missing (check --root / "
                             f"--image-ext; cohort rows train={len(self.tr)} val={len(self.va)}) or the "
                             f"--healthy {self.healthy} cohort is too small for a 70/10/20 patient split.")

    def score_sets(self, model, device) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
        sc = score_frame(model, self.sc_ds, self.sc, self.sc_loader, device)
        sc["gap_corrected"] = bias_apply(sc["age"], sc["gap"], self.fit)
        sub = {"test_healthy": sc[(sc["split"] == "test") & (sc["cohort"] == "healthy")],
               "test_all": sc[sc["split"] == "test"],
               "test_nonhealthy": sc[(sc["split"] == "test") & (sc["cohort"] == "nonhealthy")],
               "unseen_nonhealthy": sc[(sc["split"] != "test") & (sc["cohort"] == "nonhealthy")]}
        res = {k: _with_corrected(regression_metrics(f["age"], f["pred_age"], f["patient"]),
                                  f["age"], f["pred_age"], self.fit) for k, f in sub.items()}
        return sc, res


def _print_in_domain(name: str, res: Dict[str, Dict[str, object]]) -> None:
    th = res["test_healthy"]
    print(f"\n=== TEST {name} healthy (in-domain, held-out patients, n={th['n']}, {th['n_patients']} patients) ===")
    if th["n"]:
        print(f"  MAE={th['mae']:.2f}y  RMSE={th['rmse']:.2f}  r={th['r']:.3f}  R2={th['r2']:.3f}  "
              f"patient-level MAE={th['patient_mae']:.2f}y  mean gap={th['mean_gap']:+.2f} "
              f"(corrected {th['mean_gap_corrected']:+.2f})")
        print(f"  MAE by age bin: {fmt_bins(th['by_bin'])}")
    for k in ("test_all", "test_nonhealthy", "unseen_nonhealthy"):
        m = res[k]
        if m["n"]:
            print(f"  {k:<18} n={m['n']:<6} MAE={m['mae']:.2f}y  r={m['r']:.3f}  "
                  f"gap={m['mean_gap']:+.2f}  corrected gap={m['mean_gap_corrected']:+.2f}")
    if res["test_nonhealthy"]["n"] and th["n"]:
        d = res["test_nonhealthy"]["mean_gap_corrected"] - th["mean_gap_corrected"]
        print(f"  non-healthy minus healthy corrected gap (test): {d:+.2f}y  (one seed, descriptive)")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Retinal age regression: BRSET healthy cohort -> mBRSET.")
    p.add_argument("--root", required=True, help="Training dataset root (BRSET).")
    p.add_argument("--dataset", default="brset", choices=list(DATASET_CHOICES))
    p.add_argument("--external-test-root", default=None, help="mBRSET root, scored zero-shot.")
    p.add_argument("--external-test-dataset", default="mbrset", choices=list(DATASET_CHOICES))
    p.add_argument("--external-all", action="store_true",
                   help="Score every external image with an age; default keeps gradable only.")
    p.add_argument("--image-ext", default=".jpg")
    # cohort
    p.add_argument("--healthy", default="nodm", choices=list(HEALTHY_DEFS),
                   help="Training-cohort rule (see module docstring). Default nodm.")
    p.add_argument("--exclude-pathology", action="store_true",
                   help="Also drop patients with any BRSET ophthalmic flag (raw CSV).")
    p.add_argument("--min-age", type=float, default=None)
    p.add_argument("--max-age", type=float, default=None)
    p.add_argument("--fold", type=int, default=None,
                   help="Cross-fitting: fold K of a fixed patient-grouped K-fold partition (--n-folds, "
                        "--fold-seed) replaces the seed-derived 70/10/20 split. Run folds 0..K-1 and pool "
                        "them with pool_age_folds.py: every patient's predicted age then comes from a "
                        "clock that never saw them (bias correction fit per fold on its healthy val rows).")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=42,
                   help="Seed of the fold partition, fixed across folds and training seeds.")
    p.add_argument("--inspect", action="store_true",
                   help="Print the cohort / split report and exit without touching images.")
    # mixed-domain training
    p.add_argument("--extra-train-root", default=None,
                   help="Second training dataset (e.g. mBRSET): its healthy train/val rows join training; "
                        "its test partition and non-healthy rows are only scored. If it is also the "
                        "--external-test-root, the external numbers are computed on those held-out rows.")
    p.add_argument("--extra-train-dataset", default="mbrset", choices=list(DATASET_CHOICES))
    p.add_argument("--extra-healthy", default="dr0", choices=list(HEALTHY_DEFS),
                   help="Healthy rule for the extra dataset (mBRSET has no non-diabetics: dr0).")
    p.add_argument("--extra-weight", type=float, default=1.0,
                   help="Sampling weight multiplier for the extra dataset's training images.")
    # auxiliary training sets (repeatable): more labelled-age retinas, never the external set
    p.add_argument("--aux-train-root", action="append", default=None, metavar="ROOT",
                   help="Auxiliary training dataset (repeatable), e.g. ODIR-5K: its healthy train/val rows "
                        "join training and its val joins checkpoint selection; its test partition and "
                        "non-healthy rows are scored and reported under 'aux'. Never the external set.")
    p.add_argument("--aux-train-dataset", action="append", default=None, choices=list(DATASET_CHOICES),
                   help="Per --aux-train-root (or once for all; default odir).")
    p.add_argument("--aux-healthy", action="append", default=None, choices=list(HEALTHY_DEFS),
                   help="Per --aux-train-root (or once for all; default normal = ODIR 'normal fundus' eyes only).")
    p.add_argument("--aux-weight", action="append", type=float, default=None,
                   help="Per --aux-train-root sampling multiplier (or once for all; default 1.0).")
    # model / recipe
    p.add_argument("--backbone", default="timm:mobilenetv4_conv_small.e2400_r224_in1k",
                   help="mobilenetv3_small or timm:<name> (e.g. timm:mobilenetv4_conv_medium.e500_r256_in1k).")
    p.add_argument("--gcg", default="off", choices=["off", "baseline", "attention", "cbam", "se"],
                   help="Guided Context Gating on the stride-16 feature; mobilenetv3_small only. "
                        "'baseline' is the project's GCG block, the others its ablation variants.")
    p.add_argument("--image-size", type=int, default=384)
    p.add_argument("--head", default="linear", choices=["linear", "ldl"],
                   help="linear: one standardised output. ldl: label distribution over age bins.")
    p.add_argument("--ldl-step", type=float, default=1.0, help="Bin width in years (ldl).")
    p.add_argument("--ldl-sigma", type=float, default=2.0, help="Soft-label SD in years (ldl).")
    p.add_argument("--ldl-l1-weight", type=float, default=1.0, help="Weight of the L1 term on the expectation (ldl).")
    p.add_argument("--ldl-min", type=float, default=None, help="Lowest bin centre (default: train min - 2).")
    p.add_argument("--ldl-max", type=float, default=None, help="Highest bin centre (default: train max + 2).")
    p.add_argument("--loss", default="l1", choices=["l1", "huber", "mse"],
                   help="Linear head: on standardised age. l1 optimises MAE directly.")
    p.add_argument("--huber-delta", type=float, default=1.0, help="In SD units of age.")
    p.add_argument("--age-balance", action="store_true",
                   help="Sample train images with weight 1/sqrt(age-bin frequency) to lift the tails.")
    p.add_argument("--phone-aug", action="store_true",
                   help="Smartphone-capture simulation in training (downscale, blur, vignette, cast, JPEG, noise).")
    p.add_argument("--tta", action="store_true", help="Average the four flip views at every evaluation.")
    p.add_argument("--teacher", default=None,
                   help="train_retinal_age.py checkpoint to distil from (same --dataset / split seed).")
    p.add_argument("--kd-alpha", type=float, default=0.5, help="Weight of the L1 to the teacher's prediction.")
    p.add_argument("--distill-feat-weight", type=float, default=0.0,
                   help=">0 adds cosine feature matching to the teacher's embedding (linear projection).")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--grad-accum", type=int, default=1,
                   help="Micro-batches per optimizer step (effective batch = batch-size x this).")
    p.add_argument("--auto-batch", dest="auto_batch", action="store_true", default=None,
                   help="CUDA default: probe one training step at --batch-size and halve the batch "
                        "(doubling --grad-accum) until it fits the card. Same effective batch.")
    p.add_argument("--no-auto-batch", dest="auto_batch", action="store_false")
    p.add_argument("--max-oom-skips", type=int, default=20,
                   help="Training batches that may be skipped after a mid-run CUDA OOM (a neighbour "
                        "grabbing memory) before the run is abandoned.")
    p.add_argument("--amp", dest="amp", action="store_true", default=None)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--nondeterministic", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--gpu-aug", dest="gpu_aug", action="store_true", default=None)
    p.add_argument("--no-gpu-aug", dest="gpu_aug", action="store_false")
    p.add_argument("--no-recalibrate", action="store_true",
                   help="Skip the device-side linear recalibration of the external set.")
    p.add_argument("--recal-group", default="dr0", choices=["dr0", "all"],
                   help="External rows the recalibration is fit on (2-fold, patient-grouped).")
    p.add_argument("--bn-adapt", action="store_true",
                   help="AdaBN on the external IMAGES (no labels) -> 'external_bnadapt'.")
    p.add_argument("--bn-adapt-batches", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-dir", default="ck_retinal_age")
    p.add_argument("--run-name", default=None)
    p.add_argument("--results-json", default=None)
    return p



def fold_kwargs(args) -> Dict[str, object]:
    """--fold / --n-folds / --fold-seed for every Domain (primary, mixed-in, auxiliary):
    each dataset's own patients are partitioned with the same fold index and seed."""
    return {"fold": args.fold, "n_folds": args.n_folds, "fold_seed": args.fold_seed}


def build_aux_domains(args, prim: "Domain", extra: Optional["Domain"]) -> List["Domain"]:
    """The ``--aux-train-root`` sets as Domains, in CLI order, each carrying ``.weight``.

    ``--aux-train-dataset`` / ``--aux-healthy`` / ``--aux-weight`` are given once per
    root, once for all roots, or not at all (odir / normal / 1.0). An auxiliary root
    that is also the primary, mixed-in or external root is refused: the rows would
    be trained on and scored as external at once.
    """
    roots = list(args.aux_train_root or [])
    if not roots:
        return []

    def expand(vals, flag, default):
        vals = list(vals or [])
        if not vals:
            return [default] * len(roots)
        if len(vals) == 1:
            return vals * len(roots)
        if len(vals) != len(roots):
            raise SystemExit(f"[fatal] {flag} given {len(vals)} times for {len(roots)} --aux-train-root")
        return vals
    datasets = expand(args.aux_train_dataset, "--aux-train-dataset", "odir")
    healthy = expand(args.aux_healthy, "--aux-healthy", "normal")
    weights = expand(args.aux_weight, "--aux-weight", 1.0)
    real = lambda q: os.path.realpath(os.path.expanduser(str(q)))
    taken = {real(prim.root)} | ({real(extra.root)} if extra is not None else set()) \
        | ({real(args.external_test_root)} if args.external_test_root else set())
    out = []
    for r, ds, h, w in zip(roots, datasets, healthy, weights):
        if real(r) in taken:
            raise SystemExit(f"[fatal] --aux-train-root {r} is also the primary / mixed-in / external root: "
                             f"an auxiliary set only joins training, it is never scored as external "
                             f"(use --extra-train-root for the held-out mixed-in domain)")
        taken.add(real(r))
        d = Domain(f"aux:{ds}", r, ds, h, args.seed, args.image_ext, min_age=args.min_age, max_age=args.max_age,
                   **fold_kwargs(args))
        d.weight = float(w)
        print(d.report())
        print(f"[info] auxiliary training set: {ds} healthy={h} train/val rows join training (x{w}); "
              f"its test partition + non-healthy rows are scored only, never used as external")
        out.append(d)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rp = os.path.realpath
    if args.external_test_root and rp(args.root) == rp(args.external_test_root):
        raise SystemExit("[fatal] --root and --external-test-root are the same directory")
    if args.extra_train_root and rp(args.root) == rp(args.extra_train_root):
        raise SystemExit("[fatal] --root and --extra-train-root are the same directory")
    held_out = bool(args.external_test_root and args.extra_train_root
                    and rp(args.external_test_root) == rp(args.extra_train_root))

    if args.fold is not None and not 0 <= args.fold < args.n_folds:
        raise SystemExit(f"[fatal] --fold {args.fold} is outside 0..{args.n_folds - 1}")
    prim = Domain("primary", args.root, args.dataset, args.healthy, args.seed, args.image_ext,
                  exclude_pathology=args.exclude_pathology, min_age=args.min_age, max_age=args.max_age,
                  **fold_kwargs(args))
    print(prim.report())
    extra = None
    if args.extra_train_root:
        extra = Domain("extra", args.extra_train_root, args.extra_train_dataset, args.extra_healthy,
                       args.seed, args.image_ext, min_age=args.min_age, max_age=args.max_age,
                       **fold_kwargs(args))
        print(extra.report())
        print(f"[info] mixed-domain training: {extra.dataset} healthy train/val rows join training; "
              f"its test partition + non-healthy rows are scored only")
    aux = build_aux_domains(args, prim, extra)
    ext_df, ext_images = None, None
    if args.external_test_root and not held_out:
        from brset_dataset import load_any                      # noqa: E402
        ext = load_any(args.external_test_root, args.external_test_dataset, image_ext=args.image_ext)
        ext_images = ext["images_dir"]
        ext_df = build_cohort(ext["df"], healthy="gradable")
        if not args.external_all:
            ext_df = ext_df[ext_df["gradable"] == 1.0].reset_index(drop=True)
        print(cohort_report(ext_df, None, "gradable" if not args.external_all else "all",
                            f"external {args.external_test_dataset} @ {args.external_test_root}"))
    elif held_out:
        print(f"[info] external = the mixed-in dataset: scored on its HELD-OUT rows only "
              f"(test partition + never-trained non-healthy rows, n={len(extra.sc)})")
    if args.inspect:
        print("\n[inspect] no images touched; drop --inspect to train.")
        return 0

    seed_everything(args.seed, deterministic=not args.nondeterministic)
    device = pick_device()
    run_name = args.run_name or f"student_seed{args.seed}"
    os.makedirs(args.ckpt_dir, exist_ok=True)
    ckpt = os.path.join(args.ckpt_dir, f"{run_name}.pt")

    gpu_aug = args.gpu_aug if args.gpu_aug is not None else (device.type == "cuda")
    train_tf = make_train_transform(args.image_size, args.phone_aug, cpu_full=not gpu_aug)

    def mk(df, sp, d):
        common = dict(csv=df, images_dir=d, task="age", image_size=args.image_size,
                      drop_missing_files=True, fov_crop=True)
        if sp == "train":
            return MBRSETDataset(split="train", transform=train_tf, **common)
        return MBRSETDataset(split="val", **common)

    g = torch.Generator(); g.manual_seed(args.seed)
    dl = lambda ds, **kw: DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                                     worker_init_fn=seed_worker, generator=g,
                                     pin_memory=(device.type == "cuda"),
                                     persistent_workers=(args.num_workers > 0), **kw)
    dev_aug = DeviceAug() if gpu_aug else None
    prim.build(mk, dl)
    if extra is not None:
        extra.build(mk, dl)
    for d in aux:
        d.build(mk, dl)
    if held_out:
        ext_ds, ext_loader, ext_base, ext_name = extra.sc_ds, extra.sc_loader, extra.sc, extra.dataset
    elif ext_df is not None:
        ext_ds = mk(ext_df, "val", ext_images)
        ext_loader, ext_base, ext_name = dl(ext_ds, shuffle=False), ext_df, args.external_test_dataset
    else:
        ext_ds = ext_loader = ext_base = ext_name = None

    from torch.utils.data import ConcatDataset
    train_sets = [prim.train_ds] + ([extra.train_ds] if extra is not None else []) + [d.train_ds for d in aux]
    train_ds = ConcatDataset(train_sets) if len(train_sets) > 1 else prim.train_ds
    ages = torch.cat([ds.labels for ds in train_sets]).numpy().astype(np.float64)
    # Standardise the target on the TRAIN ages: the head starts near the mean
    # instead of climbing from 0 to ~55 years.
    mean, std = float(ages.mean()), float(max(ages.std(), 1e-6))

    n_scored = len(prim.sc_ds) + (len(extra.sc_ds) if extra is not None else 0) + sum(len(d.sc_ds) for d in aux)
    print(f"[info] device : {device}")
    print(f"[info] train  : {args.dataset} @ {args.root}   healthy={args.healthy}"
          + ("  +exclude-pathology" if args.exclude_pathology else "")
          + (f"   + {extra.dataset} @ {extra.root} healthy={extra.healthy} (x{args.extra_weight})"
             if extra is not None else "")
          + "".join(f"   + aux {d.dataset} @ {d.root} healthy={d.healthy} (x{d.weight:g})" for d in aux))
    print(f"[info] splits : train={len(train_ds)} val={len(prim.val_ds)}"
          + (f"+{len(extra.val_ds)}" if extra is not None else "")
          + "".join(f"+{len(d.val_ds)}" for d in aux) + f" (healthy)  scored={n_scored} "
          f"(test all + non-healthy)" + (f"  external={len(ext_ds)}" if ext_ds is not None else "")
          + ("  [external = held-out rows of the mixed-in set]" if held_out else ""))
    print(f"[info] target : age mean={mean:.1f} sd={std:.1f}")

    # Sampler: age balance and/or per-domain weights (ConcatDataset order: primary,
    # mixed-in, then each auxiliary set); plain shuffle otherwise.
    w = np.ones(len(train_ds), dtype=np.float64)
    if args.age_balance:
        b = age_bin(ages)
        freq = np.bincount(b, minlength=len(AGE_BIN_LABELS)).astype(np.float64)
        w *= 1.0 / np.sqrt(np.maximum(freq[b], 1.0))
    dom_w = ([float(args.extra_weight)] if extra is not None else []) + [d.weight for d in aux]
    off = len(prim.train_ds)
    for ds_i, wt in zip(train_sets[1:], dom_w):
        w[off:off + len(ds_i)] *= wt
        off += len(ds_i)
    sampler = None
    if args.age_balance or any(wt != 1.0 for wt in dom_w):
        sampler = WeightedRandomSampler(torch.as_tensor(w / w.sum(), dtype=torch.double),
                                        num_samples=len(train_ds), replacement=True, generator=g)

    centers = None
    if args.head == "ldl":
        lo = args.ldl_min if args.ldl_min is not None else np.floor(ages.min()) - 2
        hi = args.ldl_max if args.ldl_max is not None else np.ceil(ages.max()) + 2
        centers = ldl_centers(lo, hi, args.ldl_step)
    try:
        model = RetinalAgeModel(args.backbone, args.image_size, args.head, centers, mean, std,
                                dropout=args.dropout, pretrained=not args.no_pretrained, gcg=args.gcg).to(device)
    except ValueError as e:
        raise SystemExit(f"[fatal] {e}")
    model.tta = bool(args.tta)
    use_cl = device.type == "cuda" and args.nondeterministic
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[info] model  : {args.backbone}, {n_params/1e6:.3f}M params, head={args.head}"
          + (f" ({model.n_bins} bins of {args.ldl_step}y, sigma={args.ldl_sigma})" if args.head == "ldl" else "")
          + (f"  tta={'on' if args.tta else 'off'}") + (f"  gcg={args.gcg}" if args.gcg != "off" else ""))

    teacher, proj, t_args = None, None, {}
    if args.teacher:
        with torch.random.fork_rng(devices=[]):
            teacher, t_args, t_val = load_age_teacher(args.teacher, device, args.dataset, args.root,
                                                      args.extra_train_root, args.aux_train_root)
        if int(t_args.get("seed", args.seed)) != args.seed:
            print(f"[warn] teacher seed {t_args.get('seed')} != student seed {args.seed}: different "
                  f"patient split, the teacher may have trained on this run's test images.")
        t_mae = (t_val.get("primary") or t_val).get("mae", float("nan")) if isinstance(t_val, dict) else float("nan")
        print(f"[info] teacher: {t_args.get('backbone')} from {args.teacher}  (teacher val MAE {t_mae:.2f}y; "
              f"alpha={args.kd_alpha} feat_w={args.distill_feat_weight})")
        if args.distill_feat_weight > 0:
            proj = nn.Linear(model.feat_dim, teacher.feat_dim).to(device)

    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    use_amp = args.amp if args.amp is not None else (device.type == "cuda")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    print(f"[info] amp    : {('on(' + str(amp_dtype).split('.')[-1] + ')') if use_amp else 'off'}  "
          f"gpu_aug={'on' if gpu_aug else 'off'}  phone_aug={'on' if args.phone_aug else 'off'}  "
          f"loss={args.loss if args.head == 'linear' else 'kl+l1'}  "
          f"age_balance={'on' if args.age_balance else 'off'}")

    def age_loss(years: torch.Tensor, out: torch.Tensor, y_age: torch.Tensor) -> torch.Tensor:
        z = (y_age.float() - mean) / std
        pz = (years.float() - mean) / std
        if args.head == "ldl":
            tgt = soft_labels(y_age, model.centers, args.ldl_sigma)
            kl = F.kl_div(F.log_softmax(out.float(), dim=1), tgt, reduction="batchmean")
            return kl + args.ldl_l1_weight * F.l1_loss(pz, z)
        if args.loss == "l1":
            return F.l1_loss(pz, z)
        if args.loss == "huber":
            return F.smooth_l1_loss(pz, z, beta=args.huber_delta)
        return F.mse_loss(pz, z)

    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warm = max(0, min(args.warmup_epochs, args.epochs - 1))
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - warm))
    sched = (torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm), cos],
        milestones=[warm]) if warm > 0 else cos)
    csv_log = CSVLogger(os.path.join(args.ckpt_dir, f"{run_name}_metrics.csv"))

    # --- fit the batch to the card: probe, halve + accumulate until one step succeeds ---
    bs, accum = int(args.batch_size), max(1, int(args.grad_accum))
    auto_batch = args.auto_batch if args.auto_batch is not None else (device.type == "cuda")
    peak_probe = 0.0
    if auto_batch:
        while True:
            ok, peak_probe = fits_in_memory(model, teacher, proj, opt, bs, args.image_size, device, age_loss,
                                            mean, std, args, use_amp, amp_dtype, use_cl)
            if ok:
                break
            if bs < 8:
                raise SystemExit(f"[fatal] a training step does not fit this GPU even at batch {bs} "
                                 f"({args.backbone} @ {args.image_size}px); lower --image-size or free the card.")
            print(f"[warn] batch {bs} @ {args.image_size}px does not fit the GPU; trying {bs // 2} "
                  f"with grad-accum x2 (same effective batch)")
            bs //= 2; accum *= 2
        total_gb = torch.cuda.get_device_properties(device).total_memory / 2 ** 30
        print(f"[info] batch  : {bs} x accum {accum} (effective {bs * accum}); probe peak "
              f"{peak_probe:.1f} of {total_gb:.1f} GiB")
    train_loader = DataLoader(train_ds, batch_size=bs, sampler=sampler, shuffle=(sampler is None),
                              drop_last=True, num_workers=args.num_workers, worker_init_fn=seed_worker,
                              generator=g, pin_memory=(device.type == "cuda"),
                              persistent_workers=(args.num_workers > 0))
    oom_skips = 0

    def eval_split(m, dom: Domain):
        sf = score_frame(m, dom.val_ds, dom.va, dom.val_loader, device)
        return regression_metrics(sf["age"], sf["pred_age"], sf["patient"]), sf

    def pooled_mae(vms) -> float:
        n = sum(v["n"] for v in vms)
        return sum(v["mae"] * v["n"] for v in vms) / n if n else float("nan")

    best_mae, best_epoch, since = float("inf"), -1, 0
    print(f"\n=== training up to {args.epochs} epochs (healthy val MAE selects best"
          f"{', pooled over all training domains' if (extra is not None or aux) else ''}) ===")
    def optimizer_step():
        scaler.step(opt); scaler.update()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)

    for epoch in range(1, args.epochs + 1):
        model.train()
        run, nb, micro, t_ep = 0.0, 0, 0, time.time()
        opt.zero_grad(set_to_none=True)
        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            if dev_aug is not None:
                x = dev_aug(x)
            if use_cl:
                x = x.to(memory_format=torch.channels_last)
            try:
                loss = train_step(model, teacher, proj, x, y, age_loss, mean, std, args, use_amp, amp_dtype, device)
                scaler.scale(loss / accum).backward()
            except _OOM:
                # A neighbour on the card took memory mid-run: drop this micro-batch (and the
                # partial accumulation), free what we hold, carry on. Bounded, then fatal.
                oom_skips += 1
                opt.zero_grad(set_to_none=True); micro = 0
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  [warn] CUDA OOM on a training batch (skip {oom_skips}/{args.max_oom_skips}); "
                      f"another process may be using this GPU", flush=True)
                if oom_skips > args.max_oom_skips:
                    raise SystemExit(f"[fatal] {oom_skips} training batches lost to CUDA OOM; free the "
                                     f"GPU or lower --batch-size / --image-size and rerun (the sweep resumes).")
                continue
            micro += 1; nb += 1
            run = run + loss.detach()
            if micro == accum:
                optimizer_step(); micro = 0
            if args.log_every and nb % args.log_every == 0:
                el = time.time() - t_ep
                print(f"    step {nb}/{len(train_loader)}  loss={float(run)/nb:.4f}  "
                      f"{nb*bs/el:.0f} img/s  ({el:.0f}s)", flush=True)
        if micro:                                   # leftover micro-batches at the epoch end
            optimizer_step()
        run = float(run) / max(nb, 1)
        eval_model = ema.ema if ema is not None else model
        vm_p, _ = eval_split(eval_model, prim)
        vm_e = eval_split(eval_model, extra)[0] if extra is not None else None
        vm_a = [eval_split(eval_model, d)[0] for d in aux]
        sel = pooled_mae([vm_p] + ([vm_e] if vm_e else []) + vm_a)
        tag = ""
        if sel < best_mae:
            best_mae, best_epoch, since = sel, epoch, 0
            torch.save({"model": eval_model.net.state_dict(), "head": model.head_spec(),
                        "target_norm": {"mean": mean, "std": std}, "epoch": epoch,
                        "val": {"primary": vm_p, "extra": vm_e, "aux": vm_a, "mae": sel},
                        "use_gcg": False, "task": TASK, "regression": True, "num_classes": None,
                        "selection_metric": "mae", "args": vars(args)}, ckpt)
            tag = "  <- best"
        else:
            since += 1
        mem = (f"  peak {torch.cuda.max_memory_allocated(device) / 2 ** 30:.1f}GiB"
               if (epoch == 1 and device.type == "cuda") else "")
        print(f"  epoch {epoch:3d}/{args.epochs}  loss={run:.4f}  val_MAE={vm_p['mae']:.2f}y"
              + (f"/{vm_e['mae']:.2f}y" if vm_e else "") + f"  r={vm_p['r']:.3f}  "
              f"gap={vm_p['mean_gap']:+.2f}  [{time.time()-t_ep:.0f}s]{mem}{tag}", flush=True)
        csv_log.log({"epoch": epoch, "train_loss": round(run, 5), "val_mae_pooled": round(sel, 5),
                     **{f"val_{k}": round(v, 5) for k, v in vm_p.items()
                        if isinstance(v, float) and k != "n"}})
        sched.step()
        if args.patience and since >= args.patience:
            print(f"  early stop: no val MAE gain for {args.patience} epochs")
            break
    csv_log.close()
    print(f"[info] selection: best val MAE={best_mae:.3f}y @ epoch {best_epoch}")

    model.net.load_state_dict(torch.load(ckpt, map_location=device)["model"])

    # --- bias correction per domain, from its healthy VAL predictions of the best model ---
    vm, vf = eval_split(model, prim)
    prim.fit = bias_fit(vf["age"], vf["gap"]); prim.fit["fit_on"] = "val_healthy"
    _with_corrected(vm, vf["age"], vf["pred_age"], prim.fit)
    print(f"\n=== VAL {prim.dataset} (healthy, best checkpoint) ===  MAE={vm['mae']:.2f}y  r={vm['r']:.3f}  "
          f"gap-vs-age slope={vm['gap_age_slope']:+.3f}/y")
    print(f"  bias correction: gap = {prim.fit['a']:+.2f} {prim.fit['b']:+.4f}*age  (n={prim.fit['n']}); "
          f"corrected gap is what disease analyses should use")
    vm_extra = None
    if extra is not None:
        vm_extra, vfe = eval_split(model, extra)
        extra.fit = bias_fit(vfe["age"], vfe["gap"]); extra.fit["fit_on"] = f"val_healthy_{extra.dataset}"
        _with_corrected(vm_extra, vfe["age"], vfe["pred_age"], extra.fit)
        print(f"=== VAL {extra.dataset} (healthy, best checkpoint) ===  MAE={vm_extra['mae']:.2f}y  "
              f"r={vm_extra['r']:.3f}; its own bias correction: gap = {extra.fit['a']:+.2f} "
              f"{extra.fit['b']:+.4f}*age  (n={extra.fit['n']})")
    aux_val = []
    for d in aux:
        vm_a, vfa = eval_split(model, d)
        d.fit = bias_fit(vfa["age"], vfa["gap"]); d.fit["fit_on"] = f"val_healthy_{d.dataset}"
        _with_corrected(vm_a, vfa["age"], vfa["pred_age"], d.fit)
        aux_val.append(vm_a)
        print(f"=== VAL {d.dataset} (auxiliary, healthy, best checkpoint) ===  MAE={vm_a['mae']:.2f}y  "
              f"r={vm_a['r']:.3f}; its own bias correction: gap = {d.fit['a']:+.2f} {d.fit['b']:+.4f}*age")

    # --- in-domain scoring: test partition (healthy + non-healthy), never-trained non-healthy ---
    sc_p, res_sets = prim.score_sets(model, device)
    _print_in_domain(prim.dataset, res_sets)
    th = res_sets["test_healthy"]
    sc_e, res_extra = (extra.score_sets(model, device) if extra is not None else (None, {}))
    if extra is not None:
        _print_in_domain(f"{extra.dataset} (mixed-in domain)", res_extra)
    aux_scored = [d.score_sets(model, device) for d in aux]
    for d, (_, res_a) in zip(aux, aux_scored):
        _print_in_domain(f"{d.dataset} (auxiliary training set)", res_a)

    # --- external ---
    em, em_by_dr, ef = None, None, None
    er, er_by_dr, rinfo = None, None, None
    ext_fit = extra.fit if held_out else prim.fit
    if ext_loader is not None:
        if held_out:
            ef = sc_e.copy()
            title = f"EXTERNAL {ext_name} (held-out rows of the mixed-in domain: test partition + non-healthy)"
        else:
            ef = score_frame(model, ext_ds, ext_base, ext_loader, device)
            ef["gap_corrected"] = bias_apply(ef["age"], ef["gap"], ext_fit)
            title = f"EXTERNAL {ext_name} (zero-shot)"
        em = _with_corrected(regression_metrics(ef["age"], ef["pred_age"], ef["patient"]),
                             ef["age"], ef["pred_age"], ext_fit)
        em_by_dr = _by_dr(ef, ext_fit)
        _print_external(title, em, em_by_dr, th,
                        corrected_note=("fit within this set (mixed-in domain)" if held_out else
                                        "in-domain healthy-val fit; NOT valid within the external set"))
        if not args.no_recalibrate:
            ef, rinfo = recalibrate_external(ef, args.seed, group=args.recal_group)
            if rinfo is None:
                print("\n[warn] external recalibration skipped: fewer than 4 calibration "
                      "patients or near-constant predictions")
            else:
                er, er_by_dr = _recal_metrics(ef, rinfo)
                _print_recal(ext_name, "zero-shot" if not held_out else "held-out", er, er_by_dr, rinfo, th)

    result = {"task": TASK, "seed": args.seed, "backbone": args.backbone, "head": model.head_spec(),
              "fold": args.fold, "n_folds": args.n_folds if args.fold is not None else None,
              "fold_seed": args.fold_seed if args.fold is not None else None,
              "gcg": args.gcg,
              "tta": bool(args.tta), "phone_aug": bool(args.phone_aug),
              "train_dataset": args.dataset, "healthy": args.healthy,
              "exclude_pathology": args.exclude_pathology,
              "cohort": {"n_images": int(len(prim.cohort)), "n_patients": int(prim.cohort["patient"].nunique()),
                         "n_healthy_images": int(prim.cohort["healthy"].sum()),
                         "n_healthy_patients": int(prim.cohort.loc[prim.cohort["healthy"], "patient"].nunique()),
                         "exclusions": {k: int(v) for k, v in
                                        prim.cohort.loc[~prim.cohort["healthy"], "exclusion"].value_counts().items()}},
              "n_train": len(train_ds), "n_val": len(prim.val_ds), "n_scored": len(prim.sc_ds),
              "target_norm": {"mean": mean, "std": std},
              "best_val_mae": best_mae, "best_epoch": best_epoch, "selection_metric": "mae",
              "val": vm, "bias_correction": prim.fit, **res_sets,
              "extra_dataset": extra.dataset if extra is not None else None,
              "extra_root": args.extra_train_root, "extra_healthy": args.extra_healthy if extra is not None else None,
              "extra_weight": args.extra_weight if extra is not None else None,
              "n_extra_train": len(extra.train_ds) if extra is not None else 0,
              "n_extra_val": len(extra.val_ds) if extra is not None else 0,
              "n_extra_scored": len(extra.sc_ds) if extra is not None else 0,
              "extra_val": vm_extra, "extra_bias_correction": extra.fit if extra is not None else None,
              **{f"extra_{k}": v for k, v in res_extra.items()},
              "aux_train_root": list(args.aux_train_root or []),
              "aux": [{"dataset": d.dataset, "root": d.root, "healthy": d.healthy, "weight": d.weight,
                       "n_train": len(d.train_ds), "n_val": len(d.val_ds), "n_scored": len(d.sc_ds),
                       "val": vm_a, "bias_correction": d.fit, **res_a}
                      for d, vm_a, (_, res_a) in zip(aux, aux_val, aux_scored)],
              "external_dataset": ext_name if em else None, "external_held_out": held_out,
              "external": em, "external_by_dr": em_by_dr,
              "n_external": len(ext_ds) if ext_ds is not None else 0,
              "external_bnadapt": None, "external_bnadapt_by_dr": None,
              "recal_group": args.recal_group if not args.no_recalibrate else None,
              "external_recal": er, "external_recal_by_dr": er_by_dr, "external_recal_fit": rinfo,
              "external_bnadapt_recal": None, "external_bnadapt_recal_by_dr": None,
              "external_bnadapt_recal_fit": None,
              "domain_gap_mae": (em["mae"] - th["mae"]) if (em and th["n"]) else None,
              "domain_gap_mae_recal": (er["mae"] - th["mae"]) if (er and th["n"]) else None,
              "teacher": args.teacher, "teacher_ckpt": os.path.abspath(args.teacher) if args.teacher else None,
              "teacher_backbone": t_args.get("backbone") if args.teacher else None,
              "kd": ({"alpha": args.kd_alpha, "feat_weight": args.distill_feat_weight} if args.teacher else None),
              "amp": bool(use_amp), "params_m": round(n_params / 1e6, 4),
              "batch_size_used": bs, "grad_accum_used": accum, "oom_skips": oom_skips,
              "peak_gpu_gib": (round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
                               if device.type == "cuda" else None),
              "predictions_csv": os.path.abspath(os.path.join(args.ckpt_dir, f"{run_name}_predictions.csv")),
              "args": vars(args)}

    def write_results():
        if args.results_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.results_json)), exist_ok=True)
            with open(args.results_json, "w") as f:
                json.dump(result, f, indent=2)
            print(f"[info] wrote {args.results_json}")

    def write_predictions(ext_frame):
        frames = [_pred_rows(sc_p, prim.dataset)]
        if extra is not None:
            frames.append(_pred_rows(ext_frame if held_out and ext_frame is not None else sc_e, extra.dataset))
        frames += [_pred_rows(sc_a, d.dataset) for d, (sc_a, _) in zip(aux, aux_scored)]
        if ext_frame is not None and not held_out:
            e = ext_frame.copy(); e["split"] = "external"; e["cohort"] = "external"
            frames.append(_pred_rows(e, ext_name))
        out = pd.concat(frames, ignore_index=True)
        out["fold"] = args.fold if args.fold is not None else -1
        out.to_csv(result["predictions_csv"], index=False)
        print(f"[info] wrote {result['predictions_csv']} ({len(out)} rows)")

    # Written BEFORE the optional BN adaptation: a crash there must not lose the
    # zero-shot numbers and the predictions table.
    ck = torch.load(ckpt, map_location="cpu")
    ck["bias_correction"] = prim.fit
    ck["extra_bias_correction"] = extra.fit if extra is not None else None
    ck["aux_bias_corrections"] = {d.dataset: d.fit for d in aux}
    torch.save(ck, ckpt)
    write_results()
    write_predictions(ef)

    if ext_loader is not None and args.bn_adapt:
        g_bn = torch.Generator(); g_bn.manual_seed(args.seed)
        bn_loader = DataLoader(ext_ds, batch_size=args.batch_size, shuffle=True, generator=g_bn,
                               num_workers=args.num_workers, worker_init_fn=seed_worker,
                               pin_memory=(device.type == "cuda"))
        model.tta = False                           # adapt on plain views, 1x cost
        adapted, n_bn = adapt_bn(model, bn_loader, device, max_batches=args.bn_adapt_batches)
        model.tta = adapted.tta = bool(args.tta)
        result["bn_layers"] = n_bn
        if n_bn == 0:
            print(f"\n[warn] no BatchNorm layers in {args.backbone}; --bn-adapt is a no-op.")
        else:
            ea = score_frame(adapted, ext_ds, ext_base, ext_loader, device)
            ea["gap_corrected"] = bias_apply(ea["age"], ea["gap"], ext_fit)
            ema_m = _with_corrected(regression_metrics(ea["age"], ea["pred_age"], ea["patient"]),
                                    ea["age"], ea["pred_age"], ext_fit)
            ema_by_dr = _by_dr(ea, ext_fit)
            _print_external(f"EXTERNAL {ext_name} after AdaBN ({n_bn} BN layers, label-free, transductive)",
                            ema_m, ema_by_dr, th,
                            corrected_note=("fit within this set" if held_out else
                                            "in-domain healthy-val fit; NOT valid within the external set"))
            print(f"  BN-adapt effect on MAE: {em['mae']:.2f} -> {ema_m['mae']:.2f}y  "
                  f"delta={ema_m['mae'] - em['mae']:+.2f}  (paired within this run)")
            ea_r, ea_r_by_dr, rinfo_a = None, None, None
            if not args.no_recalibrate:
                ea, rinfo_a = recalibrate_external(ea, args.seed, group=args.recal_group)
                if rinfo_a is not None:
                    ea_r, ea_r_by_dr = _recal_metrics(ea, rinfo_a)
                    _print_recal(ext_name, "after AdaBN", ea_r, ea_r_by_dr, rinfo_a, th)
            ren = {"pred_age": "pred_age_bnadapt", "gap": "gap_bnadapt",
                   "gap_corrected": "gap_bnadapt_corrected",
                   "pred_age_recal": "pred_age_bnadapt_recal", "gap_recal": "gap_bnadapt_recal",
                   "gap_recal_corrected": "gap_bnadapt_recal_corrected"}
            keep = ["file"] + [c for c in ren if c in ea.columns]
            ef = ef.merge(ea[keep].rename(columns=ren), on="file", how="left")
            ck = torch.load(ckpt, map_location="cpu")
            ck["model_bnadapt"] = {k: v.detach().cpu() for k, v in adapted.net.state_dict().items()}
            ck["bn_adapt"] = {"dataset": ext_name, "root": args.external_test_root,
                              "batches": args.bn_adapt_batches or "all", "bn_layers": n_bn,
                              "transductive": True, "external_bnadapt": ema_m}
            torch.save(ck, ckpt)
            result.update({"external_bnadapt": ema_m, "external_bnadapt_by_dr": ema_by_dr,
                           "external_bnadapt_recal": ea_r, "external_bnadapt_recal_by_dr": ea_r_by_dr,
                           "external_bnadapt_recal_fit": rinfo_a, "bn_adapt_transductive": True})
            write_results()
            write_predictions(ef)

    done = os.path.join(args.ckpt_dir, f"{run_name}.done")
    with open(done, "w") as f:
        f.write((os.path.abspath(args.results_json) if args.results_json
                 else datetime.datetime.now(datetime.timezone.utc).isoformat()) + "\n")
    print(f"[info] wrote {done}")
    return 0


def recalibrate_external(frame: pd.DataFrame, seed: int, group: str = "dr0",
                         pred_col: str = "pred_age", suffix: str = "_recal"
                         ) -> Tuple[pd.DataFrame, Optional[Dict[str, object]]]:
    """Device-side linear recalibration ``age ≈ c + d·pred`` of an external set.

    Fit on the rows of ``group`` (``dr0``: DR grade 0; ``all``), split into two
    patient-grouped halves by ``seed``. Every calibration row is mapped by the
    fit from the *other* half; rows outside the group by the fit on the whole
    group (they were never fit on). Then a bias correction ``gap = a + b·age``
    is fit on the out-of-fold calibration rows and applied to every row.

    Adds ``pred_age<suffix>``, ``gap<suffix>``, ``gap<suffix>_corrected`` and
    ``recal_fold`` (0/1 for calibration rows, -1 otherwise). Returns
    ``(frame, None)`` untouched when there are fewer than 4 calibration patients
    or the predictions are constant.
    """
    out = frame.copy()
    use_dr0 = (group == "dr0" and "dr_grade" in out.columns and bool((out["dr_grade"] == 0).any()))
    pool_mask = (out["dr_grade"] == 0) if use_dr0 else pd.Series(True, index=out.index)
    pool = out[pool_mask]
    pats = np.array(sorted(pool["patient"].astype(str).unique()))
    # A predictor with under 0.1 y of spread carries no age information; fitting
    # a line through it produces astronomically large, meaningless coefficients.
    if len(pats) < 4 or not np.isfinite(pool[pred_col].std()) or float(pool[pred_col].std()) < 0.1:
        return frame, None
    rng = np.random.default_rng(seed)
    rng.shuffle(pats)
    half = set(pats[: len(pats) // 2])
    in_a = pool["patient"].astype(str).isin(half).to_numpy()
    a_idx, b_idx = pool.index[in_a], pool.index[~in_a]

    def fit(f: pd.DataFrame) -> Dict[str, float]:
        d, c = np.polyfit(f[pred_col].to_numpy(np.float64), f["age"].to_numpy(np.float64), 1)
        return {"c": float(c), "d": float(d), "n": int(len(f))}

    fits = [fit(pool.loc[a_idx]), fit(pool.loc[b_idx])]
    full = fit(pool)
    p = out[pred_col].to_numpy(np.float64)
    rec = full["c"] + full["d"] * p                     # non-calibration rows
    fold = np.full(len(out), -1)
    rec[a_idx] = fits[1]["c"] + fits[1]["d"] * p[a_idx]  # A scored by the fit on B
    rec[b_idx] = fits[0]["c"] + fits[0]["d"] * p[b_idx]
    fold[a_idx], fold[b_idx] = 0, 1
    out["pred_age" + suffix] = rec
    out["gap" + suffix] = rec - out["age"].to_numpy(np.float64)
    out["recal_fold"] = fold
    bc = bias_fit(out.loc[pool.index, "age"], out.loc[pool.index, "gap" + suffix])
    bc["fit_on"] = f"external_{'dr0' if use_dr0 else 'all'}_out_of_fold"
    out["gap" + suffix + "_corrected"] = bias_apply(out["age"], out["gap" + suffix], bc)
    info = {"group": "dr0" if use_dr0 else "all", "n_pool": int(len(pool)),
            "n_pool_patients": int(len(pats)), "folds": fits, "full": full,
            "bias_correction": bc}
    return out, info


def _recal_metrics(frame: pd.DataFrame, rinfo: Dict[str, object]):
    bc = rinfo["bias_correction"]
    m = _with_corrected(regression_metrics(frame["age"], frame["pred_age_recal"], frame["patient"]),
                        frame["age"], frame["pred_age_recal"], bc)
    return m, _by_dr(frame, bc, pred_col="pred_age_recal")


def _print_recal(ext_name: str, stage: str, er, er_by_dr, rinfo, th) -> None:
    _print_external(f"EXTERNAL {ext_name} {stage}, DEVICE-CALIBRATED (2-fold linear fit on "
                    f"{rinfo['group']} patients: n={rinfo['n_pool']}, {rinfo['n_pool_patients']} pts; "
                    f"every row scored out of fold)", er, er_by_dr, th,
                    corrected_note="fit within the external set; use THIS gap for within-set associations")
    print(f"  scale: age ≈ {rinfo['full']['c']:+.1f} + {rinfo['full']['d']:.3f}·pred   "
          f"(d < 1: the model reads age at a compressed scale on this device; "
          f"folds d={rinfo['folds'][0]['d']:.3f}/{rinfo['folds'][1]['d']:.3f})")


def _by_dr(frame: pd.DataFrame, fit, pred_col: str = "pred_age"
           ) -> Optional[Dict[str, Dict[str, object]]]:
    """Metrics per DR stratum of an external frame (grade 0 / 1 / referable >=2)."""
    if "dr_grade" not in frame.columns or frame["dr_grade"].isna().all():
        return None
    groups = {"dr0": frame["dr_grade"] == 0, "dr1": frame["dr_grade"] == 1,
              "referable": frame["dr_grade"] >= 2}
    out = {}
    for k, m in groups.items():
        f = frame[m]
        out[k] = _with_corrected(regression_metrics(f["age"], f[pred_col], f["patient"]),
                                 f["age"], f[pred_col], fit)
    return out


def _print_external(title: str, em: Dict[str, object], by_dr, th: Dict[str, object],
                    corrected_note: str = "in-domain healthy-val fit; NOT valid within "
                                          "the external set") -> None:
    print(f"\n=== {title}, n={em['n']}, {em['n_patients']} patients ===")
    print(f"  MAE={em['mae']:.2f}y  RMSE={em['rmse']:.2f}  r={em['r']:.3f}  "
          f"patient-level MAE={em['patient_mae']:.2f}y  mean gap={em['mean_gap']:+.2f}  "
          f"corrected {em['mean_gap_corrected']:+.2f} ({corrected_note})")
    print(f"  MAE by age bin: {fmt_bins(em['by_bin'])}")
    if th["n"]:
        print(f"  domain gap (external minus in-domain healthy MAE): {em['mae'] - th['mae']:+.2f}y")
    if by_dr:
        print("  by DR grade:")
        for k, m in by_dr.items():
            if m["n"]:
                print(f"    {k:<10} n={m['n']:<5} MAE={m['mae']:.2f}y  gap={m['mean_gap']:+.2f}  "
                      f"corrected={m['mean_gap_corrected']:+.2f}")
        d0, dr = by_dr.get("dr0", {}), by_dr.get("referable", {})
        if d0.get("n") and dr.get("n"):
            print(f"    referable minus dr0 corrected gap: "
                  f"{dr['mean_gap_corrected'] - d0['mean_gap_corrected']:+.2f}y  (one seed, descriptive)")


def _pred_rows(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    cols = ["file", "patient", "split", "cohort", "age", "pred_age", "gap", "gap_corrected"]
    opt = [c for c in META_COLS if c in frame.columns]
    opt += [c for c in ("pred_age_recal", "gap_recal", "gap_recal_corrected", "recal_fold",
                        "pred_age_bnadapt", "gap_bnadapt", "gap_bnadapt_corrected",
                        "pred_age_bnadapt_recal", "gap_bnadapt_recal", "gap_bnadapt_recal_corrected")
            if c in frame.columns]
    out = frame[cols + opt].copy()
    out.insert(0, "dataset", dataset)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
