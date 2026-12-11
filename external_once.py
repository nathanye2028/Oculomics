#!/usr/bin/env python3
"""
external_once.py
================
REPORT §10.20: the 25 frozen cross-validation models on Messidor-2, the once-only
external test. Three commands, in the order the plan runs them:

    # labels and pairing only, no model output: the patient counts the addendum needs
    python external_once.py counts --images <dir> --pairing <sheet> --labels messidor_data.csv

    # before registration: hash everything the look will use; the frozen cutoffs must be
    # reproduced from the runs' saved validation scores. Its SHA-256 goes into the addendum.
    python external_once.py manifest --images <dir> --pairing <sheet> --labels messidor_data.csv \\
        --checkpoints 'ck_cv_mixed/fold*/seed*.pt' --cutoffs exp_external/step1_t085/external_cutoffs.csv \\
        --cutoffs-all exp_external/step1_t085/cutoffs_all.csv --cv-predictions exp_cv/predictions.csv \\
        --runs . --mbrset-root <mBRSET> --out exp_external/manifest.json

    # the look (after the addendum is pushed); --preflight checks everything and scores nothing
    python external_once.py look --manifest exp_external/manifest.json --manifest-sha256 <from the addendum> \\
        --out exp_external/messidor2_once

What the look does
------------------
1. Every hash in the manifest is recomputed: checkpoints, frozen cutoffs, every top-level
   ``*.py`` file and this script's tests, the image list (each file's SHA-256), the
   pairing sheet, the label file and the validation files. The manifest's own SHA-256
   must match the one the addendum names. Any difference refuses the look before the
   ledger is touched.
2. The once-only ledger (``score_once.py``'s) is checked: a completed ``messidor2`` look
   refuses; an opened, never-completed one may be retried with the same checkpoints.
   Then the look is OPENED.
3. The checkpoints re-score 64 of fold 0's mBRSET test photos and must match the runs'
   saved scores (``camera_atlas.check_against_saved``), so the look reads the models as
   the cross-validation did.
4. Every Messidor-2 photo is scored by all 25 checkpoints through the trainers'
   evaluation path (``camera_atlas.score_frame``), from a table built from the image list
   and the pairing sheet alone: no label column has a value. The predictions are written
   and their SHA-256 entered in the ledger BEFORE the label file is opened.
5. The labels (Krause et al.'s adjudicated grades) are read and the verdict computed.

The rule, endpoints and bar (REPORT 10.20)
-----------------------------------------
Patients are exams (pairing sheet). Rule A: each eye's gradable photos averaged, the worse
eye, on ``p_dr_referable``; a Messidor-2 exam has one photo per eye, so each photo is its
own eye unless the sheet gives laterality. Referred at or above the run's frozen cutoff
(validation sensitivity 0.85, Weibull position, truth = referable DR). A patient with no
gradable photo is a retake: reported, not scored.

1. Primary, IDx-DR's definition: truth = ICDR 2 or worse, or DME, in any gradable photo.
2. Secondary, referable DR: truth = ICDR 2 or worse.

Each **passes** if the mean over the 25 runs of sensitivity is at least 0.85 and of
specificity at least 0.825. Reported, not judged: 95 % intervals from 2,000 bootstrap
resamples of Messidor-2 patients and of each fold's validation patients, each cutoff
re-placed; per run and runs meeting both; rule B at 0.85 and rule A at 0.875; the
patient-level AUROC; Messidor-Original and Messidor-Extension separately.

Outputs (``--out``): ``predictions.csv`` (label-free, hashed into the ledger),
``per_run.csv``, ``verdict.json``, ``verdict.txt``.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import socket
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATASET = "messidor2"
TARGET_SENS, TARGET_SPEC = 0.85, 0.825
PRIMARY = ("A", 0.85)
REPORTED = (("B", 0.85), ("A", 0.875))
ENDPOINTS = (("2 IDx-DR definition (DR or DME)", "idx"), ("1 referable DR", "dr"))   # primary first
N_BOOT, BOOT_SEED = 2000, 20261211
IMG_RE = re.compile(r"\.(?:png|jpe?g|tiff?)$", re.I)
TARGETS = ("dr_referable", "edema")
CHECK_TOL = 1e-12


# --------------------------------------------------------------------------- #
# Hashing
# --------------------------------------------------------------------------- #
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_files(repo: str = HERE) -> Dict[str, str]:
    """SHA-256 of every top-level ``*.py`` and this script's tests: the look runs only on the
    registered code (check out the registered commit to run it)."""
    files = sorted(glob.glob(os.path.join(repo, "*.py")))
    t = os.path.join(repo, "tests", "test_external_once.py")
    if os.path.isfile(t):
        files.append(t)
    return {os.path.relpath(f, repo): sha256(f) for f in files}


# --------------------------------------------------------------------------- #
# Pairing sheet, images, labels
# --------------------------------------------------------------------------- #
def stem(name) -> str:
    return os.path.splitext(os.path.basename(str(name).strip()))[0].lower()


def read_pairing(path: str) -> pd.DataFrame:
    """The exam -> photo pairing as rows (exam, listed). Accepts a long sheet (an exam column
    and one image column) or a wide one (two or more image columns per exam row, with or
    without an exam column); CSV with any separator, or Excel."""
    if path.lower().endswith((".xls", ".xlsx")):
        t = pd.read_excel(path, dtype=str)
    else:
        t = pd.read_csv(path, sep=None, engine="python", dtype=str)
    t = t.dropna(how="all")
    t.columns = [str(c).strip() for c in t.columns]
    frac = {c: t[c].dropna().astype(str).str.strip().str.contains(IMG_RE).mean() if t[c].notna().any() else 0.0
            for c in t.columns}
    img_cols = [c for c in t.columns if frac[c] >= 0.9]
    other = [c for c in t.columns if c not in img_cols]
    if not img_cols:
        raise SystemExit(f"[fatal] {path}: no column of image file names")
    if len(img_cols) == 1:
        if not other:
            raise SystemExit(f"[fatal] {path}: one image column and no exam column")
        rows = pd.DataFrame({"exam": t[other[0]].astype(str).str.strip(), "listed": t[img_cols[0]].astype(str).str.strip()})
    else:
        exam = t[other[0]].astype(str).str.strip() if other else pd.Series([f"exam{i:04d}" for i in range(len(t))])
        rows = pd.concat([pd.DataFrame({"exam": exam.to_numpy(), "listed": t[c].astype(str).str.strip().to_numpy()})
                          for c in img_cols], ignore_index=True)
    rows = rows[rows["listed"].str.contains(IMG_RE) & ~rows["exam"].isin(["", "nan", "None"])].reset_index(drop=True)
    dup = rows["listed"].map(stem).duplicated(keep=False)
    if dup.any():
        raise SystemExit(f"[fatal] {path}: photo(s) listed twice: {sorted(rows.loc[dup, 'listed'])[:6]}")
    sizes = rows.groupby("exam").size()
    if (sizes > 2).any():
        raise SystemExit(f"[fatal] {path}: exam(s) with more than two photos: {list(sizes[sizes > 2].index[:5])}")
    return rows.sort_values(["exam", "listed"]).reset_index(drop=True)


def subset_of(name: str) -> str:
    """Messidor-Original names are ``YYYYMMDD_nnnnn_0100_PP``; Messidor-Extension ``IMnnnnnn``."""
    s = stem(name)
    return "original" if re.match(r"^\d{8}_", s) else ("extension" if s.startswith("im") else "unknown")


def scoring_table(pairing: pd.DataFrame, images_dir: str) -> Tuple[pd.DataFrame, List[str]]:
    """The label-free table the models score: one row per listed photo found on disk, in the
    project's schema with every label column empty. Photos are matched by name without
    extension, ignoring case. Returns (table, listed photos not on disk)."""
    from camera_atlas import _schema
    disk = {}
    for f in sorted(os.listdir(images_dir)):
        if IMG_RE.search(f):
            k = stem(f)
            if k in disk:
                raise SystemExit(f"[fatal] two images share the name {k!r} in {images_dir}")
            disk[k] = f
    found = pairing["listed"].map(lambda x: disk.get(stem(x)))
    missing = sorted(pairing.loc[found.isna(), "listed"])
    p = pairing[found.notna()].assign(file=found[found.notna()].to_numpy())
    n = len(p)
    df = _schema(p["file"], np.full(n, np.nan), edema=np.full(n, np.nan), quality=np.full(n, np.nan),
                 patient=p["exam"].astype(str).to_numpy())
    df["subset"] = p["file"].map(subset_of).to_numpy()
    return df.reset_index(drop=True), missing


def image_list_hash(df: pd.DataFrame, images_dir: str) -> str:
    h = hashlib.sha256()
    for f in sorted(df["file"]):
        h.update(f"{f}\t{sha256(os.path.join(images_dir, f))}\n".encode())
    return h.hexdigest()


def read_labels(path: str, files: Sequence[str]) -> pd.DataFrame:
    """Krause et al.'s adjudicated labels per scored photo (index = file): icdr (0-4), dme
    (0/1), gradable (bool). A photo without a label row is not gradable."""
    t = pd.read_csv(path, dtype={"id_code": str})
    need = {"id_code", "diagnosis", "adjudicated_dme", "adjudicated_gradable"}
    if not need <= set(t.columns):
        raise SystemExit(f"[fatal] {path}: expected columns {sorted(need)}, found {list(t.columns)}")
    t["k"] = t["id_code"].map(stem)
    if t["k"].duplicated().any():
        raise SystemExit(f"[fatal] {path}: a photo has two label rows")
    t = t.set_index("k")
    out = pd.DataFrame(index=pd.Index(list(files), name="file"))
    keys = [stem(f) for f in files]
    out["icdr"] = pd.to_numeric(t["diagnosis"].reindex(keys), errors="coerce").to_numpy()
    out["dme"] = pd.to_numeric(t["adjudicated_dme"].reindex(keys), errors="coerce").to_numpy()
    g = pd.to_numeric(t["adjudicated_gradable"].reindex(keys), errors="coerce").to_numpy()
    out["gradable"] = g == 1
    return out


def patient_truths(photos: pd.DataFrame) -> pd.DataFrame:
    """Per patient from its gradable photos: dr (ICDR >= 2 in any; NaN if none graded), dme,
    idx (1 if dr or dme; 0 if dr is graded 0 and no DME; NaN otherwise, as
    ``cv_verdict.add_idx_truth``), gradable (any gradable photo)."""
    g = photos[photos["gradable"]]
    dr = g.dropna(subset=["icdr"]).groupby("patient")["icdr"].max().ge(2).astype(float)
    dme = g.dropna(subset=["dme"]).groupby("patient")["dme"].max().eq(1).astype(float)
    per = photos.groupby("patient").agg(gradable=("gradable", "any"))
    per["dr"], per["dme"] = dr.reindex(per.index), dme.reindex(per.index)
    per["idx"] = np.where((per["dr"] == 1) | (per["dme"] == 1), 1.0, np.where(per["dr"] == 0, 0.0, np.nan))
    return per


# --------------------------------------------------------------------------- #
# Validation scores and the frozen cutoffs
# --------------------------------------------------------------------------- #
def load_validation(a) -> Tuple[Dict[Tuple[int, int], dict], List[str]]:
    """Each run's validation patients for rules A (truth = referable DR) and B (truth = DR or
    edema), sorted by patient so one resample index serves a fold's five seeds; and the files
    read. Keys (fold, seed)."""
    from external_cutoffs import patient_rule_scores, run_fold_seed, truths, with_edema
    if a.mbrset_labels:
        labels, label_csv = pd.read_csv(a.mbrset_labels), a.mbrset_labels
    else:
        from metadata_model import load_table
        labels, label_csv = load_table(a.mbrset_root, "mbrset")
    pred = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    pred = with_edema(pred[pred["part"] == "val"], a.runs)
    tr = truths(labels)
    out, files = {}, [a.cv_predictions, label_csv]
    for run, g in pred.groupby("run"):
        k, s = run_fold_seed(run)
        per = patient_rule_scores(g.rename(columns={"p": "p_dr", "p_edema": "p_ed"})).join(tr, how="left").sort_index()
        entry = {"run": run}
        for rule, col in (("A", "dr"), ("B", "idx")):
            v = per[per["gradable"].astype(bool) & per[col].notna() & per[rule].notna()]
            entry[rule] = (v[col].to_numpy(dtype=int), v[rule].to_numpy(dtype=float), v.index.to_numpy())
        out[(k, s)] = entry
        f = os.path.join(a.runs, run, "predictions_val_mixed.csv")
        files.append(f if os.path.isfile(f) else os.path.join(run, "predictions_val_mixed.csv"))
    return out, files


def cutoff_from(y: np.ndarray, s: np.ndarray, target: float) -> float:
    from cv_verdict import weibull_cutoff
    return weibull_cutoff(s[y == 1], target)


def frozen_cutoffs(path: str, rule: str, target: float) -> Dict[Tuple[int, int], float]:
    c = pd.read_csv(path)
    c = c[(c["rule"] == rule) & np.isclose(c["target"], target)]
    return {(int(r.fold), int(r.seed)): float(r.cutoff) for r in c.itertuples()}


def check_cutoffs(val: Dict, frozen_path: str, all_path: str) -> float:
    """The frozen file is rule A at 0.85 for the 25 runs, and every cutoff in it and in the
    all-rules file is reproduced from the validation scores. Returns the largest difference."""
    fz = pd.read_csv(frozen_path)
    if set(fz["rule"]) != {PRIMARY[0]} or not np.allclose(fz["target"], PRIMARY[1]) or len(fz) != len(val):
        raise SystemExit(f"[fatal] {frozen_path} is not rule {PRIMARY[0]} at {PRIMARY[1]} for the {len(val)} runs")
    worst = 0.0
    for path, specs in ((frozen_path, [PRIMARY]), (all_path, [PRIMARY, *REPORTED])):
        for rule, t in specs:
            got = frozen_cutoffs(path, rule, t)
            if set(got) != set(val):
                raise SystemExit(f"[fatal] {path}: rule {rule} at {t} does not cover the {len(val)} runs")
            for key, c in got.items():
                y, s, _ = val[key][rule]
                worst = max(worst, abs(cutoff_from(y, s, t) - c))
    if worst > CHECK_TOL:
        raise SystemExit(f"[fatal] the frozen cutoffs are not reproduced from the validation scores "
                         f"(largest difference {worst:.3g})")
    return worst


# --------------------------------------------------------------------------- #
# The manifest
# --------------------------------------------------------------------------- #
def build_manifest(a, val_loader: Callable = load_validation) -> dict:
    """Everything the look uses, hashed. Reads no label value (the label file is hashed only)."""
    from score_once import code_revision
    ckpts = sorted(glob.glob(a.checkpoints)) if isinstance(a.checkpoints, str) else sorted(a.checkpoints)
    if not ckpts:
        raise SystemExit(f"[fatal] no checkpoints match {a.checkpoints!r}")
    pairing = read_pairing(a.pairing)
    df, missing = scoring_table(pairing, a.images)
    val, val_files = val_loader(a)
    if len(ckpts) != len(val):
        raise SystemExit(f"[fatal] {len(ckpts)} checkpoints but {len(val)} runs with validation scores")
    worst = check_cutoffs(val, a.cutoffs, a.cutoffs_all)
    parents = {os.path.dirname(os.path.dirname(e["run"])) for e in val.values()}
    if len(parents) != 1:
        raise SystemExit(f"[fatal] the validation runs are not one sweep folder: {sorted(parents)}")
    return {
        "about": "REPORT 10.20: the once-only Messidor-2 test. Hashes of everything the look uses; "
                 "external_once.py look refuses on any difference.",
        "dataset": DATASET,
        "rule": {"primary": list(PRIMARY), "reported": [list(r) for r in REPORTED],
                 "bar": [TARGET_SENS, TARGET_SPEC], "endpoints": [e for e, _ in ENDPOINTS]},
        "checkpoints": {os.path.abspath(p): sha256(p) for p in ckpts},
        "cutoffs": {"frozen": {"path": os.path.abspath(a.cutoffs), "sha256": sha256(a.cutoffs)},
                    "all": {"path": os.path.abspath(a.cutoffs_all), "sha256": sha256(a.cutoffs_all)},
                    "reproduced_max_abs_diff": worst},
        "code": {"files": code_files(), **code_revision()},
        "images": {"dir": os.path.abspath(a.images), "listed": int(len(pairing)), "on_disk": int(len(df)),
                   "missing": missing, "list_sha256": image_list_hash(df, a.images),
                   "subsets": {k: int(v) for k, v in df["subset"].value_counts().items()}},
        "pairing": {"path": os.path.abspath(a.pairing), "sha256": sha256(a.pairing),
                    "exams": int(pairing["exam"].nunique())},
        "labels": {"path": os.path.abspath(a.labels), "sha256": sha256(a.labels)},
        "validation": {"cv_predictions": os.path.abspath(a.cv_predictions), "runs": os.path.abspath(a.runs),
                       "check_runs_dir": os.path.abspath(os.path.join(a.runs, parents.pop())),
                       "mbrset_root": a.mbrset_root, "mbrset_labels": a.mbrset_labels,
                       "files": {os.path.abspath(f): sha256(f) for f in val_files}},
    }


BOUND = (("checkpoints",), ("cutoffs", "frozen"), ("cutoffs", "all"), ("code", "files"), ("images", "list_sha256"),
         ("images", "missing"), ("pairing", "sha256"), ("labels", "sha256"), ("validation", "files"))


def verify_manifest(path: str, expected_sha: str, val_loader: Callable = load_validation) -> Tuple[dict, argparse.Namespace]:
    """The registered manifest, re-derived from disk now; any difference in a bound field refuses."""
    got_sha = sha256(path)
    if got_sha != expected_sha:
        raise SystemExit(f"[refused] {path} has SHA-256 {got_sha}, not the {expected_sha} the addendum names")
    with open(path) as f:
        reg = json.load(f)
    a = argparse.Namespace(
        checkpoints=sorted(reg["checkpoints"]), images=reg["images"]["dir"], pairing=reg["pairing"]["path"],
        labels=reg["labels"]["path"], cutoffs=reg["cutoffs"]["frozen"]["path"], cutoffs_all=reg["cutoffs"]["all"]["path"],
        cv_predictions=reg["validation"]["cv_predictions"], runs=reg["validation"]["runs"],
        mbrset_root=reg["validation"]["mbrset_root"], mbrset_labels=reg["validation"]["mbrset_labels"],
        check_runs=reg["validation"]["check_runs_dir"])
    now = build_manifest(a, val_loader)
    bad = []
    for keys in BOUND:
        x, y = reg, now
        for k in keys:
            x, y = x[k], y[k]
        if x != y:
            bad.append(".".join(keys))
    if bad:
        raise SystemExit(f"[refused] differs from the registered manifest: {bad}")
    return reg, a


# --------------------------------------------------------------------------- #
# Scoring (GPU); tests pass a scorer of their own
# --------------------------------------------------------------------------- #
class NetScorer:
    """The 25 checkpoints through the trainers' evaluation path (``camera_atlas``)."""

    def __init__(self, checkpoints: Sequence[str], runs: str, mbrset_root: str, device: str = "auto",  # runs: the sweep folder
                 batch_size: int = 64, num_workers: int = 8, check_photos: int = 64):
        self.paths, self.runs, self.mbrset_root = list(checkpoints), runs, mbrset_root
        self.device, self.batch_size, self.num_workers, self.check_photos = device, batch_size, num_workers, check_photos
        self.nets = None

    def _load(self):
        if self.nets is None:
            import torch
            from camera_atlas import load_nets
            from fundus_utils import seed_everything
            from train_mbrset import pick_device
            seed_everything(0, deterministic=True)          # TF32 off, as every trainer scores
            self.dev = pick_device() if self.device == "auto" else torch.device(self.device)
            self.nets, self.size, self.targets = load_nets(self.paths, self.dev)
            if not set(TARGETS) <= set(self.targets):
                raise SystemExit(f"[fatal] the checkpoints predict {self.targets}, not {TARGETS}")

    def check(self) -> float:
        from camera_atlas import check_against_saved
        self._load()
        return check_against_saved(self.nets, self.runs, self.mbrset_root, self.size, self.targets, self.dev,
                                   self.check_photos)

    def decode(self, df: pd.DataFrame, images_dir: str, n: int = 8) -> bool:
        """Decode a few photos through the dataset; no model runs on them."""
        import torch
        from train_retinareach import MultiTargetDataset
        self._load()
        ds = MultiTargetDataset(df.head(n), images_dir, self.targets, "val", self.size)
        return len(ds) == min(n, len(df)) and all(bool(torch.isfinite(ds[i]["image"]).all()) for i in range(len(ds)))

    def score(self, df: pd.DataFrame, images_dir: str) -> pd.DataFrame:
        from camera_atlas import score_frame
        self._load()
        sc = score_frame(self.nets, df, images_dir, self.size, self.targets, self.dev, self.batch_size, self.num_workers)
        rows = []
        for name, _ in self.nets:
            k, s = map(int, re.match(r"fold(\d+)_seed(\d+)", name).groups())
            rows.append(pd.DataFrame({"file": sc["file"], "patient": sc["patient"].astype(str), "fold": k, "seed": s,
                                      "p_dr_referable": sc[f"p_dr_referable__{name}"],
                                      "p_edema": sc[f"p_edema__{name}"]}))
        return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- #
# The verdict (labels read only after the predictions are hashed)
# --------------------------------------------------------------------------- #
def patient_score_matrix(pred: pd.DataFrame, lab: pd.DataFrame, rule: str, runs: List[Tuple[int, int]],
                         patients: pd.Index) -> np.ndarray:
    """runs x patients: the rule's patient score from each run's photos (NaN = no gradable photo)."""
    from external_cutoffs import patient_rule_scores
    M = np.full((len(runs), len(patients)), np.nan)
    for i, (k, s) in enumerate(runs):
        g = pred[(pred["fold"] == k) & (pred["seed"] == s)]
        ph = pd.DataFrame({"patient": g["patient"].astype(str).to_numpy(),
                           "eye": ("file:" + g["file"].astype(str)).to_numpy(),
                           "gradable": lab["gradable"].reindex(g["file"]).fillna(False).to_numpy(dtype=bool),
                           "p_dr": g["p_dr_referable"].to_numpy(dtype=float), "p_ed": g["p_edema"].to_numpy(dtype=float)})
        per = patient_rule_scores(ph)
        M[i] = per[rule].reindex(patients).to_numpy(dtype=float)
    return M


def rates(F: np.ndarray, y: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per run (rows of F) sensitivity and specificity, patients weighted by w."""
    pos, neg = w * (y == 1), w * (y == 0)
    return (F * pos).sum(1) / pos.sum(), ((1 - F) * neg).sum(1) / neg.sum()


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(set(y[ok])) == 2 else float("nan")


def compute_verdict(pred: pd.DataFrame, lab: pd.DataFrame, table: pd.DataFrame, val: Dict, cutoffs_all: str,
                    n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Tuple[dict, pd.DataFrame]:
    runs = sorted(val)
    photos = pd.DataFrame({"patient": table["patient"].astype(str).to_numpy(), "file": table["file"].to_numpy()})
    photos = photos.join(lab, on="file")
    photos["gradable"] = photos["gradable"].fillna(False).astype(bool)
    per = patient_truths(photos)
    subset = table.assign(patient=table["patient"].astype(str)).groupby("patient")["subset"].first().reindex(per.index)
    specs = [PRIMARY, *REPORTED]
    S = {rule: patient_score_matrix(pred, lab, rule, runs, per.index) for rule in {r for r, _ in specs}}
    cuts = {spec: np.array([frozen_cutoffs(cutoffs_all, *spec)[r] for r in runs]) for spec in specs}
    scored = per["gradable"].to_numpy() & np.isfinite(S["A"]).all(0)

    def flags(spec, cut=None):
        c = cuts[spec] if cut is None else cut
        return np.nan_to_num(S[spec[0]] >= c[:, None], nan=0.0)

    rows, out = [], {"rows": []}
    for spec in specs:
        F = flags(spec)
        for ep, col in ENDPOINTS:
            y = per[col].to_numpy(dtype=float)
            for sub in ("all", "original", "extension"):
                m = scored & np.isfinite(y) & ((subset == sub).to_numpy() if sub != "all" else True)
                if not m.any() or not (y[m] == 1).any() or not (y[m] == 0).any():
                    continue
                se, sp = rates(F[:, m], y[m], np.ones(int(m.sum())))
                au = np.array([auroc(y[m].astype(int), S[spec[0]][i, m]) for i in range(len(runs))])
                r = {"rule": spec[0], "target": spec[1], "endpoint": ep, "patients_set": sub,
                     "patients": int(m.sum()), "positives": int(y[m].sum()),
                     "sensitivity": float(se.mean()), "specificity": float(sp.mean()),
                     "runs_meeting_both": int(((se >= TARGET_SENS) & (sp >= TARGET_SPEC)).sum()),
                     "auroc": float(np.nanmean(au)),
                     "judged": spec == PRIMARY and sub == "all"}
                out["rows"].append(r)
                if sub == "all":
                    for i, (k, s) in enumerate(runs):
                        rows.append({"fold": k, "seed": s, "rule": spec[0], "target": spec[1], "endpoint": ep,
                                     "cutoff": float(cuts[spec][i]), "sensitivity": float(se[i]),
                                     "specificity": float(sp[i]), "auroc": float(au[i]),
                                     "meets_both": bool(se[i] >= TARGET_SENS and sp[i] >= TARGET_SPEC)})

    # bootstrap: Messidor-2 patients, and each fold's validation patients with every cutoff re-placed
    if n_boot:
        rng = np.random.default_rng(seed)
        folds = sorted({k for k, _ in runs})
        nval = {(k, rule): len(val[(k, min(s for kk, s in runs if kk == k))][rule][0]) for k in folds for rule in S}
        boots: Dict[Tuple, list] = {}
        n = len(per)
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            vidx = {key: rng.integers(0, m, m) for key, m in nval.items()}
            for spec in specs:
                cut = np.array([cutoff_from(val[r][spec[0]][0][vidx[(r[0], spec[0])] % len(val[r][spec[0]][0])],
                                            val[r][spec[0]][1][vidx[(r[0], spec[0])] % len(val[r][spec[0]][1])], spec[1])
                                for r in runs])
                F = flags(spec, cut)
                for ep, col in ENDPOINTS:
                    y = per[col].to_numpy(dtype=float)
                    m = scored & np.isfinite(y)
                    if (w[m] * (y[m] == 1)).sum() == 0 or (w[m] * (y[m] == 0)).sum() == 0:
                        continue
                    se, sp = rates(F[:, m], y[m], w[m])
                    boots.setdefault((spec, ep), []).append((se.mean(), sp.mean()))
        for r in out["rows"]:
            b = boots.get(((r["rule"], r["target"]), r["endpoint"]))
            if r["patients_set"] == "all" and b:
                b = np.array(b)
                (r["sens_lo"], r["spec_lo"]), (r["sens_hi"], r["spec_hi"]) = (np.percentile(b, 2.5, axis=0).tolist(),
                                                                              np.percentile(b, 97.5, axis=0).tolist())

    verdict = {}
    for ep, _ in ENDPOINTS:
        r = next(x for x in out["rows"] if x["judged"] and x["endpoint"] == ep)
        verdict[ep] = {"sensitivity": r["sensitivity"], "specificity": r["specificity"],
                       "pass": bool(r["sensitivity"] >= TARGET_SENS and r["specificity"] >= TARGET_SPEC),
                       "runs_meeting_both": r["runs_meeting_both"], "patients": r["patients"],
                       "positives": r["positives"]}
    out.update(verdict=verdict, patients=int(len(per)), scored=int(scored.sum()),
               retakes=int((~per["gradable"].to_numpy()).sum()), runs=len(runs))
    return out, pd.DataFrame(rows)


def verdict_text(out: dict) -> str:
    lines = [f"MESSIDOR-2, THE ONCE-ONLY EXTERNAL TEST (REPORT 10.20): rule {PRIMARY[0]} at validation target "
             f"{PRIMARY[1]}, mean over {out['runs']} runs; {out['patients']} patients, {out['scored']} scored, "
             f"{out['retakes']} retakes", ""]
    for ep, v in out["verdict"].items():
        lines.append(f"{ep}: sensitivity {v['sensitivity']:.3f}, specificity {v['specificity']:.3f} "
                     f"({v['positives']} of {v['patients']} patients positive; {v['runs_meeting_both']}/{out['runs']} "
                     f"runs meet both) -> {'PASS' if v['pass'] else 'FAIL'}")
    lines += ["", "Reported, not judged (95 % bootstrap intervals for all patients):"]
    for r in out["rows"]:
        ci = (f" [{r['sens_lo']:.3f}-{r['sens_hi']:.3f} / {r['spec_lo']:.3f}-{r['spec_hi']:.3f}]"
              if "sens_lo" in r else "")
        lines.append(f"  rule {r['rule']} @ {r['target']}, {r['endpoint']}, {r['patients_set']}: "
                     f"{r['sensitivity']:.3f} / {r['specificity']:.3f}{ci}, AUROC {r['auroc']:.3f}, "
                     f"runs meeting both {r['runs_meeting_both']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_counts(a) -> int:
    """Patient counts from the labels and the pairing (no model output), and the sampling
    width of sensitivity at that count, for the addendum."""
    pairing = read_pairing(a.pairing)
    df, missing = scoring_table(pairing, a.images)
    lab = read_labels(a.labels, df["file"])
    photos = df[["patient", "file", "subset"]].join(lab, on="file")
    per = patient_truths(photos.assign(gradable=photos["gradable"].fillna(False).astype(bool)))
    lines = [f"exams {pairing['exam'].nunique()}, photos listed {len(pairing)}, on disk {len(df)}"
             f"{f' (missing: {missing})' if missing else ''}; gradable photos {int(lab['gradable'].sum())}",
             f"patients with a gradable photo {int(per['gradable'].sum())}; retakes {int((~per['gradable']).sum())}"]
    for ep, col in ENDPOINTS:
        y = per.loc[per["gradable"], col]
        n_pos = int((y == 1).sum())
        half = 1.96 * np.sqrt(TARGET_SENS * (1 - TARGET_SENS) / n_pos) if n_pos else float("nan")
        lines.append(f"{ep}: {n_pos} positive, {int((y == 0).sum())} negative, {int(y.isna().sum())} ungraded; "
                     f"sensitivity near 0.85 is measured to about +/-{half:.3f} (95 %, binomial)")
    sub = photos.groupby("subset")["patient"].nunique().to_dict()
    lines.append(f"patients by subset: {sub}")
    print("\n".join(lines))
    return 0


def cmd_manifest(a) -> int:
    m = build_manifest(a)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(m, f, indent=2, sort_keys=True)
    print(f"[manifest] {len(m['checkpoints'])} checkpoints, {m['images']['on_disk']} photos of "
          f"{m['pairing']['exams']} exams ({len(m['images']['missing'])} listed photos not on disk), "
          f"cutoffs reproduced to {m['cutoffs']['reproduced_max_abs_diff']:.1e}, {len(m['code']['files'])} code files")
    print(f"[manifest] {a.out}\n[manifest] SHA-256 {sha256(a.out)}  <- name this in the dated addendum")
    return 0


def update_look(path: str, opened: str, attempt: int, update: dict) -> None:
    """Update this look's ledger entry, found by open time AND attempt (a retry can open within
    the same second as the crash it follows)."""
    from score_once import read_ledger, write_ledger
    ledger = read_ledger(path)
    for l in ledger["looks"]:
        if l.get("dataset") == DATASET and l.get("opened_utc") == opened and l.get("attempt") == attempt:
            l.update(update)
            break
    else:
        raise RuntimeError(f"open look {opened} (attempt {attempt}) vanished from {path}")
    write_ledger(path, ledger)


def cmd_look(a, scorer_factory: Optional[Callable] = None, val_loader: Callable = load_validation) -> int:
    from score_once import DEFAULT_LEDGER, _now, check_ledger, code_revision, open_look, read_ledger
    ledger_path = a.ledger or DEFAULT_LEDGER
    reg, m = verify_manifest(a.manifest, a.manifest_sha256, val_loader)
    print(f"[manifest] every bound hash matches the registered manifest ({a.manifest})")
    hashes = reg["checkpoints"]
    allowed, why, attempt = check_ledger(read_ledger(ledger_path), DATASET, list(hashes.values()))
    print(f"[ledger] {ledger_path}: {why}")
    if not allowed:
        raise SystemExit(f"[refused] {why}")
    pairing = read_pairing(m.pairing)
    table, _ = scoring_table(pairing, m.images)
    make = scorer_factory or (lambda: NetScorer(m.checkpoints, m.check_runs, m.mbrset_root, a.device, a.batch_size,
                                                a.num_workers))
    scorer = make()
    worst = scorer.check()            # mBRSET photos only: the models read as the cross-validation read them
    if a.preflight:
        ok = scorer.decode(table, m.images)
        print(f"[preflight] rescoring check {worst:.1e}; Messidor-2 photos decode: {ok} (no model ran on them)")
        print("PREFLIGHT OK -- nothing was scored; the look is unspent" if ok else "PREFLIGHT FAILED")
        return 0 if ok else 1

    os.makedirs(a.out, exist_ok=True)
    opened = _now()
    open_look(ledger_path, {"dataset": DATASET, "opened_utc": opened, "attempt": attempt, "checkpoints": hashes,
                            "manifest": {"path": os.path.abspath(a.manifest), "sha256": a.manifest_sha256},
                            "rule": list(PRIMARY), "code": code_revision(), "host": socket.gethostname(),
                            "out": os.path.abspath(a.out)})
    print(f"[ledger] look OPENED {opened} (attempt {attempt}); nothing is shown until the verdict")
    pred = scorer.score(table, m.images)
    want = {(k, s) for k, s in (map(int, re.search(r"fold(\d+)[/\\]seed(\d+)", p).groups()) for p in m.checkpoints)}
    have = set(map(tuple, pred[["fold", "seed"]].drop_duplicates().to_numpy()))
    if have != want or len(pred) != len(table) * len(want) or not np.isfinite(pred[["p_dr_referable", "p_edema"]]).all().all():
        raise SystemExit("[fatal] not every photo was scored by every checkpoint with a finite score")
    pred_path = os.path.join(a.out, "predictions.csv")
    pred.to_csv(pred_path, index=False)
    psha = sha256(pred_path)
    update_look(ledger_path, opened, attempt, {"predictions_sha256": psha, "predictions_rows": int(len(pred)),
                                      "rescoring_check": worst, "predictions_hashed_utc": _now()})
    print(f"[ledger] predictions hashed ({psha[:16]}...) before the label file is read")

    lab = read_labels(m.labels, table["file"])
    val, _ = val_loader(m)
    out, per_run = compute_verdict(pred, lab, table, val, m.cutoffs_all, a.n_boot)
    per_run.to_csv(os.path.join(a.out, "per_run.csv"), index=False)
    txt = verdict_text(out)
    with open(os.path.join(a.out, "verdict.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(a.out, "verdict.json"), "w") as f:
        json.dump({**out, "manifest_sha256": a.manifest_sha256, "predictions_sha256": psha}, f, indent=2, default=float)
    update_look(ledger_path, opened, attempt, {"primary_result": out["verdict"], "outputs": sorted(os.listdir(a.out)),
                                               "completed_utc": _now()})
    print("\n" + txt)
    print(f"\n[ledger] look COMPLETED; {DATASET} will not be scored again. Commit {ledger_path} and {a.out}/ now.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="REPORT 10.20: the once-only Messidor-2 test.")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("counts", "manifest"):
        p = sp.add_parser(name)
        p.add_argument("--images", required=True, help="the Messidor-2 image folder")
        p.add_argument("--pairing", required=True, help="the ADCIS sheet pairing each exam's photos")
        p.add_argument("--labels", required=True, help="Krause et al.'s messidor_data.csv")
        if name == "manifest":
            p.add_argument("--checkpoints", required=True, help="glob of the 25 frozen checkpoints")
            p.add_argument("--cutoffs", required=True, help="external_cutoffs.csv (rule A at 0.85)")
            p.add_argument("--cutoffs-all", required=True, help="cutoffs_all.csv (every rule and target)")
            p.add_argument("--cv-predictions", required=True, help="exp_cv/predictions.csv")
            p.add_argument("--runs", default=".", help="folder the run paths in --cv-predictions are relative to")
            src = p.add_mutually_exclusive_group(required=True)
            src.add_argument("--mbrset-root")
            src.add_argument("--mbrset-labels", help="a label CSV in the mBRSET schema")
            p.add_argument("--out", required=True, help="manifest.json")
    p = sp.add_parser("look")
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-sha256", required=True, help="the SHA-256 the dated addendum names")
    p.add_argument("--out", default="exp_external/messidor2_once")
    p.add_argument("--ledger", default=None, help="default: score_once.py's external_test_ledger.json")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--preflight", action="store_true", help="check everything, score nothing")
    a = ap.parse_args(argv)
    return {"counts": cmd_counts, "manifest": cmd_manifest, "look": cmd_look}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
