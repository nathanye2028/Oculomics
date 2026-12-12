"""The pre-registered cross-validation folds (REPORT §10.19): every mBRSET patient tested once.

The patients of the label table are dealt into ``--folds`` (5) test folds, stratified on
the patient's referable-DR status (referable / not referable / ungraded) and macular-edema
status (any photo graded edema, or not), with no patient in two folds. For each fold,
``--val`` (130) validation patients are drawn from the other folds, stratified the same
way (largest-remainder allocation), and every other patient trains. One split file per
fold, in the trainer's ``--split-file`` layout (file, patient, split), lists every photo
of the label table: nothing is dropped.

    python make_cv_splits.py --root /data/users4/nshaik3/Datasets/mBRSET --out-dir cv

``--labels`` reads a label CSV in the mBRSET schema instead of ``--root``. The files list
patient ids, so ``cv/`` stays out of git; the addendum to §10.19 records each file's
SHA-256 and the SHA-256 of its sorted test patient ids, so they can be rebuilt and checked.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lockbox_split import fingerprint, patient_truth  # noqa: E402

PREREG_SEED = 20261204
FOLDS = 5
VAL_PATIENTS = 130


def patient_strata(labels: pd.DataFrame) -> pd.Series:
    """Per patient: '<dr>|<edema>', dr in referable / not_referable / unknown, edema in
    edema / no_edema (no photo graded edema, including ungraded)."""
    dr = patient_truth(labels, "dr_referable")
    ed = patient_truth(labels, "edema")
    dr_s = dr.map(lambda v: "unknown" if v != v else ("referable" if v == 1 else "not_referable"))
    ed_s = ed.reindex(dr.index).map(lambda v: "edema" if v == 1 else "no_edema")
    return (dr_s + "|" + ed_s).sort_index()


def deal_folds(strata: pd.Series, folds: int, rng: np.random.Generator) -> pd.Series:
    """A test fold per patient: each stratum shuffled, then dealt round-robin, the deal
    carrying on across strata so fold sizes differ by at most one."""
    out, k = {}, 0
    for s in sorted(strata.unique()):
        pats = np.array(sorted(strata.index[strata == s]))
        rng.shuffle(pats)
        for p in pats:
            out[p] = k % folds
            k += 1
    return pd.Series(out).reindex(strata.index)


def stratified_draw(pool: pd.Index, strata: pd.Series, n: int, rng: np.random.Generator) -> List[str]:
    """``n`` patients from ``pool``, each stratum's share by largest remainder."""
    st = strata.reindex(pool)
    counts = st.value_counts().sort_index()
    exact = counts / counts.sum() * n
    take = np.floor(exact).astype(int)
    rest = n - int(take.sum())
    order = (exact - take).sort_values(ascending=False, kind="mergesort").index[:rest]
    take[order] += 1
    chosen: List[str] = []
    for s, m in take.items():
        cand = np.array(sorted(st.index[st == s]))
        chosen += rng.choice(cand, size=int(m), replace=False).tolist()
    return chosen


def cv_splits(labels: pd.DataFrame, folds: int = FOLDS, val: int = VAL_PATIENTS,
              seed: int = PREREG_SEED) -> List[pd.DataFrame]:
    """One (file, patient, split) frame per fold, every photo of ``labels`` in each."""
    lab = labels.copy()
    lab["patient"] = lab["patient"].astype(str)
    if lab["file"].duplicated().any():
        raise ValueError("a photo appears twice in the label table")
    strata = patient_strata(lab)
    rng = np.random.default_rng(seed)
    fold = deal_folds(strata, folds, rng)
    out = []
    for k in range(folds):
        test = fold.index[fold == k]
        others = fold.index[fold != k]
        if len(others) <= val:
            raise ValueError(f"fold {k}: {len(others)} patients outside the fold, {val} wanted for validation")
        vpat = set(stratified_draw(others, strata, val, rng))
        part = pd.Series("train", index=fold.index)
        part[test] = "test"
        part[list(vpat)] = "val"
        out.append(pd.DataFrame({"file": lab["file"].astype(str).to_numpy(), "patient": lab["patient"].to_numpy(),
                                 "split": lab["patient"].map(part).to_numpy()}))
    return out


def describe(splits: List[pd.DataFrame], labels: pd.DataFrame) -> pd.DataFrame:
    dr = patient_truth(labels, "dr_referable")
    ed = patient_truth(labels, "edema")
    rows = []
    for k, d in enumerate(splits):
        for part in ("train", "val", "test"):
            p = d.loc[d["split"] == part, "patient"].astype(str).unique()
            rows.append({"fold": k, "split": part, "photos": int((d["split"] == part).sum()), "patients": len(p),
                         "referable": int((dr.reindex(p) == 1).sum()), "ungraded": int(dr.reindex(p).isna().sum()),
                         "edema": int((ed.reindex(p) == 1).sum())})
    return pd.DataFrame(rows)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="mBRSET root (the trainer's --root)")
    src.add_argument("--labels", help="a label CSV in the mBRSET schema")
    ap.add_argument("--dataset", default="mbrset")
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--val", type=int, default=VAL_PATIENTS)
    ap.add_argument("--seed", type=int, default=PREREG_SEED)
    ap.add_argument("--out-dir", default="cv")
    a = ap.parse_args(argv)
    if a.labels:
        labels = pd.read_csv(a.labels)
    else:
        from metadata_model import load_table
        labels, _ = load_table(a.root, a.dataset)
    labels = labels.assign(patient=labels["patient"].astype(str))
    splits = cv_splits(labels, a.folds, a.val, a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    print(describe(splits, labels).to_string(index=False))
    all_fp: Dict[str, str] = {}
    for k, d in enumerate(splits):
        path = os.path.join(a.out_dir, f"split_handheld_fold{k}.csv")
        d.to_csv(path, index=False)
        fp = fingerprint(d)
        all_fp[path] = fp["csv_sha256"]
        print(f"fold {k}: {path}  test_patients_sha256 {fp['test_patients_sha256']}  csv_sha256 {fp['csv_sha256']}")
    combined = hashlib.sha256("\n".join(all_fp[p] for p in sorted(all_fp)).encode()).hexdigest()
    print(f"seed {a.seed}; {a.folds} folds; combined sha256 of the fold CSVs {combined}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
