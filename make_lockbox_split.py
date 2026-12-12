"""The pre-registered phone test (REPORT §10.16): patients no rule has been judged on.

Every labelled mBRSET patient sits in one split of ``split_handheld.csv`` (train 903,
val 130, test 258 patients). The test split has been read (§10.14-§10.15), so the
next test of a rule chosen on it has to come from somewhere else. This script swaps:

- a new test split, the same number of patients as the old one, drawn from the OLD
  TRAINING patients, stratified to the old test's counts of referable / not
  referable / ungraded patients (``--seed``, fixed in the pre-registration);
- the old test patients move into training, so the training split keeps its size;
- the validation split is unchanged (it places the cutoff, as before).

No photo or patient is dropped: the output lists every file of the input. The new
test patients' scores have never been seen: they were training patients of every
model so far, and no model trained on this split exists yet.

    python make_lockbox_split.py --split-file exp_rr_canon/seed0/split_handheld.csv \\
        --root /data/users4/nshaik3/Datasets/mBRSET --out lockbox/split_handheld_lockbox.csv

``--labels`` reads a label CSV in the mBRSET schema directly instead of ``--root``.
The output CSV (file, patient, split) lists patient ids, so it stays out of git
(``lockbox/`` is ignored); the pre-registration records its SHA-256 and the SHA-256
of the sorted new test patient ids, so the file can be rebuilt and checked.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metadata_model import target_vector  # noqa: E402

PREREG_SEED = 20261129


def patient_truth(labels: pd.DataFrame, target: str = "dr_referable") -> pd.Series:
    """Per patient: 1 if any photo is referable, 0 if graded and none is, NaN if no
    photo is graded (the patient-level truth ``patient_rule.patient_scores`` uses)."""
    y = target_vector(labels, target)
    return pd.Series(y, index=labels["patient"].astype(str).to_numpy()).groupby(level=0).max()


def strata(truth: pd.Series) -> pd.Series:
    return truth.map(lambda v: "unknown" if v != v else ("referable" if v == 1 else "not_referable"))


def lockbox_split(split: pd.DataFrame, truth: pd.Series, seed: int = PREREG_SEED) -> pd.DataFrame:
    """``split`` (file, patient, split) -> the same rows with a new test split drawn
    from the old training patients and the old test patients moved into training."""
    s = split.copy()
    s["patient"] = s["patient"].astype(str)
    pats = s.drop_duplicates("patient").set_index("patient")["split"]
    if pats.groupby(level=0).size().max() > 1 or s.groupby("patient")["split"].nunique().max() > 1:
        raise ValueError("a patient appears in two splits of the input")
    missing = set(pats.index) - set(truth.index)
    if missing:
        raise ValueError(f"{len(missing)} patients of the split have no label rows")
    st = strata(truth.reindex(pats.index))
    old_test, old_train = pats.index[pats == "test"], pats.index[pats == "train"]
    want = st[old_test].value_counts()
    rng = np.random.default_rng(seed)
    chosen = []
    for k in sorted(want.index):
        pool = np.array(sorted(p for p in old_train if st[p] == k))
        if len(pool) < want[k]:
            raise ValueError(f"stratum {k}: {want[k]} wanted, {len(pool)} old training patients")
        chosen += rng.choice(pool, size=int(want[k]), replace=False).tolist()
    chosen = set(chosen)
    new = pats.copy()
    new[old_test] = "train"
    new[list(chosen)] = "test"
    s["split"] = s["patient"].map(new)
    return s


def fingerprint(out: pd.DataFrame) -> Dict[str, str]:
    """SHA-256 of the sorted new test patient ids (one per line) and of the CSV bytes."""
    test_ids = sorted(out.loc[out["split"] == "test", "patient"].astype(str).unique())
    return {"test_patients_sha256": hashlib.sha256("\n".join(test_ids).encode()).hexdigest(),
            "csv_sha256": hashlib.sha256(out.to_csv(index=False).encode()).hexdigest()}


def describe(split: pd.DataFrame, out: pd.DataFrame, truth: pd.Series) -> pd.DataFrame:
    rows = []
    for name, d in (("input", split), ("lockbox", out)):
        for part in ("train", "val", "test"):
            p = d.loc[d["split"] == part, "patient"].astype(str).unique()
            t = truth.reindex(p)
            rows.append({"split_file": name, "split": part, "photos": int((d["split"] == part).sum()),
                         "patients": len(p), "referable": int((t == 1).sum()), "ungraded": int(t.isna().sum())})
    return pd.DataFrame(rows)


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-file", required=True, help="the split every phone run so far used")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="mBRSET root (the trainer's --root)")
    src.add_argument("--labels", help="a label CSV in the mBRSET schema")
    ap.add_argument("--dataset", default="mbrset")
    ap.add_argument("--seed", type=int, default=PREREG_SEED)
    ap.add_argument("--out", default=os.path.join("lockbox", "split_handheld_lockbox.csv"))
    a = ap.parse_args(argv)
    if a.labels:
        labels = pd.read_csv(a.labels)
    else:
        from metadata_model import load_table
        labels, _ = load_table(a.root, a.dataset)
    split = pd.read_csv(a.split_file)
    truth = patient_truth(labels)
    out = lockbox_split(split, truth, a.seed)
    assert len(out) == len(split) and set(out["file"]) == set(split["file"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    with open(a.split_file, "rb") as f:
        in_sha = hashlib.sha256(f.read()).hexdigest()
    print(describe(split, out, truth).to_string(index=False))
    print(f"input  {a.split_file}  sha256 {in_sha}")
    for k, v in fingerprint(out).items():
        print(f"{k:21s} {v}")
    print(f"seed {a.seed}; wrote {a.out}")


if __name__ == "__main__":
    main()
