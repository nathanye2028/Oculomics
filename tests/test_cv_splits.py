"""make_cv_splits.py: every patient is tested exactly once, by folds that drop nothing."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import make_cv_splits as cv  # noqa: E402


def _labels(rng, n=400):
    rows = []
    for i in range(n):
        ref, ed, ungraded = rng.random() < 0.23, rng.random() < 0.12, rng.random() < 0.01
        for j, eye in enumerate(("right", "right", "left", "left")):
            rows.append({"patient": f"p{i}", "file": f"p{i}.{j + 1}.jpg", "laterality": eye,
                         "final_icdr": np.nan if ungraded else (2.0 if ref and j == 0 else 0.0),
                         "final_edema": np.nan if ungraded else ("yes" if ed and j == 2 else "no"),
                         "final_quality": "yes"})
    return pd.DataFrame(rows)


def test_each_patient_is_tested_once_and_every_photo_is_kept():
    lab = _labels(np.random.default_rng(0))
    splits = cv.cv_splits(lab, folds=5, val=40, seed=1)
    tested = pd.concat([d.loc[d.split == "test", "patient"].drop_duplicates() for d in splits])
    assert tested.is_unique and set(tested) == set(lab.patient)                 # once, and all of them
    for d in splits:
        assert len(d) == len(lab) and set(d.file) == set(lab.file)              # nothing dropped
        assert d.groupby("patient").split.nunique().max() == 1                  # a patient in one part
        assert d.loc[d.split == "val", "patient"].nunique() == 40
        sizes = [d.loc[d.split == "test", "patient"].nunique() for d in splits]
    assert max(sizes) - min(sizes) <= 1


def test_folds_are_stratified_on_referable_dr_and_edema():
    lab = _labels(np.random.default_rng(2), n=600)
    st = cv.patient_strata(lab)
    splits = cv.cv_splits(lab, folds=5, val=60, seed=3)
    for s in st.unique():
        n = [st.reindex(d.loc[d.split == "test", "patient"].unique()).eq(s).sum() for d in splits]
        assert max(n) - min(n) <= 1, (s, n)                                      # dealt round-robin
        v = [st.reindex(d.loc[d.split == "val", "patient"].unique()).eq(s).sum() for d in splits]
        assert max(v) - min(v) <= 1, (s, v)                                      # largest-remainder shares
    d = cv.describe(splits, lab)
    assert d.loc[d.split == "test", "referable"].sum() == int((cv.patient_truth(lab) == 1).sum())


def test_the_seed_fixes_the_folds_whatever_the_row_order(tmp_path):
    lab = _labels(np.random.default_rng(4))
    a = cv.cv_splits(lab, folds=5, val=40, seed=7)
    b = cv.cv_splits(lab.sample(frac=1, random_state=0), folds=5, val=40, seed=7)
    for x, y in zip(a, b):
        assert x.set_index("file").split.sort_index().equals(y.set_index("file").split.sort_index())
    c = cv.cv_splits(lab, folds=5, val=40, seed=8)
    assert not a[0].set_index("file").split.sort_index().equals(c[0].set_index("file").split.sort_index())
    f = tmp_path / "labels.csv"
    lab.to_csv(f, index=False)
    assert cv.main(["--labels", str(f), "--val", "40", "--out-dir", str(tmp_path / "cv")]) == 0
    assert sorted(os.listdir(tmp_path / "cv")) == [f"split_handheld_fold{k}.csv" for k in range(5)]


def test_a_duplicated_photo_or_too_few_patients_is_refused():
    lab = _labels(np.random.default_rng(5), n=30)
    with pytest.raises(ValueError, match="twice"):
        cv.cv_splits(pd.concat([lab, lab.iloc[:1]]), folds=5, val=5)
    with pytest.raises(ValueError, match="validation"):
        cv.cv_splits(lab, folds=5, val=40)
