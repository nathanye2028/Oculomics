"""make_lockbox_split.py: the pre-registered phone test comes from patients no rule was judged on."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import make_lockbox_split as mk  # noqa: E402


def _tables(rng, n_train=300, n_val=40, n_test=80):
    rows, split = [], []
    for part, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for i in range(n):
            pid = f"{part[:2]}{i}"
            ref = rng.random() < 0.22
            ungraded = rng.random() < 0.02
            for j, eye in enumerate(("right", "right", "left", "left")):
                f = f"{pid}.{j + 1}.jpg"
                icdr = np.nan if ungraded else (2.0 if ref and j == 0 else 0.0)
                rows.append({"patient": pid, "file": f, "laterality": eye, "final_icdr": icdr,
                             "final_edema": np.nan if ungraded else "no", "final_quality": "yes"})
                split.append({"file": f, "patient": pid, "split": part})
    return pd.DataFrame(rows), pd.DataFrame(split)


def test_the_lockbox_is_drawn_from_old_training_patients_and_drops_nothing():
    labels, split = _tables(np.random.default_rng(0))
    truth = mk.patient_truth(labels)
    out = mk.lockbox_split(split, truth)
    assert len(out) == len(split) and set(out.file) == set(split.file)              # every photo kept
    pat = lambda d, k: set(d.loc[d.split == k, "patient"].astype(str))
    assert pat(out, "test") <= pat(split, "train")                                  # never judged before
    assert pat(split, "test") <= pat(out, "train")                                  # old test now trains
    assert pat(out, "val") == pat(split, "val")                                     # cutoff patients unchanged
    assert len(pat(out, "train")) == len(pat(split, "train"))                       # training keeps its size
    assert out.groupby("patient").split.nunique().max() == 1
    d = mk.describe(split, out, truth).set_index(["split_file", "split"])
    for c in ("patients", "referable", "ungraded"):                                 # same strata as the old test
        assert d.loc[("lockbox", "test"), c] == d.loc[("input", "test"), c]


def test_the_lockbox_is_fixed_by_its_seed():
    labels, split = _tables(np.random.default_rng(1))
    truth = mk.patient_truth(labels)
    a, b = mk.lockbox_split(split, truth), mk.lockbox_split(split.sample(frac=1, random_state=3), truth)
    assert mk.fingerprint(a)["test_patients_sha256"] == mk.fingerprint(b)["test_patients_sha256"]  # row order free
    c = mk.lockbox_split(split, truth, seed=mk.PREREG_SEED + 1)
    assert mk.fingerprint(a)["test_patients_sha256"] != mk.fingerprint(c)["test_patients_sha256"]


def test_refuses_a_patient_in_two_splits_or_without_labels():
    labels, split = _tables(np.random.default_rng(2), 50, 10, 10)
    truth = mk.patient_truth(labels)
    bad = split.copy()
    bad.loc[bad.index[1], "split"] = "val"
    with pytest.raises(ValueError, match="two splits"):
        mk.lockbox_split(bad, truth)
    with pytest.raises(ValueError, match="no label rows"):
        mk.lockbox_split(split, truth.drop(truth.index[0]))


def test_cli_writes_the_split_and_prints_its_fingerprint(tmp_path, capsys):
    labels, split = _tables(np.random.default_rng(3))
    labels.to_csv(tmp_path / "labels.csv", index=False)
    split.to_csv(tmp_path / "split.csv", index=False)
    out = tmp_path / "lockbox" / "split.csv"
    mk.main(["--split-file", str(tmp_path / "split.csv"), "--labels", str(tmp_path / "labels.csv"), "--out", str(out)])
    txt = capsys.readouterr().out
    got = pd.read_csv(out)
    assert mk.fingerprint(got)["csv_sha256"] in txt and mk.fingerprint(got)["test_patients_sha256"] in txt
