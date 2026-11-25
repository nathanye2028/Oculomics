"""Cross-fitted retinal age clock: split_by_patient_fold tests every patient once;
--fold runs write fold-tagged predictions; pool_age_folds.py keeps each fold's
test partition so every patient is scored once, by a clock that never saw them,
and refuses an incomplete or overlapping set of folds."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from test_retinal_age import _fake_predict, _make_trees
from train_retinal_age import main, split_by_patient_fold


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"file": [f"{i}.jpg" for i in range(n)], "patient": [f"p{i // 2}" for i in range(n)],
                         "age": np.repeat(rng.integers(20, 90, n // 2), 2).astype(float),
                         "healthy": np.repeat(rng.random(n // 2) < 0.6, 2)})


def test_fold_split_tests_every_patient_once():
    df = _frame()
    tested = []
    for k in range(5):
        sp = split_by_patient_fold(df, k, 5, seed=42)
        ps = {s: set(df.loc[sp == s, "patient"]) for s in ("train", "val", "test")}
        for a, b in itertools.combinations(ps, 2):
            assert not (ps[a] & ps[b])
        assert 0.06 < len(ps["val"]) / df["patient"].nunique() < 0.14
        tested += sorted(ps["test"])
    assert sorted(tested) == sorted(df["patient"].unique())
    assert split_by_patient_fold(df, 2, 5, seed=42).equals(split_by_patient_fold(df, 2, 5, seed=42))
    assert not split_by_patient_fold(df, 2, 5, seed=42).equals(split_by_patient_fold(df, 2, 5, seed=7))
    with pytest.raises(ValueError, match="outside"):
        split_by_patient_fold(df, 5, 5)


def test_fold_runs_pool_out_of_fold(tmp_path, monkeypatch):
    import pool_age_folds
    import train_retinal_age
    monkeypatch.setattr(train_retinal_age, "predict", _fake_predict)
    B, M = _make_trees(tmp_path, n_pat=60)
    out, ck = tmp_path / "exp", tmp_path / "ck"
    common = ["--root", B, "--external-test-root", M, "--extra-train-root", M, "--image-size", "64",
              "--backbone", "mobilenetv3_small", "--no-pretrained", "--num-workers", "0", "--batch-size", "8",
              "--no-amp", "--ckpt-dir", str(ck), "--epochs", "1", "--warmup-epochs", "0", "--n-folds", "3"]
    for k in range(3):
        name = f"medium_mix_fold{k}_seed0"
        assert main(common + ["--fold", str(k), "--seed", "0", "--run-name", name,
                              "--results-json", str(out / f"{name}.json")]) == 0
        r = json.load(open(out / f"{name}.json"))
        assert r["fold"] == k and r["n_folds"] == 3 and r["fold_seed"] == 42
        assert (pd.read_csv(r["predictions_csv"])["fold"] == k).all()
    assert pool_age_folds.main(["--dir", str(out), "--cond", "medium_mix"]) == 0
    oof = pd.read_csv(out / "predictions_oof_medium_mix.csv")
    assert (oof["split"] == "test").all()
    br = oof[oof["dataset"] == "brset"]
    # every BRSET patient with an age is scored exactly once
    assert br.groupby(br["patient"].astype(str))["fold"].nunique().max() == 1
    assert br["patient"].nunique() == pd.read_csv(f"{B}/labels_brset.csv")["patient_id"].nunique()
    assert {"gap_corrected", "pred_age", "age"} <= set(oof.columns)
    # a missing fold: skipped (exit 3) when no seed is named, an error when it is
    (out / "medium_mix_fold1_seed0.json").unlink()
    assert pool_age_folds.main(["--dir", str(out), "--cond", "medium_mix"]) == pool_age_folds.INCOMPLETE
    with pytest.raises(SystemExit, match="folds present"):
        pool_age_folds.main(["--dir", str(out), "--cond", "medium_mix", "--seeds", "0"])
    with pytest.raises(SystemExit, match="outside"):
        main(common + ["--fold", "3"])
