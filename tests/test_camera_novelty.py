"""camera_novelty.py: the distance, the thresholds and the end-to-end analysis on fake embeddings."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import camera_novelty as cn  # noqa: E402


def test_distance_is_the_mahalanobis_distance():
    rng = np.random.default_rng(0)
    x = rng.normal(0, [1.0, 3.0], size=(20000, 2))
    ref = cn.fit_reference(x)
    d = cn.distance(np.array([[0.0, 3.0], [1.0, 0.0], [0.0, 0.0]]), ref)
    assert d == pytest.approx([1.0, 1.0, 0.0], abs=0.03)          # one SD along either axis


def test_familiar_photos_are_flagged_at_the_nominal_rate_and_a_shifted_camera_always():
    rng = np.random.default_rng(1)
    dim = 16
    cam = lambda n, shift=0.0: rng.normal(shift, 1, size=(n, dim))
    val = {"phone": cam(1500), "canon": cam(1500)}
    test = {"phone_test": cam(3000), "canon_test": cam(3000), "ddr": cam(3000, shift=2.0)}
    rows = {r["set"]: r for r in cn.judge_fold(cam(6000), val, test, rng)}
    for k in ("phone_test", "canon_test"):
        assert rows[k]["familiar"] and 0.002 <= rows[k]["photo_flagged"] <= 0.03
        assert rows[k]["site25_flagged"] <= 0.04 and np.isnan(rows[k]["photo_auroc_vs_familiar"])
    assert rows["ddr"]["photo_flagged"] > 0.95 and rows["ddr"]["site10_flagged"] == 1.0
    assert rows["ddr"]["photo_auroc_vs_familiar"] > 0.99


def test_site_medians_and_roles(tmp_path):
    rng = np.random.default_rng(2)
    m = cn.site_medians(np.arange(100.0), 10, 50, rng)
    assert len(m) == 50 and m.min() >= 0 and m.max() <= 99
    assert len(cn.site_medians(np.arange(5.0), 10, 50, rng)) == 0
    p = tmp_path / "s.csv"
    pd.DataFrame({"file": ["a.jpg", "b.jpg"], "patient": [1, 2], "split": ["train", "test"]}).to_csv(p, index=False)
    assert list(cn.roles(["b.jpg", "c.jpg", "a.jpg"], str(p))) == ["test", "", "train"]


def test_analyze_end_to_end(tmp_path):
    rng = np.random.default_rng(3)
    emb, runs = tmp_path / "emb", tmp_path / "runs"
    emb.mkdir()
    dim = 8
    files = {"phone": [f"{i}.1.jpg" for i in range(400)], "canon": [f"img{i:05d}.jpg" for i in range(400)]}
    split = lambda n: np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    for k in (0, 1):
        d = runs / f"fold{k}" / "seed0"
        d.mkdir(parents=True)
        pd.DataFrame({"file": files["phone"], "patient": range(400), "split": split(400)}).to_csv(d / "split_handheld.csv", index=False)
        pd.DataFrame({"file": files["canon"], "patient": range(400), "split": split(400)}).to_csv(d / "split_tabletop.csv", index=False)
    for name in ("phone", "canon", "brset_nikon", "ddr", "aptos"):
        fl = files.get(name, [f"{name}{i}.jpg" for i in range(300)])
        pd.DataFrame({"file": fl}).to_csv(emb / f"{name}.csv", index=False)
        shift = {"brset_nikon": 0.5, "ddr": 3.0, "aptos": 3.0}.get(name, 0.0)
        for k in (0, 1):
            np.save(emb / f"{name}__fold{k}_seed0.npy", rng.normal(shift, 1, size=(len(fl), dim)).astype(np.float16))
    out = tmp_path / "out"
    assert cn.main(["analyze", "--emb", str(emb), "--runs", str(runs), "--out", str(out)]) == 0
    res = pd.read_csv(out / "novelty_runs.csv")
    assert set(res["run"]) == {"fold0_seed0", "fold1_seed0"} and len(res) == 10
    sm = pd.read_csv(out / "novelty.csv").set_index("set")
    assert list(sm.index) == ["phone_test", "canon_test", "brset_nikon", "ddr", "aptos"]
    assert sm.loc["ddr", "site10_flagged"] == 1.0 and sm.loc["phone_test", "photos"] == 100
    np.save(emb / "phone__fold9_seed0.npy", np.zeros((3, dim), dtype=np.float16))
    with pytest.raises(SystemExit):
        cn.load_set(str(emb), "phone", "fold9_seed0")                       # rows and embeddings disagree
