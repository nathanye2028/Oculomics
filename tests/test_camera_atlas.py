"""camera_atlas.py: tables, the refusal of Messidor-2, and the per-run metrics."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import camera_atlas as ca  # noqa: E402
from cv_verdict import weibull_cutoff  # noqa: E402


def test_schema_keeps_only_icdr_grades():
    df = ca._schema(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], [0, 4, 5, "x"])
    assert df["final_icdr"].tolist()[:2] == [0.0, 4.0]
    assert np.isnan(df["final_icdr"].iloc[2]) and np.isnan(df["final_icdr"].iloc[3])
    assert (df["patient"] == df["file"]).all()          # one-photo patients by default


@pytest.mark.parametrize("name", ["messidor2", "Messidor2", "messidor"])
def test_messidor_is_refused(name):
    with pytest.raises(SystemExit):
        ca.table_for(name, "/nonexistent")


def test_run_name():
    assert ca.run_name("ck_cv_mixed/fold3/seed4.pt") == "fold3_seed4"
    assert ca.run_key("exp_cv_mixed/fold0/seed2") == "fold0_seed2"
    with pytest.raises(SystemExit):
        ca.run_name("ck/other.pt")


def test_patients_eye_mean_and_worse_eye():
    ph = pd.DataFrame({"patient": ["1", "1", "1", "2"], "eye": ["L", "L", "R", "L"],
                       "gradable": [True, True, True, False], "truth": [0, 1, 0, 1],
                       "p": [0.2, 0.4, 0.1, 0.9]})
    per = ca.patients(ph)
    assert list(per.index) == ["1"]                      # patient 2 has no gradable photo
    assert per.loc["1", "score"] == pytest.approx(0.3)   # left eye mean 0.3 > right 0.1
    assert per.loc["1", "truth"] == 1


def _synthetic(n, prev, shift, rng):
    y = (rng.random(n) < prev).astype(int)
    s = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + shift * y - 1.5)))
    return y, s


def test_run_metrics_cutoffs_are_cv_verdicts():
    rng = np.random.default_rng(0)
    yv, sv = _synthetic(130, 0.23, 3.0, rng)
    y, s = _synthetic(800, 0.3, 3.0, rng)
    r = ca.run_metrics(yv, sv, y, s)
    for t in ca.TARGETS:
        assert r[f"cutoff_{t}"] == pytest.approx(weibull_cutoff(sv[yv == 1], t))
        assert r[f"sens_{t}"] == pytest.approx(((s >= r[f"cutoff_{t}"]) & (y == 1)).sum() / (y == 1).sum())
    assert 0.9 < r["auroc"] <= 1.0
    assert r["oracle_cutoff_0.85"] == r["oracle_cutoff_0.85"]
    assert 0 <= r["est_prev_em"] <= 1 and 0 <= r["spec_rate"] <= 1


def test_run_metrics_perfect_ranking():
    yv = np.array([0] * 100 + [1] * 30)
    sv = np.r_[np.linspace(0.01, 0.4, 100), np.linspace(0.6, 0.99, 30)]
    y = np.array([0] * 50 + [1] * 50)
    s = np.r_[np.linspace(0.01, 0.4, 50), np.linspace(0.6, 0.99, 50)]
    r = ca.run_metrics(yv, sv, y, s)
    assert r["auroc"] == pytest.approx(1.0)
    assert r["oracle_spec_0.85"] == pytest.approx(1.0)
    assert r["spec_0.85"] == pytest.approx(1.0)


def test_shifted_camera_moves_the_frozen_cutoff_but_not_the_oracle():
    """A camera that lowers every score keeps the ranking (oracle) but loses
    sensitivity at the frozen cutoff: the two failure modes the atlas separates."""
    rng = np.random.default_rng(1)
    yv, sv = _synthetic(130, 0.23, 3.0, rng)
    y, s = _synthetic(2000, 0.3, 3.0, rng)
    shifted = 1 / (1 + np.exp(-(np.log(s / (1 - s)) - 2.0)))
    a, b = ca.run_metrics(yv, sv, y, s), ca.run_metrics(yv, sv, y, shifted)
    assert b["auroc"] == pytest.approx(a["auroc"])
    assert b["oracle_spec_0.85"] == pytest.approx(a["oracle_spec_0.85"])
    assert b["sens_0.85"] < a["sens_0.85"] - 0.2


def test_local_recalibration_perfect_ranking_and_too_few_positives():
    rng = np.random.default_rng(0)
    y = np.array([0] * 300 + [1] * 100)
    s = np.r_[np.linspace(0.0, 0.4, 300), np.linspace(0.6, 1.0, 100)]
    r = ca.local_recalibration(y, s, 30, 0.85, 50, rng)
    assert r["draws"] == 50 and r["spec"] == pytest.approx(1.0)
    assert 0.7 < r["sens"] < 1.0 and 0 <= r["p_both"] <= 1
    few = ca.local_recalibration(np.array([0] * 50 + [1] * 12), np.linspace(0, 1, 62), 10, 0.85, 5, rng)
    assert few["draws"] == 0


def test_local_recalibration_sensitivity_aims_at_target():
    """The Weibull cutoff on n referable patients gives about the target sensitivity on new ones."""
    rng = np.random.default_rng(3)
    y = np.array([0] * 2000 + [1] * 2000)
    s = np.r_[rng.normal(0, 1, 2000), rng.normal(2, 1, 2000)]
    r = ca.local_recalibration(y, s, 100, 0.85, 300, rng)
    assert r["sens"] == pytest.approx(0.85, abs=0.02)


def test_rate_cutoff_matches_label_free_rate_at_the_same_prevalence():
    from retinareach import ThresholdReference, label_free_threshold
    rng = np.random.default_rng(5)
    s = rng.random(500)
    ref = ThresholdReference(0.5, 0.85, 0.2, 1.0, 0.0, 0.25, -1.0, 0.9)
    _, info = label_free_threshold(s, ref, "rate")
    c = ca.rate_cutoff(s, info["est_prev"], 0.85, 0.9)
    assert c == pytest.approx(label_free_threshold(s, ref, "rate")[0])
    r = ca.run_metrics(*_synthetic(130, 0.23, 3.0, rng), *_synthetic(800, 0.3, 3.0, rng))
    assert 0 <= r["sens_rate_known_prev"] <= 1


def test_grading_budget_rate_and_weibull_on_a_clean_site():
    rng = np.random.default_rng(7)
    y = np.array([0] * 1800 + [1] * 200)
    s = np.r_[rng.normal(0, 1, 1800), rng.normal(3, 1, 200)]
    rows = {r["method"]: r for r in ca.grading_budget(y, s, 400, shipped=2.5, source_spec=0.95,
                                                      draws=100, rng=rng)}
    assert set(rows) == {"weibull", "rate"}
    assert rows["weibull"]["sens"] == pytest.approx(0.85, abs=0.05)
    assert 0.8 < rows["rate"]["sens"] <= 1.0 and rows["rate"]["spec"] > 0.85
    assert ca.grading_budget(y[:40], s[:40], 50, 0.0, 0.9, 5, rng) == []


def test_grading_budget_falls_back_to_the_shipped_cutoff_without_referable_patients():
    rng = np.random.default_rng(8)
    y = np.array([0] * 990 + [1] * 10)
    s = rng.random(1000)
    w = [r for r in ca.grading_budget(y, s, 50, 0.5, 0.9, 50, rng) if r["method"] == "weibull"][0]
    assert w["fell_back"] > 0.5


def test_tolerance_cutoff_needs_15_referable_patients_at_90_percent():
    assert ca.tolerance_cutoff(np.linspace(0, 1, 14), 0.85, 0.10)[1] is False
    c, ok = ca.tolerance_cutoff(np.linspace(0, 1, 15), 0.85, 0.10)
    assert ok and c == pytest.approx(0.0)                 # only the lowest score qualifies


def test_tolerance_cutoff_keeps_its_promise_in_simulation():
    rng = np.random.default_rng(11)
    hits = []
    for _ in range(400):
        pos = rng.normal(0, 1, 60)
        c, ok = ca.tolerance_cutoff(pos, 0.85, 0.10)
        assert ok
        new = rng.normal(0, 1, 20000)
        hits.append((new >= c).mean() >= 0.85)
    assert np.mean(hits) >= 0.88                          # promised 0.90, Monte Carlo slack


def test_guaranteed_recalibration_trades_specificity_for_sensitivity():
    rng = np.random.default_rng(12)
    y = np.array([0] * 3000 + [1] * 600)
    s = np.r_[rng.normal(0, 1, 3000), rng.normal(2.5, 1, 600)]
    r = {x["method"]: x for x in ca.guaranteed_recalibration(y, s, 50, 100, rng)}
    assert r["tolerance"]["p_sens_ge_target"] > r["weibull"]["p_sens_ge_target"]
    assert r["tolerance"]["spec"] < r["weibull"]["spec"]
    assert r["tolerance"]["guaranteed"] == 1.0


def test_site_protocol_certifies_a_good_camera_and_refuses_a_hopeless_one():
    rng = np.random.default_rng(13)
    y = np.array([0] * 2400 + [1] * 600)
    good = np.r_[rng.normal(0, 1, 2400), rng.normal(4, 1, 600)]
    bad = np.r_[rng.normal(0, 1, 2400), rng.normal(0.3, 1, 600)]
    g = ca.site_protocol(y, good, 400, 0.9, 60, rng)
    b = ca.site_protocol(y, bad, 400, 0.9, 60, rng)
    assert g["certified"] > 0.9 and g["both_if_certified"] > 0.85 and g["used_guarantee"] == 1.0
    assert b["certified"] < 0.1


def test_site_protocol_uses_rate_when_the_sample_has_few_referable_patients():
    rng = np.random.default_rng(14)
    y = np.array([0] * 2950 + [1] * 50)
    s = np.r_[rng.normal(0, 1, 2950), rng.normal(4, 1, 50)]
    r = ca.site_protocol(y, s, 100, 0.95, 40, rng)
    assert r["used_guarantee"] < 0.1


def test_compare_arms_pairs_by_fold_and_seed():
    base = pd.DataFrame({"dataset": ["ddr", "ddr", "ddr"], "fold": [0, 0, 1], "seed": [0, 1, 0],
                         "auroc": [0.90, 0.92, 0.5], "sens_0.85": [0.7, 0.72, 0.1]})
    new = pd.DataFrame({"dataset": ["ddr", "ddr"], "fold": [0, 0], "seed": [0, 1],
                        "auroc": [0.93, 0.91], "sens_0.85": [0.8, 0.78]})
    r = ca.compare_arms(base, new).set_index("metric")
    assert r.loc["auroc", "runs"] == 2 and r.loc["auroc", "new_higher"] == 1
    assert r.loc["sens_0.85", "delta"] == pytest.approx(0.08)


def test_spec_lower_bound_is_below_the_point_estimate_and_tightens_with_n():
    assert ca.spec_lower_bound(0, 10) == 0.0
    lb_small, lb_big = ca.spec_lower_bound(90, 100), ca.spec_lower_bound(900, 1000)
    assert lb_small < 0.9 and lb_big < 0.9 and lb_big > lb_small


def test_protocol_v2_false_certification_is_bounded_on_a_hard_camera():
    """A camera that cannot meet both targets at once: v2 must rarely certify it wrongly."""
    rng = np.random.default_rng(15)
    y = np.array([0] * 3000 + [1] * 1000)
    s = np.r_[rng.normal(0, 1, 3000), rng.normal(1.6, 1, 1000)]      # oracle spec at 0.85 sens ~0.79
    r = ca.site_protocol_v2(y, s, 400, 200, rng)
    assert r["certified_and_failing"] <= 0.20
    good = np.r_[rng.normal(0, 1, 3000), rng.normal(4, 1, 1000)]
    g = ca.site_protocol_v2(y, good, 400, 100, rng)
    assert g["certified"] > 0.9 and g["both_if_certified"] > 0.85


def test_sequential_runs_every_config_that_fits_the_pool(tmp_path, monkeypatch):
    rng = np.random.default_rng(16)

    def pool(n_neg, n_pos):
        return pd.DataFrame({"truth": np.r_[np.zeros(n_neg), np.ones(n_pos)].astype(int),
                             "score": np.r_[rng.normal(0, 1, n_neg), rng.normal(4, 1, n_pos)]})
    sets = {"big": {"r0": pool(900, 100)}, "small": {"r0": pool(230, 27)}}
    monkeypatch.setattr(ca, "per_patient_sets", lambda a: sets)
    args = type("A", (), {"draws": 5, "out": str(tmp_path)})()
    assert ca.cmd_sequential(args) == 0
    res = pd.read_csv(tmp_path / "sequential_runs.csv")
    fits = lambda n: {c for c, plan, _ in ca.SEQUENTIAL_CONFIGS if plan[-1] + 30 <= n}
    assert set(res.loc[res["dataset"] == "big", "config"]) == fits(1000)
    assert set(res.loc[res["dataset"] == "small", "config"]) == fits(257) == {"fixed 100", "fixed 200",
                                                                             "plan 100/200", "naive 100/200"}
    sm = pd.read_csv(tmp_path / "sequential.csv")
    assert {"worst_run_failing", "mean_graded"} <= set(sm.columns) and (tmp_path / "sequential.txt").is_file()


def test_gating_rows_separates_the_arms():
    # a: two gradable photos, non-referable. b: referable, its only gradable photo low, an
    # ungradable photo high. c: no gradable photo (a retake under the label arm).
    ph = pd.DataFrame({"patient": ["a", "a", "b", "b", "c"], "eye": ["L", "R", "L", "R", "L"],
                       "gradable": [True, True, True, False, False], "truth": [0, 0, 1, 1, 0],
                       "p": [0.1, 0.2, 0.3, 0.9, 0.8]})
    y_val, s_val = np.r_[np.ones(20), np.zeros(20)], np.r_[np.linspace(0.5, 1, 20), np.linspace(0, 0.3, 20)]
    rows = {r["arm"]: r for r in ca.gating_rows(y_val, s_val, ph)}
    c = weibull_cutoff(s_val[y_val == 1], 0.85)
    assert 0.3 < c < 0.8
    assert rows["label"]["patients"] == 2 and rows["label"]["not_scored"] == 1 and rows["label"]["sens"] == 0.0
    assert rows["every photo"]["patients"] == 3 and rows["every photo"]["sens"] == 1.0   # b's eyes: 0.3, 0.9
    assert rows["every photo"]["spec"] == 0.5                                             # c flagged at 0.8
    assert rows["every, paired"]["patients"] == 2 and rows["every, paired"]["spec"] == 1.0
    assert rows["photos, truth 0"]["ungradable"] == 1 and rows["photos, truth 0"]["p_ungradable"] == 0.8


def test_pooled_phone_sets_stack_the_folds_per_seed():
    rows = []
    for k in range(2):
        for s in range(2):
            for i in range(3):
                pid = f"p{k}{i}"                                   # fold k's test patients
                rows.append({"run": f"exp_cv_mixed/fold{k}/seed{s}", "part": "test", "patient": pid, "eye": "L",
                             "gradable": True, "truth": float(i == 0), "p": 0.1 * (i + 1) + s})
    cvp = pd.DataFrame(rows)
    pooled = ca.pooled_phone_sets(cvp)
    assert sorted(pooled) == ["seed0", "seed1"] and len(pooled["seed0"]) == 6
    assert pooled["seed1"].loc["p02", "score"] == pytest.approx(1.3)
    bad = pd.concat([cvp, cvp.assign(run=cvp["run"].str.replace("fold1", "fold2"))])
    with pytest.raises(SystemExit):
        ca.pooled_phone_sets(bad)


def test_devices_pairs_the_draws_and_averages_seeds(tmp_path, monkeypatch):
    rng = np.random.default_rng(17)
    n = 300
    truth = (rng.random(n) < 0.3).astype(int)
    p = np.clip(0.5 * truth + rng.normal(0.25, 0.15, n), 0, 1)
    # phone: two folds x two seeds, every photo scored identically by both seeds
    rows = []
    for k in range(2):
        for s in range(2):
            for i in range(k * n // 2, (k + 1) * n // 2):
                rows.append({"run": f"exp_cv_mixed/fold{k}/seed{s}", "part": "test", "file": f"{i}.1.jpg",
                             "patient": f"p{i}", "eye": "L", "gradable": True, "truth": float(truth[i]), "p": p[i]})
    cvp = tmp_path / "pred.csv"
    pd.DataFrame(rows).to_csv(cvp, index=False)
    atlas = tmp_path / "atlas"
    (atlas / "brset_nikon").mkdir(parents=True)
    pd.DataFrame({"file": [f"n{i}.jpg" for i in range(n)], "patient": [f"q{i}" for i in range(n)],
                  "final_icdr": np.where(truth == 1, 2, 0), "laterality": "L", "final_quality": 1,
                  "p_dr_referable__fold0_seed0": p, "p_dr_referable__fold0_seed1": p}).to_csv(
        atlas / "brset_nikon" / "scores.csv", index=False)
    pools = ca.device_pools(str(atlas), str(cvp))
    ph = pools["mbrset_phone_pooled"]
    assert sorted(ph["single"]) == ["seed0", "seed1"] and len(ph["ensemble"]["all"]) == n
    assert list(ph["single"]["seed0"].index) == list(ph["ensemble"]["all"].index)
    import site_calibrate as sc
    monkeypatch.setattr(sc, "DEFAULT_PLAN", (100, 200))
    args = type("A", (), {"atlas": str(atlas), "cv_predictions": str(cvp), "tta_atlas": None, "draws": 20,
                          "out": str(tmp_path / "out")})()
    assert ca.cmd_devices(args) == 0
    res = pd.read_csv(tmp_path / "out" / "devices_runs.csv")
    for d in ("mbrset_phone_pooled", "brset_nikon"):
        r = res[res["dataset"] == d].set_index("device")
        same = ["certified", "certified_and_failing", "mean_graded", "auroc"]
        single = r.loc["single", same]
        single = single.iloc[0] if isinstance(single, pd.DataFrame) else single
        assert np.allclose(single.to_numpy(dtype=float), r.loc["ensemble", same].to_numpy(dtype=float), equal_nan=True)
