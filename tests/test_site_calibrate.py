"""site_calibrate.py: the certification rule applied to one site's graded sample."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import camera_atlas as ca  # noqa: E402
import site_calibrate as sc  # noqa: E402


def sample(n_pos, n_neg, sep, seed=0):
    rng = np.random.default_rng(seed)
    s = np.r_[rng.normal(sep, 1, n_pos), rng.normal(0, 1, n_neg)]
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    return s, y


def test_certified_when_the_ranking_has_room():
    s, y = sample(40, 400, sep=4.0)
    out = sc.calibrate(s, y)
    assert out["decision"] == "CERTIFIED"
    assert out["cutoff"] == ca.tolerance_cutoff(s[y == 1], 0.85, 0.10)[0]       # the simulated rule, unchanged
    assert out["specificity_lower_bound"] >= 0.825


def test_too_few_referable_asks_for_more():
    s, y = sample(9, 200, sep=4.0)
    out = sc.calibrate(s, y)
    assert out["decision"] == "GRADE MORE" and out["cutoff"] is None
    assert out["more_referable_needed"] == 6
    assert out["more_patients_needed_approx"] == int(np.ceil(6 / (9 / 209)))


def test_bound_short_but_observed_spec_good_asks_for_negatives():
    pos = np.linspace(1.0, 2.0, 20)
    c = ca.tolerance_cutoff(pos, 0.85, 0.10)[0]
    neg = np.r_[np.full(26, c - 1.0), np.full(4, c + 1.0)]          # specificity 26/30 = 0.867
    s, y = np.r_[pos, neg], np.r_[np.ones(20), np.zeros(30)]
    out = sc.calibrate(s, y)
    assert out["decision"] == "GRADE MORE" and out["sample_specificity"] > 0.825
    need = out["more_non_referable_needed"]
    k = int(np.floor(out["sample_specificity"] * (30 + need)))
    assert ca.spec_lower_bound(k, 30 + need) >= 0.825                          # enough
    k1 = int(np.floor(out["sample_specificity"] * (30 + need - 1)))
    assert ca.spec_lower_bound(k1, 30 + need - 1) < 0.825                      # and the fewest


def test_poor_ranking_is_not_certifiable():
    s, y = sample(60, 300, sep=0.8)
    out = sc.calibrate(s, y)
    assert out["decision"] == "NOT CERTIFIABLE" and out["point_specificity_upper"] < 0.825


def test_one_low_referable_at_the_minimum_asks_for_more_not_refusal():
    """With exactly 15 referable patients the guarantee allows only the LOWEST referable score; one
    low-scoring referable patient then sinks specificity (BRSET Nikon, 200 graded, 11 December).
    That is a sample-size problem, not the camera's: more referable patients move the cutoff up."""
    pos = np.r_[-3.0, np.linspace(2.0, 4.0, 14)]
    neg = np.random.default_rng(5).normal(0, 1, 185)
    s, y = np.r_[pos, neg], np.r_[np.ones(15), np.zeros(185)]
    out = sc.calibrate(s, y)
    assert out["cutoff"] == -3.0 and out["sample_specificity"] < 0.825
    assert out["decision"] == "GRADE MORE" and out["point_specificity"] > 0.825
    assert out["guarantee_schedule"][15] == 0 and out["guarantee_schedule"][200] > 10


def test_slightly_low_point_specificity_with_few_negatives_is_not_a_refusal():
    """DDR, 200 graded, 11 December: specificity 0.814 at the 85 %-sensitivity point from ~100
    non-referable patients; 400 graded certified. Sampling error, not the camera."""
    pos = np.linspace(1.0, 3.0, 98)
    c_hat = __import__("cv_verdict").weibull_cutoff(pos, 0.85)
    neg = np.r_[np.full(83, c_hat - 1.0), np.full(19, c_hat + 0.5)]      # 83 / 102 = 0.814
    s, y = np.r_[pos, neg], np.r_[np.ones(98), np.zeros(102)]
    out = sc.calibrate(s, y)
    assert abs(out["point_specificity"] - 83 / 102) < 1e-12 and out["point_specificity_upper"] > 0.825
    assert out["decision"] == "GRADE MORE"


def test_guaranteed_order_matches_the_atlas():
    x = np.arange(1, 41, dtype=float)
    for n in (15, 20, 40):
        j = sc.guaranteed_order(n)
        assert ca.tolerance_cutoff(x[:n], 0.85, 0.10)[0] == x[j - 1]
    assert sc.guaranteed_order(14) == 0 and sc.guaranteed_order(15) == 1


def test_needed_negatives():
    assert sc.needed_negatives(0.80) is None
    n = sc.needed_negatives(0.95)
    assert ca.spec_lower_bound(int(np.floor(0.95 * n)), n) >= 0.825
    assert ca.spec_lower_bound(int(np.floor(0.95 * (n - 1))), n - 1) < 0.825


def test_photo_rows_use_rule_a(tmp_path):
    # patient a: two photos of one eye (mean 0.6) and one of the other (0.2): rule A = 0.6
    ph = pd.DataFrame({"patient": ["a", "a", "a", "b"], "eye": ["L", "L", "R", "L"],
                       "gradable": [True, True, True, False], "p": [0.5, 0.7, 0.2, 0.9], "truth": [1, 1, 1, 0]})
    per = sc.patients_from_photos(ph)
    assert list(per.index) == ["a"] and per.loc["a", "score"] == pytest.approx(0.6)   # b has no gradable photo


def test_cli(tmp_path, capsys):
    s, y = sample(40, 400, sep=4.0)
    p = tmp_path / "site.csv"
    pd.DataFrame({"score": s, "referable": y.astype(int)}).to_csv(p, index=False)
    assert sc.main(["--patients", str(p), "--look", "1", "--json", str(tmp_path / "d.json")]) == 0
    text = capsys.readouterr().out
    assert "decision: CERTIFIED" in text and "look 1 of 2" in text and (tmp_path / "d.json").is_file()


def test_union_bound_holds_in_simulation():
    """Sites drawn from a camera whose true specificity at the guaranteed cutoff is near the bar:
    certified-and-failing stays under 0.20."""
    rng = np.random.default_rng(3)
    big_s, big_y = sample(4000, 20000, sep=2.2, seed=4)
    fails = 0
    for _ in range(300):
        pick = rng.choice(len(big_s), 400, replace=False)
        out = sc.calibrate(big_s[pick], big_y[pick])
        if out["decision"] == "CERTIFIED":
            c = out["cutoff"]
            sens = (big_s[big_y == 1] >= c).mean()
            spec = (big_s[big_y == 0] < c).mean()
            fails += not (sens >= 0.85 and spec >= 0.825)
    assert fails / 300 <= 0.20


# ---- planned looks (several decisions, one error budget) ----------------------------------- #

def test_min_referable():
    assert sc.min_referable() == ca.MIN_POS_FOR_GUARANTEE == 15
    for d, n in ((0.05, 19), (0.10 / 3, 21), (0.05 / 2, 23)):
        m = sc.min_referable(0.85, d)
        assert m == n and sc.guaranteed_order(m, 0.85, d) == 1 and sc.guaranteed_order(m - 1, 0.85, d) == 0


def test_a_plan_splits_the_budget():
    s, y = sample(40, 400, sep=4.0)
    one, plan = sc.calibrate(s, y), sc.calibrate(s, y, looks=3, look=1)
    assert plan["confidence_sensitivity"] == pytest.approx(1 - 0.10 / 3)
    assert plan["confidence_specificity"] == pytest.approx(1 - 0.10 / 3)
    assert plan["cutoff"] == ca.tolerance_cutoff(s[y == 1], 0.85, 0.10 / 3)[0] <= one["cutoff"]
    assert plan["specificity_lower_bound"] < one["specificity_lower_bound"]
    with pytest.raises(ValueError):
        sc.calibrate(s, y, looks=2, look=3)


def test_twenty_referable_is_enough_for_one_look_not_for_a_third_of_the_budget():
    s, y = sample(20, 400, sep=4.0)
    assert sc.calibrate(s, y)["cutoff"] is not None
    out = sc.calibrate(s, y, looks=3, look=1)
    assert out["decision"] == "GRADE MORE" and out["more_referable_needed"] == 1


def test_the_last_look_never_says_grade_more():
    s, y = sample(9, 200, sep=4.0)
    assert sc.calibrate(s, y, looks=3, look=2)["decision"] == "GRADE MORE"
    last = sc.calibrate(s, y, looks=3, look=3)
    assert last["decision"] == "NOT CERTIFIED" and "last look" in last["reason"]
    assert sc.calibrate(s, y)["decision"] == "GRADE MORE"          # no plan: one decision, as before


def test_cli_plan(tmp_path, capsys):
    s, y = sample(12, 188, sep=4.0)
    p = tmp_path / "site.csv"
    pd.DataFrame({"score": s, "referable": y.astype(int)}).to_csv(p, index=False)
    assert sc.main(["--patients", str(p), "--plan", "200,400", "--look", "1"]) == 0
    text = capsys.readouterr().out
    assert "look 1 of 2" in text and "next: grade up to 400 patients" in text
    assert sc.main(["--patients", str(p), "--look", "1"]) == 0                       # the default plan
    assert "look 1 of 2" in (text := capsys.readouterr().out) and "next: grade up to 800 patients" in text
    assert sc.DEFAULT_PLAN == (400, 800)
    assert sc.main(["--patients", str(p), "--plan", "none"]) == 0
    assert "declare a plan" in capsys.readouterr().out
    for bad in ([], ["--plan", "200,400"], ["--plan", "400,200", "--look", "1"], ["--plan", "200,400", "--look", "3"],
                ["--plan", "none", "--look", "1"]):
        with pytest.raises(SystemExit):
            sc.main(["--patients", str(p), *bad])


def test_a_planned_site_keeps_the_bound_on_a_camera_that_just_fails():
    """Negatives N(0,1), referable N(1.8,1): at 85 % sensitivity specificity is 0.78, below the bar,
    so every certification is a false one; a three-look plan keeps them under 0.20."""
    rng = np.random.default_rng(11)
    big_s, big_y = sample(1500, 6000, sep=1.8, seed=12)
    out = sc.simulate_plan(big_y, big_s, (200, 400, 800), 150, rng, split=True)
    assert out["draws"] == 150 and out["certified"] == out["certified_and_failing"] <= 0.20
    assert 200 <= out["mean_graded"] <= 800
    assert sc.simulate_plan(big_y, big_s, (400, 200), 5, rng)["draws"] == 0        # looks must increase


def test_with_replacement_judges_on_the_whole_pool_and_allows_a_small_pool():
    rng = np.random.default_rng(13)
    s, y = sample(60, 240, sep=1.8, seed=14)                     # 300 patients, plan up to 800
    assert sc.simulate_plan(y, s, (200, 400, 800), 5, rng)["draws"] == 0
    out = sc.simulate_plan(y, s, (200, 400, 800), 40, rng, with_replacement=True)
    assert out["draws"] == 40 and out["with_replacement"] is True
    assert out["certified"] == out["certified_and_failing"] <= 0.20       # the pool fails the bar
