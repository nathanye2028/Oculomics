"""external_cutoffs.py: the two rules, the IDx truth, Step 1's decision and its pooling."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import external_cutoffs as ec  # noqa: E402


def test_rule_b_is_the_larger_head_per_eye_then_the_worse_eye():
    ph = pd.DataFrame({"patient": ["1"] * 4 + ["2"] * 2, "eye": ["L", "L", "R", "R", "L", "R"],
                       "gradable": [True, True, True, False, True, True],
                       "p_dr": [0.2, 0.4, 0.1, 0.9, 0.5, 0.1], "p_ed": [0.1, 0.1, 0.6, 0.0, 0.2, 0.3]})
    per = ec.patient_rule_scores(ph)
    assert per.loc["1", "A"] == pytest.approx(0.3)     # L mean 0.3; R only gradable photo 0.1
    assert per.loc["1", "B"] == pytest.approx(0.6)     # R: max(0.1, 0.6)
    assert per.loc["2", "A"] == pytest.approx(0.5) and per.loc["2", "B"] == pytest.approx(0.5)
    assert (per["B"] >= per["A"]).all()


def test_idx_truth_matches_cv_verdict():
    lab = pd.DataFrame({"patient": ["a", "a", "b", "c", "d"],
                        "final_icdr": [0, 2, 0, np.nan, 1], "final_edema": [0, 0, 1, 0, np.nan]})
    t = ec.truths(lab)
    assert t.loc["a", "idx"] == 1 and t.loc["b", "idx"] == 1     # DR, edema only
    assert np.isnan(t.loc["c", "idx"])                           # no DR grade, no edema
    assert t.loc["d", "idx"] == 0                                 # graded not referable, edema unknown


def _table(sa, pa, sb, pb, target=0.875):
    return pd.DataFrame([{"rule": "A", "target": target, "endpoint": 2, "sens": sa, "spec": pa},
                         {"rule": "B", "target": target, "endpoint": 2, "sens": sb, "spec": pb}])


@pytest.mark.parametrize("sb,pb,want", [(0.89, 0.85, "B"), (0.89, 0.849, "B"), (0.89, 0.8389, "A"),
                                        (0.873, 0.86, "A"), (0.86, 0.90, "A")])
def test_decision_criterion(sb, pb, want):
    assert ec.decide(_table(0.873, 0.856, sb, pb), target=0.875)["rule"] == want


def test_decision_reads_the_plans_target_only():
    """Default target is the author's 0.85; rows at the other target do not enter the decision."""
    assert ec.DECISION_TARGET == 0.85
    t = pd.concat([_table(0.844, 0.904, 0.861, 0.885, target=0.85),      # REPORT 10.20 Step 1 at 0.85
                   _table(0.873, 0.856, 0.881, 0.850, target=0.875)])    # would pick B at 0.875
    assert ec.decide(t)["rule"] == "A" and ec.decide(t)["target"] == 0.85
    assert ec.decide(t, target=0.875)["rule"] == "B"


def test_evaluate_pools_folds_per_seed_and_flags_by_cutoff():
    rng = np.random.default_rng(0)
    rows, lab = [], []
    for k in (0, 1):
        for part, n in (("val", 40), ("test", 60)):
            for i in range(n):
                pid = f"{part}{k}_{i}"
                y = int(rng.random() < 0.3)
                lab.append({"patient": pid, "final_icdr": 2 if y else 0, "final_edema": 0})
                for s in (0,):
                    rows.append({"run": f"exp/fold{k}/seed{s}", "seed": s, "part": part, "file": pid + ".jpg",
                                 "patient": pid, "eye": "L", "gradable": True, "truth": y,
                                 "p": float(np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1), 0.001, 0.999)),
                                 "p_edema": 0.0})
    pred = pd.DataFrame(rows)
    lab = pd.DataFrame(lab).drop_duplicates("patient")
    table, per_seed, cuts = ec.evaluate(pred, ec.truths(lab))
    assert set(cuts["rule"]) == {"A", "B"} and len(cuts) == 2 * 2 * 2      # runs x rules x targets
    a1 = table[(table["rule"] == "A") & (table["endpoint"] == 1) & np.isclose(table["target"], 0.85)]
    assert int(a1["patients"].iloc[0]) == 120                               # both folds' test patients
    assert 0.7 < float(a1["sens"].iloc[0]) <= 1.0
    # with no edema signal, B is A
    b1 = table[(table["rule"] == "B") & (table["endpoint"] == 1) & np.isclose(table["target"], 0.85)]
    assert float(b1["sens"].iloc[0]) == pytest.approx(float(a1["sens"].iloc[0]))
