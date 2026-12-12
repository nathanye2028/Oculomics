"""cutoff_study.py: the cutoff rules replayed on saved phone-model scores (validation rows only),
and the study's table."""
import numpy as np
import pandas as pd
import pytest

import cutoff_study as cs


def _predictions(tmp_path, n_pat=120, seeds=2, prev=0.28, rng=None):
    rng = rng or np.random.default_rng(1)
    rows = []
    for seed in range(seeds):
        for i in range(n_pat):
            t = float(rng.random() < prev)
            part = "val" if i < n_pat // 2 else "test"
            for k in range(2):
                p = 1 / (1 + np.exp(-(rng.normal(2.0 if t else -2.0, 1.5))))
                rows.append({"run": "x", "arm": "mixed", "seed": seed, "part": part, "file": f"{i}.{k}", "patient": f"p{i}",
                             "eye": "right", "gradable": i % 10 != 9 or k == 0, "truth": t, "p": float(np.clip(p, 1e-4, 1 - 1e-4)),
                             "photo_threshold": 0.5})
    f = tmp_path / "predictions.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    return f


def test_pools_read_validation_rows_of_one_arm_and_the_highest_gradable_photo(tmp_path):
    pools = cs.patient_pools(pd.read_csv(_predictions(tmp_path)), "mixed")
    assert sorted(pools) == [0, 1] and all(len(y) == len(s) for y, s in pools.values())
    assert all(len(y) <= 60 for y, _ in pools.values())                  # the validation half only
    with pytest.raises(SystemExit):
        cs.main(["--predictions", str(_predictions(tmp_path)), "--arm", "absent"])


def test_study_reports_every_rule_and_the_rate_rule_is_the_most_stable(tmp_path):
    pools = cs.patient_pools(pd.read_csv(_predictions(tmp_path)), "mixed")
    rows = cs.study(pools, [0.28] * 4, audit=10, min_audit_pos=8, champion=(0.8, 0.87), reps=6, target=0.85, bw=0.3, seed=1)
    d = pd.DataFrame(rows)
    assert set(d["rule"]) == {"rate", "calibrated", "audit"}
    assert d[["sens", "spec"]].stack().between(0, 1).all()
    assert set(d.loc[d["rule"] == "audit", "audit_pos"]) <= set(range(8, 41))
    assert set(d.loc[d["rule"] == "rate", "chunk"]) == {1, 2, 3, 4}
    last = d[d["chunk"] == 4]
    spread = last.groupby("rule")["spec"].std()
    assert spread["rate"] < spread["audit"]
    txt = cs.table(rows, (2, 4))
    for rule in ("rate", "calibrated", "audit"):
        assert rule in txt


def test_main_writes_the_rows(tmp_path):
    out = tmp_path / "rows.csv"
    assert cs.main(["--predictions", str(_predictions(tmp_path)), "--reps", "2", "--audit", "10", "--out", str(out)]) == 0
    d = pd.read_csv(out)
    assert set(d["scenario"]) == {"stationary", "step"} and set(d["audit"]) == {10}
