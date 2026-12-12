"""audit_power.py: the gap is solved for, larger audits reject a worse model more often, validation rows only."""
import numpy as np
import pandas as pd

import audit_power as ap


def _pred():
    rng = np.random.default_rng(0)
    truth = (rng.random(150) < 0.3).astype(float)
    base = np.where(truth == 1, 1.6, -1.6) + rng.normal(0, 1.3, 150)
    rows = []
    for seed in range(3):
        z = base + rng.normal(0, 0.5, 150)
        for i in range(150):
            rows.append({"arm": "mixed", "seed": seed, "part": "val" if i < 120 else "test", "patient": f"p{i}",
                         "gradable": True, "truth": truth[i], "p": 1 / (1 + np.exp(-z[i]))})
    return pd.DataFrame(rows)


def test_matrix_holds_validation_patients_and_the_gap_is_reached():
    y, s = ap.patient_matrix(_pred())
    assert len(y) == 120 and sorted(s) == [0, 1, 2] and all(len(v) == 120 for v in s.values())
    assert ap.auroc(np.array([0, 1]), np.array([0.1, 0.9])) == 1.0 and ap.auroc(np.array([0, 1]), np.array([1.0, 1.0])) == 0.5
    for gap in (-0.04, 0.0, 0.04):
        Y, A, B, got = ap.noise_for_gap(y, s[0], s[1], gap, np.random.default_rng(1))
        assert abs(got - gap) < 0.004 and len(Y) == len(A) == len(B)


def test_a_larger_audit_rejects_a_worse_model_more_often():
    y, s = ap.patient_matrix(_pred())
    t = ap.accept_table(y, s, [10, 40], [6], [-0.06, 0.06], [0.02], 0.3, 60, 3).set_index(["gap", "k"])["accept"]
    assert t[(0.06, 40)] < t[(0.06, 10)]
    assert t[(-0.06, 40)] > t[(0.06, 40)]
