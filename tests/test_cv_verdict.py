"""cv_verdict.py: the pre-registered cross-validation verdict, on synthetic folds and runs."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv_verdict as cvv  # noqa: E402
import make_cv_splits as mk  # noqa: E402
from test_cv_splits import _labels  # noqa: E402


def _setup(tmp_path, rng, n=500, sep=2.5, edema_only_low=True):
    lab = _labels(rng, n)
    folds = mk.cv_splits(lab, folds=5, val=60, seed=1)
    fdir = tmp_path / "cv"
    fdir.mkdir()
    for k, d in enumerate(folds):
        d.to_csv(fdir / f"split_handheld_fold{k}.csv", index=False)
    dr = mk.patient_truth(lab, "dr_referable")
    rows = []
    for k, d in enumerate(folds):
        for s in range(5):
            run = str(tmp_path / "runs" / f"fold{k}" / f"seed{s}")
            for part in ("val", "test"):
                for _, r in lab[lab.patient.map(d.drop_duplicates("patient").set_index("patient").split) == part].iterrows():
                    t = 1.0 if r.final_icdr == 2.0 else (np.nan if r.final_icdr != r.final_icdr else 0.0)
                    pref = dr[r.patient] == 1
                    z = rng.normal(sep if pref else 0.0, 1.0)
                    rows.append({"run": run, "arm": "mixed", "seed": s, "part": part, "file": r.file,
                                 "patient": r.patient, "eye": r.laterality, "gradable": True, "truth": t,
                                 "p": 1 / (1 + np.exp(-(z - sep / 2))), "photo_threshold": 0.5})
    return lab, pd.DataFrame(rows), fdir


def _cv(tmp_path, seed, **kw):
    lab, pred, fdir = _setup(tmp_path, np.random.default_rng(seed), **kw)
    cv = cvv.CV(pred, cvv.read_folds(str(fdir)))
    per = cvv.add_idx_truth(cv.per, mk.patient_truth(lab, "edema"))
    return lab, pred, fdir, cv, per


def _row(t, ep="1", target=0.85, name="all patients"):
    return t[(t.endpoint.str.startswith(ep)) & (t.patients_set == name) & (t.val_target == target)].iloc[0]


def test_the_rule_aims_at_its_target_and_the_verdict_is_on_point_estimates(tmp_path):
    lab, pred, fdir, cv, per = _cv(tmp_path, 0, sep=6.0)
    assert len(per) == lab.patient.nunique() and len(cv.runs) == 25
    t = cvv.evaluate(cv, per, cvv.subsets_for(per), (0.85, 0.90), 200)
    r = _row(t)
    assert r.positives == int((mk.patient_truth(lab) == 1).sum())
    assert r.sens_lo <= r.sensitivity <= r.sens_hi and r.spec_lo <= r.specificity <= r.spec_hi
    # a perfect ranking: specificity 1, sensitivity near the cutoff's target (it aims, it does not exceed)
    assert r.specificity == 1.0 and abs(r.sensitivity - 0.85) < 0.04
    line = cvv.verdict_lines(t)[0]
    assert ("PASS" in line.split("->")[1]) == (r.sensitivity >= 0.85 and r.specificity >= 0.825)
    assert "reported, not judged" in line
    hi = _row(t, target=0.90)                                             # the operating table moves the right way
    assert hi.sensitivity >= r.sensitivity and abs(hi.sensitivity - 0.90) < 0.04


def test_the_interval_counts_where_the_cutoffs_land(tmp_path):
    lab, pred, fdir, cv, per = _cv(tmp_path, 1, n=600, sep=2.0)
    F0, c0 = cv.flags(0.85)
    rng = np.random.default_rng(0)
    vidx = {k: rng.integers(0, len(cv.val[(k, 0)][0]), size=len(cv.val[(k, 0)][0])) for k in cv.fold_pos}
    F1, c1 = cv.flags(0.85, vidx)
    assert c0 != c1 and not np.array_equal(F0, F1)                        # resampled validation re-places cutoffs
    assert np.array_equal(cv.flags(0.85)[0], F0)                          # and the point estimate is unchanged
    t = cvv.evaluate(cv, per, cvv.subsets_for(per), (0.85,), 300)
    r = _row(t)
    half = (r.sens_hi - r.sens_lo) / 2
    binom = 1.96 * np.sqrt(r.sensitivity * (1 - r.sensitivity) / r.positives)
    assert half > 0.5 * binom                                             # not narrower than the test sample alone allows


def test_a_weak_model_fails_on_specificity(tmp_path):
    lab, pred, fdir, cv, per = _cv(tmp_path, 2, n=600, sep=0.8)
    t = cvv.evaluate(cv, per, cvv.subsets_for(per), (0.85,), 0)
    assert _row(t).specificity < 0.825 and "FAIL" in cvv.verdict_lines(t)[0]


def test_idx_truth_adds_edema_only_patients_with_the_same_referrals(tmp_path):
    lab, pred, fdir, cv, per = _cv(tmp_path, 3, sep=6.0)
    only = per.index[(per.dr == 0) & (per.edema == 1)]
    assert len(only) > 0 and (per.loc[only, "idx"] == 1).all()
    assert ((per.dr == 1) <= (per.idx == 1)).all()
    t = cvv.evaluate(cv, per, cvv.subsets_for(per), (0.85,), 0)
    one, two = _row(t, "1"), _row(t, "2")
    assert two.positives == one.positives + len(only)
    assert two.sensitivity < one.sensitivity                              # edema-only patients score low: missed
    assert len(cvv.verdict_lines(t)) == 2


def test_subsets_and_refusals(tmp_path):
    lab, pred, fdir, cv, per = _cv(tmp_path, 4, sep=3.0)
    scored = per.index[per.gradable.astype(bool) & per.dr.notna()]
    t = cvv.evaluate(cv, per, cvv.subsets_for(per, dev=set(scored[:100]), lockbox=set(scored[100:200])), (0.85,), 0)
    assert _row(t, name="without the development patients").patients == _row(t).patients - 100
    assert _row(t, name="lockbox test patients only").patients == 100
    folds = cvv.read_folds(str(fdir))
    with pytest.raises(SystemExit, match="incomplete"):
        cvv.CV(pred[~((pred.run.str.contains("fold2")) & (pred.seed == 3))], folds)
    bad = pred.copy()
    bad.loc[(bad.run.str.contains("fold0")) & (bad.part == "test"), "part"] = "val"
    with pytest.raises(SystemExit, match="differ from the fold file"):
        cvv.CV(bad, folds)
    with pytest.raises(SystemExit, match="one arm"):
        cvv.CV(pred.assign(arm=np.where(pred.seed == 0, "phone", "mixed")), folds)


def test_command_line_writes_the_report_and_reads_the_edema_head(tmp_path):
    lab, pred, fdir = _setup(tmp_path, np.random.default_rng(4), sep=4.0)
    ed = mk.patient_truth(lab, "edema")
    for run, g in pred[pred.part == "test"].groupby("run"):
        os.makedirs(run, exist_ok=True)
        e = g.patient.map(ed).fillna(0).to_numpy()
        g.assign(p_edema=0.2 + 0.6 * e)[["file", "p_edema"]].to_csv(os.path.join(run, "predictions_mixed.csv"), index=False)
    pf, lf = tmp_path / "pred.csv", tmp_path / "labels.csv"
    pred.to_csv(pf, index=False)
    lab.to_csv(lf, index=False)
    out = tmp_path / "out" / "cv_verdict.txt"
    assert cvv.main(["--predictions", str(pf), "--fold-dir", str(fdir), "--labels", str(lf), "--n-boot", "50",
                     "--edema-from-runs", "--out", str(out)]) == 0
    txt = out.read_text()
    assert "ENDPOINT 1 referable DR" in txt and "ENDPOINT 2 IDx-DR" in txt and "0.875" in txt
    assert "AUROC (mean over seeds): 1.000" in txt
    assert (tmp_path / "out" / "cv_verdict.csv").exists() and (tmp_path / "out" / "cv_verdict_folds.csv").exists()
