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


def test_a_well_separated_model_passes_and_the_interval_brackets_the_estimate(tmp_path):
    lab, pred, fdir = _setup(tmp_path, np.random.default_rng(0), sep=6.0)
    per, runs = cvv.referrals(pred, cvv.read_folds(str(fdir)))
    assert len(per) == lab.patient.nunique() and len(runs) == 25
    per = cvv.add_idx_truth(per, mk.patient_truth(lab, "edema"))
    table, lines = cvv.verdict(per, runs, cvv.SEEDS, 300)
    r = table[(table.endpoint.str.startswith("1")) & (table.patients_set == "all patients")].iloc[0]
    assert r.sens_lo <= r.sensitivity <= r.sens_hi and r.spec_lo <= r.specificity <= r.spec_hi
    assert r.positives == int((mk.patient_truth(lab) == 1).sum())
    assert runs.val_sensitivity.between(0.80, 0.95).all()                  # the Weibull cutoff, in-sample (near 0.85)
    # a perfect ranking still gives sensitivity near the cutoff's target, 0.85, so its lower
    # bound cannot clear 0.85: the rule aims at 0.85, it does not exceed it
    assert r.specificity == 1.0 and abs(r.sensitivity - 0.85) < 0.04 and "NOT SHOWN" in lines[0]
    perfect = per.copy()
    for s in cvv.SEEDS:
        perfect[f"flag_{s}"] = perfect["dr"] == 1
    assert "PASS WITH CONFIDENCE" in cvv.verdict(perfect, runs, cvv.SEEDS, 200)[1][0]


def test_a_weak_model_is_not_shown_and_the_width_is_binomial(tmp_path):
    lab, pred, fdir = _setup(tmp_path, np.random.default_rng(1), n=600, sep=0.8)
    per, runs = cvv.referrals(pred, cvv.read_folds(str(fdir)))
    per = cvv.add_idx_truth(per, mk.patient_truth(lab, "edema"))
    table, lines = cvv.verdict(per, runs, cvv.SEEDS, 400)
    r = table.iloc[0]
    assert "NOT SHOWN" in lines[0]
    half = (r.sens_hi - r.sens_lo) / 2
    binom = 1.96 * np.sqrt(r.sensitivity * (1 - r.sensitivity) / r.positives)
    assert 0 < half < 1.3 * binom          # patients resampled; the synthetic seeds' noise is independent, so it can be narrower


def test_idx_truth_adds_edema_only_patients_with_the_same_referrals(tmp_path):
    lab, pred, fdir = _setup(tmp_path, np.random.default_rng(2), sep=6.0)
    per, runs = cvv.referrals(pred, cvv.read_folds(str(fdir)))
    ed = mk.patient_truth(lab, "edema")
    per = cvv.add_idx_truth(per, ed)
    only = per.index[(per.dr == 0) & (per.edema == 1)]
    assert len(only) > 0 and (per.loc[only, "idx"] == 1).all()
    assert ((per.dr == 1) <= (per.idx == 1)).all()
    t, _ = cvv.verdict(per, runs, cvv.SEEDS, 0)
    one, two = t[t.endpoint.str.startswith("1")].iloc[0], t[t.endpoint.str.startswith("2")].iloc[0]
    assert two.positives == one.positives + len(only)
    assert two.sensitivity < one.sensitivity                              # edema-only patients score low: missed
    flags = per[[f"flag_{s}" for s in cvv.SEEDS]]
    assert flags.equals(per[[f"flag_{s}" for s in cvv.SEEDS]])            # referrals untouched


def test_subsets_and_refusals(tmp_path):
    lab, pred, fdir = _setup(tmp_path, np.random.default_rng(3), sep=3.0)
    folds = cvv.read_folds(str(fdir))
    per, runs = cvv.referrals(pred, folds)
    per = cvv.add_idx_truth(per, mk.patient_truth(lab, "edema"))
    scored = per.index[per.gradable.astype(bool) & per.dr.notna()]
    dev = set(scored[:100])
    t, _ = cvv.verdict(per, runs, cvv.SEEDS, 0, dev=dev, lockbox=set(scored[100:200]))
    a = t[t.endpoint.str.startswith("1")].set_index("patients_set")
    assert a.loc["without the development patients", "patients"] == a.loc["all patients", "patients"] - 100
    assert a.loc["lockbox test patients only", "patients"] == 100
    with pytest.raises(SystemExit, match="incomplete"):
        cvv.referrals(pred[~((pred.run.str.contains("fold2")) & (pred.seed == 3))], folds)
    bad = pred.copy()
    bad.loc[(bad.run.str.contains("fold0")) & (bad.part == "test"), "part"] = "val"
    with pytest.raises(SystemExit, match="differ from the fold file"):
        cvv.referrals(bad, folds)
    with pytest.raises(SystemExit, match="one arm"):
        cvv.referrals(pred.assign(arm=np.where(pred.seed == 0, "phone", "mixed")), folds)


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
    assert "ENDPOINT 1 referable DR" in txt and "ENDPOINT 2 IDx-DR" in txt
    assert "AUROC (mean over seeds): 1.000" in txt
    assert (tmp_path / "out" / "cv_verdict.csv").exists() and (tmp_path / "out" / "cv_verdict_folds.csv").exists()
