"""patient_cutoff.py: the cutoff set on validation patients instead of photos -- on target
for new patients on average (the plain rule falls short), the photo cutoff's overshoot
and lost specificity on four-photo patients, no test label ever moving a validation
cutoff or the cross-fitted cutoff that judges a patient, and the rescoring run end to
end on a train_phone_ceiling.py run (same photos and scores as the run saved, the stored
photo cutoff and patient counts reproduced, the in-run patient cutoff the same)."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

import patient_cutoff as pc
from metadata_model import threshold_at_sensitivity
from patient_rule import patient_scores


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_weibull_cutoff_is_on_target_for_new_patients_and_plain_falls_short():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(36), np.zeros(90)].astype(int)        # the phone validation split's size
    sens = {"weibull": [], "plain": []}
    for _ in range(4000):
        s = np.r_[rng.normal(0, 1, 36), rng.normal(-2, 1, 90)]
        for q in sens:
            sens[q].append(1.0 - _phi(pc.cutoff_at(y, s, 0.85, q)))     # true sensitivity on new patients
    w, p = np.mean(sens["weibull"]), np.mean(sens["plain"])
    assert abs(w - 0.85) < 0.004
    assert p < 0.845 and w - p > 0.006                                  # 1 - 6/37 = 0.838 in expectation
    s = rng.normal(0, 1, 126)
    assert pc.cutoff_at(y, s, 0.85, "plain") == threshold_at_sensitivity(y, s, 0.85)
    assert np.isnan(pc.cutoff_at(np.zeros(5, int), np.arange(5.0), 0.85))
    with pytest.raises(ValueError):
        pc.cutoff_at(y, s, 0.85, "median")


def _photos(n, prev, rng, part="test", arm="m", seed=0, photo_threshold=np.nan):
    """mBRSET's shape: two photos per eye, two eyes per patient; referable patients show it in
    all four photos, one eye, or one photo (the real table's mix); a patient effect shared by
    every photo (quality, pigment) makes a patient's photos rise and fall together."""
    pats = np.repeat(np.arange(n), 4)
    ref = rng.random(n) < prev
    pattern = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]])[rng.choice(4, n, p=[.5, .22, .16, .12])]
    sick = np.where(ref[:, None], pattern, 0).ravel()
    z = (np.repeat(rng.normal(0, 1.3, n), 4) + np.repeat(rng.normal(0, 0.3, 2 * n), 2) + rng.normal(0, 0.5, 4 * n)
         + sick * np.repeat(rng.normal(3.6, 1.4, n), 4) - 2.5)
    return pd.DataFrame({"arm": arm, "seed": seed, "part": part, "file": [f"{part}{i}" for i in range(4 * n)],
                         "patient": [f"{part}{p}" for p in pats], "eye": np.tile(["right", "right", "left", "left"], n),
                         "gradable": rng.random(4 * n) > 0.06, "truth": sick.astype(float),
                         "p": 1 / (1 + np.exp(-z)), "photo_threshold": photo_threshold})


def _with_photo_cutoff(val, test):
    g = val[val.truth.notna()]
    t = threshold_at_sensitivity(g.truth.astype(int).to_numpy(), g.p.to_numpy(), 0.85)
    return pd.concat([val, test], ignore_index=True).assign(photo_threshold=t)


def test_the_photo_cutoff_overshoots_sensitivity_and_gives_up_specificity_per_patient():
    # large splits: with 3,000 patients a split's sensitivity still moves +-0.025 from seed to seed
    rng = np.random.default_rng(1)
    pred = _with_photo_cutoff(_photos(12000, 0.25, rng, "val"), _photos(12000, 0.21, rng, "test"))
    res = pc.evaluate(pred, margins=(), repeats=2, n_boot=2).set_index("rule")
    photo, patient = res.loc["photo"], res.loc["patient"]
    assert photo.sensitivity > 0.865 and photo.val_sensitivity > 0.865     # the overshoot shows on val already
    assert abs(patient.sensitivity - 0.85) < 0.03                          # on target on new patients
    assert patient.specificity > photo.specificity + 0.04
    assert patient.threshold > photo.threshold                             # the same decision, a higher cutoff
    assert abs(res.loc["patient_crossfit"].sensitivity - 0.85) < 0.03
    assert patient.specificity <= patient.oracle_spec + 0.02               # nothing beats the test's own ROC by much
    assert set(res.index) == {"photo", "patient", "patient_eye_mean", "patient_crossfit"}


def test_validation_cutoffs_never_read_test_labels():
    rng = np.random.default_rng(2)
    pred = _with_photo_cutoff(_photos(150, 0.28, rng, "val"), _photos(260, 0.21, rng, "test"))
    res = pc.evaluate(pred, repeats=3, n_boot=5)
    shuffled = pred.copy()
    t = shuffled.part == "test"
    shuffled.loc[t, "truth"] = rng.permutation(shuffled.loc[t, "truth"].to_numpy())
    res2 = pc.evaluate(shuffled, repeats=3, n_boot=5)
    fixed = res.rule != "patient_crossfit"                                 # its folds read test labels, by design
    assert np.allclose(res[fixed].threshold, res2[fixed].threshold)
    assert not np.allclose(res[fixed].sensitivity, res2[fixed].sensitivity)
    assert set(res.rule) == {"photo", "patient", "patient_eye_mean", "patient_at_0.875", "patient_at_0.9",
                             "patient_crossfit"}
    v = pred[pred.part == "val"]
    for rule, agg in (("patient", "any"), ("patient_eye_mean", "eye_mean")):  # the cutoff is the val patients'
        row = res[res.rule == rule].iloc[0]
        assert row.threshold == pytest.approx(pc.patient_cutoff(patient_scores(v, agg), 0.85))
        y, s = pc._labelled(patient_scores(v, agg))
        assert row.val_sensitivity == pytest.approx((s[y == 1] >= row.threshold).mean())
    m = res.set_index("rule")
    assert m.loc["patient_at_0.9"].threshold < m.loc["patient_at_0.875"].threshold < m.loc["patient"].threshold


def test_crossfit_never_judges_a_patient_by_a_cutoff_its_own_label_set():
    rng = np.random.default_rng(3)
    yv, sv = (rng.random(120) < 0.3).astype(int), rng.normal(0, 1, 120)
    yt, st = (rng.random(250) < 0.2).astype(int), rng.normal(0, 1, 250)
    sv[yv == 1] += 2
    st[yt == 1] += 2
    fold = pc.fold_ids(yt, 5, rng)
    assert set(np.bincount(fold[yt == 1])) <= {yt.sum() // 5, yt.sum() // 5 + 1}       # stratified
    flag, cuts = pc.crossfit_flags(yv, sv, yt, st, fold, 0.85)
    for k in range(5):
        y2 = yt.copy()
        y2[fold == k] = rng.permutation(1 - y2[fold == k])                # rewrite fold k's own labels
        f2, c2 = pc.crossfit_flags(yv, sv, y2, st, fold, 0.85)
        assert (f2[fold == k] == flag[fold == k]).all() and c2[k] == cuts[k]
        assert not np.allclose(np.delete(c2, k), np.delete(cuts, k))   # ...which only the other folds' cutoffs read


def test_retakes_and_ungraded_patients_set_no_cutoff():
    rng = np.random.default_rng(4)
    v = _photos(200, 0.3, rng, "val")
    base = pc.patient_cutoff(patient_scores(v, "any"), 0.85)
    extra = pd.DataFrame({"part": "val", "file": ["r1", "r2", "u1"], "patient": ["retake", "retake", "ungraded"],
                          "eye": ["right", "left", "right"], "gradable": [False, False, True],
                          "truth": [1.0, 1.0, np.nan], "p": [0.0, 0.0, 0.0]})
    assert pc.patient_cutoff(patient_scores(pd.concat([v, extra], ignore_index=True), "any"), 0.85) == base
    one = pd.DataFrame({"part": "val", "file": ["a", "b", "c", "d"], "patient": "x", "eye": ["r", "r", "l", "l"],
                        "gradable": [True, True, True, False], "truth": [0.0, 1.0, 0.0, 0.0],
                        "p": [0.1, 0.9, 0.2, 0.99]})
    per = patient_scores(one, "any")
    assert per.loc["x", "score"] == 0.9 and per.loc["x", "truth"] == 1    # every gradable photo can refer


def test_summary_and_rerun_from_saved_predictions(tmp_path):
    rng = np.random.default_rng(5)
    parts = []
    for arm in ("phone", "mixed"):
        for seed in (0, 1):
            parts.append(_with_photo_cutoff(_photos(130, 0.28, rng, "val", arm, seed),
                                            _photos(258, 0.21, rng, "test", arm, seed)))
    pred = pd.concat(parts, ignore_index=True)
    f = tmp_path / "predictions.csv"
    pred.to_csv(f, index=False)
    out = tmp_path / "out"
    assert pc.main(["--from-predictions", str(f), "--n-boot", "5", "--repeats", "2", "--out", str(out)]) == 0
    res = pd.read_csv(out / "cutoff.csv")
    assert len(res) == 2 * 2 * 6 and set(res.arm) == {"phone", "mixed"}
    txt = (out / "cutoff_summary.txt").read_text()
    assert "--- phone ---" in txt and "--- mixed ---" in txt and "minus photo" in txt
    # judged by the pre-registered primary (29 Nov): eye_mean, arm mixed
    assert "photo -> patient_eye_mean" in txt and "PRIMARY patient_eye_mean (the pre-registered arm)" in txt
    assert txt.count("PRIMARY patient_eye_mean") == 2
    old = tmp_path / "old"                                                 # the 28 Nov reading, on request
    assert pc.main(["--from-predictions", str(f), "--n-boot", "5", "--repeats", "2", "--primary", "patient",
                    "--out", str(old)]) == 0
    assert "photo -> patient\n" in (old / "cutoff_summary.txt").read_text()
    pd.testing.assert_frame_equal(pd.read_csv(old / "cutoff.csv"), res)   # the label changes nothing else
    assert "CHECKS" not in txt                                             # no checks.csv beside these predictions
    with pytest.raises(SystemExit, match="repeat"):
        pc.main(["--from-predictions", str(f), str(f), "--n-boot", "5", "--out", str(tmp_path / "dup")])
    with pytest.raises(ValueError, match="needs val and test"):
        pc.evaluate(pred[pred.part == "test"])


def test_rescoring_a_phone_ceiling_run_end_to_end(tmp_path):
    from test_retinareach import BACKBONE, _make_mbrset
    from train_phone_ceiling import main as ceiling
    rng = np.random.default_rng(6)
    _make_mbrset(tmp_path / "mbrset", 60, rng)
    run = tmp_path / "exp_phone_ceiling" / "seed0"
    ck = tmp_path / "ck_phone_ceiling" / "seed0.pt"
    assert ceiling(["--root", str(tmp_path / "mbrset"), "--backbone", BACKBONE, "--no-pretrained",
                    "--image-size", "64", "--epochs", "1", "--batch-size", "8", "--num-workers", "0",
                    "--device", "cpu", "--n-boot", "10", "--ema-decay", "0",
                    "--out", str(run), "--ckpt", str(ck)]) == 0
    # the trainer now keeps the validation photos' scores and both cutoffs
    assert (run / "predictions_val_phone.csv").exists()
    saved = torch.load(ck, map_location="cpu", weights_only=False)
    assert set(saved["thresholds"]) == {"trained", "patient", "patient_eye_mean"}
    assert saved["patient_cutoff"]["aggregation"] == {"patient": "any", "patient_eye_mean": "eye_mean"}
    assert saved["patient_cutoff"]["primary"] == "patient_eye_mean"
    ref = pd.read_csv(run / "referral.csv")
    assert set(ref.cutoff) == {"photo", "patient", "patient_eye_mean"}
    assert set(ref[ref.cutoff == "patient_eye_mean"].rule) == {"dr_referable"}

    out = tmp_path / "cutoff"
    assert pc.main(["--runs", str(tmp_path / "exp_phone_ceiling"), "--device", "cpu", "--num-workers", "0",
                    "--n-boot", "10", "--repeats", "2", "--out", str(out)]) == 0
    chk = pd.read_csv(out / "checks.csv").iloc[0]
    assert chk.test_files_match and chk.test_max_abs_diff < 1e-5          # the run's own photos and scores
    assert chk.photo_cutoff_abs_diff < 1e-7 and chk.photo_counts_match     # its cutoff and patient counts
    pred = pd.read_csv(out / "predictions.csv")
    assert set(pred.part) == {"val", "test"} and set(pred.arm) == {"phone"}
    val = pd.read_csv(run / "predictions_val_phone.csv").set_index("file").p_dr_referable
    rv = pred[pred.part == "val"].set_index("file").p
    assert set(rv.index) == set(val.index) and np.allclose(rv, val.reindex(rv.index), atol=1e-5)
    res = pd.read_csv(out / "cutoff.csv").set_index("rule")
    assert res.loc["photo"].threshold == pytest.approx(saved["thresholds"]["trained"]["dr_referable"])
    assert res.loc["patient"].threshold == pytest.approx(saved["thresholds"]["patient"]["dr_referable"], abs=1e-6)
    assert res.loc["patient_eye_mean"].threshold == pytest.approx(
        saved["thresholds"]["patient_eye_mean"]["dr_referable"], abs=1e-6)
    # the in-run patient rows and the rescoring agree patient for patient, both rules
    for rule in ("patient", "patient_eye_mean"):
        mine = ref[(ref.cutoff == rule) & (ref.rule == "dr_referable")].iloc[0]
        assert [int(mine[k]) for k in ("tp", "fn", "fp", "tn")] == [int(res.loc[rule][k]) for k in ("tp", "fn", "fp", "tn")]
    txt = (out / "cutoff_summary.txt").read_text()
    assert "CHECKS" in txt and "1/1 runs" in txt
    assert ceiling(["--summarize", str(tmp_path / "exp_phone_ceiling")]) == 0
    assert "patient" in (tmp_path / "exp_phone_ceiling" / "summary.txt").read_text()
