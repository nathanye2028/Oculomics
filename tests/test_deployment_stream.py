"""deployment_stream.py: the simulated deployment -- stream orders (every patient once; the
prevalence step where it should be), the label-free drift guard (quiet on one clinic, loud on a
changed one), pseudo-labels and the borderline pick, the per-patient outcomes against
patient_rule's, and the whole stream end to end on a synthetic checkpoint (every arm identical
as shipped, frozen never moves, the audit never trained on, label counts, the summary), and the
released models' cutoffs (held until the audit can judge a release; the shipped device's referral
share; the label-based diagnostics)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import deployment_stream as ds
from patient_rule import patient_scores, refer
from retinareach import ThresholdReference


def _truth(n, prev, rng):
    return pd.Series((rng.random(n) < prev).astype(float), index=[f"p{i}" for i in range(n)])


def test_stream_orders_hold_every_patient_once():
    rng = np.random.default_rng(0)
    truth = _truth(903, 0.227, rng)
    for scen in ds.SCENARIOS:
        chunks = ds.stream_chunks(truth, scen, 100, np.random.default_rng(1))
        flat = np.concatenate(chunks)
        assert len(chunks) == 9 and sorted(flat) == sorted(truth.index)
        assert max(map(len, chunks)) - min(map(len, chunks)) <= 1
    step = ds.stream_chunks(truth, "prevalence_step", 100, np.random.default_rng(2), low_factor=0.5)
    first = truth.reindex(np.concatenate(step[:4])).mean()
    second = truth.reindex(np.concatenate(step[4:])).mean()
    assert abs(first - 0.5 * truth.mean()) < 0.01            # the low half at half the clinic's rate
    assert second > 2.5 * first                                # an outreach camp becomes a diabetic clinic
    # the same seed, the same order
    again = ds.stream_chunks(truth, "prevalence_step", 100, np.random.default_rng(2), low_factor=0.5)
    assert all((a == b).all() for a, b in zip(step, again))
    assert ds.chunk_sizes(10, 4) == [5, 5] and ds.chunk_sizes(3, 100) == [3]
    with pytest.raises(ValueError):
        ds.stream_chunks(truth.iloc[:50], "prevalence_step", 100, rng)
    with pytest.raises(ValueError):
        ds.stream_chunks(truth, "winter", 100, rng)


def _ref(prior=0.2):
    return ThresholdReference(threshold=0.5, target_sens=0.85, prior=prior, platt_a=1.0, platt_b=0.0,
                              anchor_q=0.25, anchor_logit=-2.0, source_spec=0.9)


def _clinic(n_pat, prev, rng, shift=0.0):
    """Reference scores of a clinic: 4 photos per patient, a referable patient's photos high."""
    ref = rng.random(n_pat) < prev
    z = np.repeat(np.where(ref, 2.0, -2.5), 4) + np.repeat(rng.normal(0, 0.7, n_pat), 4) + rng.normal(0, 0.6, 4 * n_pat)
    return 1 / (1 + np.exp(-(z + shift))), np.repeat([f"c{rng.integers(1e9)}_{i}" for i in range(n_pat)], 4)


def test_guard_is_quiet_on_one_clinic_and_alarms_on_a_changed_one():
    rng = np.random.default_rng(3)
    cfg = ds.GuardConfig(z=3.0, psi=0.25, n_boot=100)
    alarms = 0
    for _ in range(20):
        r_pool, p_pool = _clinic(400, 0.2, rng)
        r_new, p_new = _clinic(100, 0.2, rng)
        alarms += ds.guard_check(r_pool, p_pool, r_new, p_new, _ref(), rng, cfg)["alarm"]
    assert alarms <= 2                                           # z = 3: rare false alarms
    r_pool, p_pool = _clinic(400, 0.12, rng)
    r_new, p_new = _clinic(100, 0.45, rng)
    v = ds.guard_check(r_pool, p_pool, r_new, p_new, _ref(), rng, cfg)
    assert v["alarm"] and "prevalence" in v["reasons"] and v["pi_new"] > v["pi_pool"]
    r_new, p_new = _clinic(100, 0.12, rng, shift=2.0)            # same disease rate, every score moved
    v = ds.guard_check(r_pool, p_pool, r_new, p_new, _ref(), rng, cfg)
    assert "scores" in v["reasons"] and v["psi_p"] <= cfg.alpha
    x = rng.random(500)
    assert abs(ds.psi(x, x)) < 1e-9 and ds.psi(x, x ** 4) > 0.25
    # a tiny chunk of the same clinic: PSI is large by chance alone, and the permutation null knows it
    hits = 0
    for _ in range(10):
        r_pool, p_pool = _clinic(20, 0.3, rng)
        r_new, p_new = _clinic(5, 0.3, rng)
        v = ds.guard_check(r_pool, p_pool, r_new, p_new, _ref(), rng, cfg)
        hits += "scores" in v["reasons"]
        assert v["psi"] != v["psi"] or v["psi"] <= cfg.psi or v["psi_p"] == v["psi_p"]
    assert hits <= 1


def test_em_prevalence_tracks_the_clinic():
    """Label shift: scores that are calibrated posteriors at the source prior 0.2; EM recovers
    a clinic's own rate from them (the guard's and em2's estimate)."""
    rng = np.random.default_rng(4)
    pi0, mu = 0.2, 2.5
    for prev in (0.1, 0.35):
        y = rng.random(5000) < prev
        x = rng.normal(np.where(y, mu, 0.0), 1.0)
        z = np.log(pi0 / (1 - pi0)) + mu * x - mu ** 2 / 2          # the posterior's logit at prior pi0
        assert abs(ds.em_prev(1 / (1 + np.exp(-z)), _ref(pi0)) - prev) < 0.02
    assert np.isnan(ds.em_prev(np.array([np.nan]), _ref()))


def test_pseudo_labels_and_their_report():
    p = np.array([0.95, 0.75, 0.5, 0.3, 0.05])
    pl = ds.pseudo_labels(p, 0.5, 1.0)                           # logits 2.9, 1.1, 0, -0.8, -2.9
    assert np.array_equal(np.nan_to_num(pl, nan=-1), [1, 1, -1, -1, 0])
    assert np.isnan(ds.pseudo_labels(p, float("nan"), 1.0)).all()
    rep = ds.pseudo_label_report(pl, np.array([1, 0, 1, 0, 0], dtype=float))
    assert rep["pl_precision"] == 0.5 and rep["pl_npv"] == 1.0 and rep["pl_coverage"] == 0.6
    assert rep["pl_recall_of_referable"] == 0.5


def test_borderline_pick_takes_the_patients_nearest_the_cutoff():
    rng = np.random.default_rng(5)
    score = pd.Series({"a": 0.99, "b": 0.52, "c": 0.45, "d": 0.01, "e": 0.6})
    assert ds.borderline(list(score.index), score, 0.5, 2, rng) == ["b", "c"]
    assert ds.borderline([], score, 0.5, 2, rng) == [] and ds.borderline(["a"], score, 0.5, 0, rng) == []
    assert len(ds.borderline(list(score.index), score, float("nan"), 3, rng)) == 3


def test_rate_cut_and_firth_logit():
    s = np.array([0.1, 0.5, 0.9, 0.3, 0.7, np.nan, 0.2, 0.6, 0.8, 0.4])
    assert ds.rate_cut(s, 0.3) == 0.7 and (s >= 0.7).sum() == 3                 # 3 of the 9 scored patients
    assert ds.rate_cut(s, 0.0) == 0.9 and ds.rate_cut(s, 1.0) == 0.1 and ds.rate_cut(s[:2], 0.5) == 0.5
    assert np.isnan(ds.rate_cut(np.array([np.nan]), 0.5))
    assert ds.rate_cut(np.full(4, 0.3), 0.5) == 0.3                              # ties: the share becomes everyone
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=4000)
        y = (rng.random(4000) < 1 / (1 + np.exp(-(1.5 * x - 0.5)))).astype(float)
        a, b = ds.firth_logit(x, y)
        assert abs(a - 1.5) < 0.15 and abs(b + 0.5) < 0.12, (a, b)
    a, b = ds.firth_logit([-2.0, -1.0, 1.0, 2.0], [0, 0, 1, 1])                 # perfectly separated: finite
    assert 0 < a < 10 and abs(b) < 1
    assert np.isnan(ds.firth_logit([1.0, 2.0], [1, 1])[0])


def test_calibrated_cut_places_the_target_from_a_small_audit_over_every_patient():
    sens = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        lo = np.where(rng.random(800) < 0.3, 1.2, -1.4)                       # patient logit score around a class mean
        score = 1 / (1 + np.exp(-(lo + rng.normal(0, 1.0, 800))))
        y = (lo > 0).astype(float)
        labels = np.full(800, np.nan)
        aud = rng.choice(800, 60, replace=False)
        labels[aud] = y[aud]
        c = ds.calibrated_cut(score, labels, 0.85)
        assert np.isfinite(c)
        sens.append(float((score[y == 1] >= c).mean()))
    assert abs(np.mean(sens) - 0.85) < 0.05 and np.std(sens) < 0.10           # unbiased, and not collapsing
    assert np.isnan(ds.calibrated_cut(np.array([0.1, 0.2, 0.9]), np.array([0, 0, np.nan]), 0.85))      # one class
    assert np.isnan(ds.calibrated_cut(np.array([0.9, 0.8, 0.1, 0.2]), np.array([0.0, 0.0, 1.0, 1.0]), 0.85))  # backwards
    assert np.isfinite(ds.calibrated_cut(np.array([0.2, 0.4, 0.8, 0.9, 0.5]),
                                         np.array([0.0, 0.0, 1.0, 1.0, np.nan]), 0.85))


def _ctx(rows, r_stream, shipped=0.5, min_audit_pos=2, target=0.85):
    import types
    return types.SimpleNamespace(stream=types.SimpleNamespace(rows=rows), r_stream=np.asarray(r_stream, float),
                                 shipped=shipped, target_sens=target, a=types.SimpleNamespace(min_audit_pos=min_audit_pos),
                                 photos_of={str(p): np.flatnonzero((rows["patient"] == p).to_numpy())
                                            for p in rows["patient"].unique()})


def test_a_released_model_keeps_the_shipped_devices_referral_share():
    rng = np.random.default_rng(3)
    n_pat = 60
    y = (rng.random(n_pat) < 0.3).astype(float)
    frozen = np.clip(rng.normal(0.35 + 0.25 * y, 0.2), 0, 1)                   # the shipped model's photo scores
    better = np.clip(rng.normal(0.35 + 0.45 * y, 0.2), 0, 1)                   # a retrained one, better ranking
    rows = pd.DataFrame({"patient": np.repeat([f"p{i}" for i in range(n_pat)], 2),
                         "gradable": np.tile([True, True], n_pat),
                         "truth": np.repeat(y, 2)})
    p_f, p_b = np.repeat(frozen, 2), np.repeat(better, 2)
    p_f[1::2] = p_f[1::2] * 0.5                                                # one photo lower: the patient's max counts
    p_b[1::2] = p_b[1::2] * 0.5
    ctx = _ctx(rows, p_f)
    seen = np.arange(2 * n_pat)
    cut, share = ds.rate_cutoff(ctx, p_b, seen)
    shipped_share = float((np.maximum.reduceat(p_f, np.arange(0, 2 * n_pat, 2)) >= 0.5).mean())
    assert abs(share - shipped_share) < 1e-12
    top = np.maximum.reduceat(p_b, np.arange(0, 2 * n_pat, 2)) >= cut
    assert abs(top.mean() - share) <= 1 / n_pat + 1e-9
    # both cutoffs on the same model's scores: the deployed rule is the shipped device's own at its threshold
    assert ds.rate_cutoff(ctx, p_f, seen)[0] >= 0.5 - 1e-9
    cuts = ds.label_cutoffs(ctx, p_b, [f"p{i}" for i in range(20)], seen)
    assert set(cuts) == set(ds.LABEL_RULES) and cuts["rate"] == cut
    n_pos = int(y[:20].sum())
    assert (np.isfinite(cuts["audit"])) == (n_pos >= 2) and np.isfinite(cuts["calibrated"]) == (0 < n_pos < 20)
    assert ds.audit_classes(ctx, [f"p{i}" for i in range(20)]) == (n_pos, 20 - n_pos)
    # a retrained model's own training patients set no cutoff (a model scores them optimistically)
    graded = [f"p{i}" for i in range(20)]
    assert ds._untrained(ctx, seen, graded).tolist() == [i for i in range(2 * n_pat) if i // 2 >= 20]
    max_f = np.maximum.reduceat(p_f, np.arange(0, 2 * n_pat, 2))[20:]
    assert abs(ds.rate_cutoff(ctx, p_b, seen, graded)[1] - float((max_f >= 0.5).mean())) < 1e-12
    assert set(ds.label_cutoffs(ctx, p_b, graded[:5], seen, graded)) == set(ds.LABEL_RULES)


def test_outcomes_match_patient_rule_and_the_wilson_bound():
    rng = np.random.default_rng(6)
    n = 120
    pats = np.repeat([f"q{i}" for i in range(n)], 4)
    sick = np.repeat(rng.random(n) < 0.25, 4)
    p = 1 / (1 + np.exp(-(np.where(sick, 1.5, -1.5) + rng.normal(0, 1.2, 4 * n))))
    rows = pd.DataFrame({"file": [f"f{i}" for i in range(4 * n)], "patient": pats,
                         "eye": np.tile(["r", "r", "l", "l"], n), "gradable": rng.random(4 * n) > 0.05,
                         "truth": sick.astype(float)})
    o = ds.outcomes(rows, p, 0.6, 0.85)
    ref = refer(patient_scores(rows.assign(p=p), "any"), 0.6, 0, 0)
    assert (o["patient_sens"], o["patient_spec"]) == (ref["sensitivity"], ref["specificity"])
    assert {o[k] for k in ("tp", "fn", "fp", "tn")} == {ref[k] for k in ("tp", "fn", "fp", "tn")}
    assert 0.5 < o["patient_auroc"] <= 1 and 0 <= o["patient_oracle_spec"] <= 1
    c = ds.patient_counts(rows, p, 0.6)
    assert [c[k] for k in ("tp", "fn", "fp", "tn")] == [ref[k] for k in ("tp", "fn", "fp", "tn")]
    assert np.isnan(ds.wilson_upper(0, 0))
    assert ds.wilson_upper(10, 10) == pytest.approx(1.0) and 0.6 < ds.wilson_upper(6, 10) < 0.85
    assert ds.wilson_upper(0, 20) < 0.15


def test_crop_flip_and_fine_tune_on_cpu():
    from test_retinareach import BACKBONE
    from retinareach import RetinaReachNet
    g = torch.Generator().manual_seed(0)
    x = torch.rand(6, 3, 64, 64, generator=g)
    y = ds.random_resized_crop_flip(x, 48, g)
    assert y.shape == (6, 3, 48, 48) and float(y.min()) >= 0 and float(y.max()) <= 1
    torch.manual_seed(0)
    net = RetinaReachNet(["dr_referable", "edema"], [], backbone=BACKBONE, pretrained=False, probe_size=64).eval()
    bank = ds.Bank(torch.randn(12, 3, 64, 64), pd.DataFrame({"truth": [0.0, 1.0] * 6}))
    cfg = ds.FTConfig(batch=4, share=0.5, epochs=1, min_steps=2, max_steps=3, amp=False)
    m, steps = ds.finetune(net, 0, bank, range(6), [0, 1, 0, 1, 0, 1], bank, np.array([0.0, 1.0] * 6), cfg,
                           torch.device("cpu"), seed=1)
    assert steps == 3 and m is not net and not m.training
    moved = any(not torch.equal(a, b) for a, b in zip(m.state_dict().values(), net.state_dict().values()))
    assert moved                                                  # the copy trained, the checkpoint did not
    assert ds.finetune(net, 0, bank, [], [], None, None, cfg, torch.device("cpu"), 1) == (net, 0)
    assert ds.ft_steps(0, cfg, 2) == 0 and ds.ft_steps(1000, cfg, 2) == 3


def test_the_whole_stream_end_to_end(tmp_path):
    from test_retinareach import BACKBONE, _make_brset, _make_mbrset
    from train_retinareach import main as retinareach
    rng = np.random.default_rng(7)
    _make_brset(tmp_path / "brset", 40, rng)
    _make_mbrset(tmp_path / "mbrset", 72, rng)
    rr, ck = tmp_path / "rr", tmp_path / "ck_rr" / "seed0.pt"
    assert retinareach(["--source-root", str(tmp_path / "brset"), "--target-root", str(tmp_path / "mbrset"),
                        "--probe-targets", "hypertension", "--backbone", BACKBONE, "--no-pretrained",
                        "--image-size", "64", "--epochs", "1", "--batch-size", "8", "--num-workers", "0",
                        "--device", "cpu", "--n-boot", "10", "--calib-batch", "4", "--calib-sizes", "4",
                        "--calib-repeats", "1", "--prior-strengths", "0", "--min-probe-pos", "2",
                        "--envelope-repeats", "2", "--demo-n", "8", "--n-shuffle", "2", "--ablation-frac", "0",
                        "--cv-repeats", "1", "--min-test-pos-patients", "2",
                        "--out", str(rr), "--ckpt", str(ck)]) == 0
    out = tmp_path / "stream" / "seed0"
    small = ["--chunk-patients", "10", "--k-audit", "4", "--k-train", "2", "--min-audit-pos", "3", "--gate-margin", "1",
             "--ft-batch", "4", "--ft-min-steps", "2", "--ft-max-steps", "2", "--guard-boot", "20",
             "--replay-n", "16", "--batch-size", "16", "--load-batch", "8", "--num-workers", "0", "--device", "cpu"]
    assert ds.main(["--ckpt", str(ck), "--split-file", str(rr / "split_handheld.csv"),
                    "--reference", f"self={ck}", "--reference", "gone=nowhere.pt", *small, "--out", str(out)]) == 0
    curve, preq, ev = (pd.read_csv(out / f) for f in ("curve.csv", "prequential.csv", "events.csv"))
    meta = json.loads((out / "run.json").read_text())
    assert set(curve["arm"]) == set(ds.ARMS) and set(curve["scenario"]) == set(ds.SCENARIOS)
    n_chunks = len(meta["chunks"][0]["patients"])
    assert n_chunks >= 2 and sum(meta["chunks"][0]["patients"]) == meta["n"]["stream_patients"]
    dep = curve[curve["rule"] == "deployed"]
    # as shipped, every arm is the same device
    c0 = dep[dep["chunk"] == 0].groupby("scenario")
    assert (c0["patient_oracle_spec"].nunique() == 1).all() and (c0["threshold"].nunique() == 1).all()
    assert np.allclose(dep[dep["chunk"] == 0]["threshold"], meta["shipped_threshold"])
    # frozen never changes; adabn keeps the shipped threshold; the em2 arms re-set it
    fz = dep[dep["arm"] == "frozen"]
    assert fz["version"].max() == 0 and fz["threshold"].nunique() == 1 and fz["patient_auroc"].nunique() == 1
    assert np.allclose(dep[dep["arm"] == "adabn"]["threshold"], meta["shipped_threshold"])
    later = dep[(dep["chunk"] > 0) & (dep["arm"] == "shallow_em2")]
    assert set(later["rule_used"]) == {"em2"} and (later["version"] > 0).all()
    # label budget: the audit and the training patients, chunk by chunk; label-free arms grade nobody
    lab = dep[dep["arm"].isin(ds.LABELLED)]
    last = lab[lab["chunk"] == n_chunks]
    assert (last["labels_audit"] <= 4 * n_chunks).all() and (last["labels_train"] <= 2 * n_chunks).all()
    assert (last["labels_total"] > 0).all()
    assert (dep[~dep["arm"].isin(ds.LABELLED)]["labels_total"] == 0).all()
    gate = ev[ev["event"] == "gate"]
    assert len(gate) == 2 * len(ds.SCENARIOS) * n_chunks and set(gate["rule"]) <= {"shipped", "rate"}
    # releases are held until the audit holds --min-audit-pos referable patients; until the first
    # release the arm is the shipped device, afterwards its cutoff is the shipped device's referral share
    assert not gate.loc[gate["held"].astype(str) == "True", "accepted"].astype(str).eq("True").any()
    assert (gate.loc[gate["accepted"].astype(str) == "True", "audit_referable"] >= 3).all()
    assert (gate["released"].astype(str) == "True").any() and (gate["held"].astype(str) == "True").any()
    first_release = gate[gate["released"].astype(str) == "True"].groupby(["scenario", "arm"])["chunk"].min().to_dict()
    lab_dep = dep[dep["arm"].isin(ds.LABELLED) & (dep["chunk"] > 0)]
    for (scen, arm, t), r in lab_dep.groupby(["scenario", "arm", "chunk"]):
        released = first_release.get((scen, arm), 10 ** 9) <= t
        assert set(r["rule_used"]) == ({"rate"} if released else {"shipped"}), (scen, arm, t)
        if not released:
            assert np.allclose(r["threshold"], meta["shipped_threshold"])
    # every labelled arm's other cutoffs are logged on the current model (rate always, the
    # audit's two when it can set one) and the rate rule is what a released arm deploys
    lab_rows = curve[curve["arm"].isin(ds.LABELLED) & (curve["chunk"] > 0)]
    assert {"rate"} <= set(lab_rows["rule"]) <= set(ds.LABEL_RULES) | {"deployed", "shipped", "em2"}
    rate_dep = lab_rows[lab_rows["rule"].isin(["deployed", "rate"])]
    for k, r in rate_dep.groupby(["scenario", "arm", "chunk"]):
        if first_release.get((k[0], k[1]), 10 ** 9) <= k[2]:
            assert np.allclose(*r.set_index("rule")["threshold"].reindex(["deployed", "rate"]).to_numpy())
    assert (ev[ev["event"] == "pseudo_labels"]["pl_photos"] > 0).all()
    guard = ev[ev["arm"] == "shallow_em2_guard"]
    assert guard.groupby("scenario")["action"].first().eq("first").all()
    assert set(guard["action"]) <= {"first", "accept", "hold", "rebaseline"}
    # prequential: every stream patient decided exactly once per arm
    per_arm = preq.groupby(["scenario", "arm"])["patients"].sum()
    assert (per_arm == meta["n"]["stream_patients"]).all()
    refs = pd.read_csv(out / "references.csv")
    assert set(refs["reference"]) == {"self"} and set(refs["rule"]) == {"photo"}
    txt = (out / "stream_summary.txt").read_text()
    for s in ("scenario: stationary", "scenario: prevalence_step", "change with use", "paired at the last chunk",
              "prequential", "audit monitor", "drift guard", "release gate", "references"):
        assert s in txt, s
    # the summary again from the files (a parent of seed*/), as on the box
    assert ds.main(["--summarize", str(tmp_path / "stream")]) == 0
    assert (tmp_path / "stream" / "stream_summary.txt").read_text().startswith("DEPLOYMENT STREAM")
    with pytest.raises(SystemExit):
        ds.main(["--ckpt", str(ck), "--stream-part", "test", "--eval-part", "test"])

    # the other cutoff rules, deployed instead of the referral share (EXTRA="--cutoff ..." on the box)
    out3 = tmp_path / "stream_cal" / "seed0"
    assert ds.main(["--ckpt", str(ck), "--split-file", str(rr / "split_handheld.csv"), "--cutoff", "calibrated",
                    "--arms", "frozen", "label_random", "--scenarios", "stationary", "--no-replay", *small,
                    "--out", str(out3)]) == 0
    g3 = pd.read_csv(out3 / "events.csv")
    g3 = g3[g3["event"] == "gate"]
    assert set(g3["rule"]) <= {"shipped", "calibrated", "rate"} and (g3["accepted"].astype(str) == "True").any()
    meta3 = json.loads((out3 / "run.json").read_text())
    assert meta3["args"]["cutoff"] == "calibrated"

    # a lockbox drawn from the stream's patients: never touched, and a held-out split holding one is refused
    split = pd.read_csv(rr / "split_handheld.csv", dtype={"patient": str})
    train_pats = sorted(split.loc[split["split"] == "train", "patient"].unique())
    lock = split.assign(split=np.where(split["patient"].isin(train_pats[:6]), "test",
                                       np.where(split["split"] == "test", "train", split["split"])))
    lock.to_csv(tmp_path / "lockbox.csv", index=False)
    out2 = tmp_path / "stream_lock" / "seed0"
    import hashlib
    sha = hashlib.sha256((tmp_path / "lockbox.csv").read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="SHA-256"):                                  # a stale or rebuilt file
        ds.main(["--ckpt", str(ck), "--exclude-split-file", str(tmp_path / "lockbox.csv"),
                 "--exclude-sha256", "0" * 64, "--arms", "frozen", *small, "--out", str(tmp_path / "y")])
    assert ds.main(["--ckpt", str(ck), "--split-file", str(rr / "split_handheld.csv"), "--exclude-split-file",
                    str(tmp_path / "lockbox.csv"), "--exclude-sha256", sha.upper(), "--arms", "frozen", "shallow_em2",
                    "--scenarios", "stationary", *small, "--out", str(out2)]) == 0
    meta2 = json.loads((out2 / "run.json").read_text())
    assert meta2["n"]["stream_patients"] == meta["n"]["stream_patients"] - 6
    assert meta2["excluded"]["stream_patients_dropped"] == 6 and meta2["excluded"]["sha256"] == sha
    seen = set(pd.read_csv(out2 / "prequential.csv")["patients"])                      # chunk sizes only
    assert sum(meta2["chunks"][0]["patients"]) == meta2["n"]["stream_patients"] and seen
    lock_bad = split.assign(split=np.where(split["split"] == "test", "test", "train"))  # its test = our held-out
    lock_bad.to_csv(tmp_path / "lockbox_bad.csv", index=False)
    with pytest.raises(SystemExit, match="would read them"):
        ds.main(["--ckpt", str(ck), "--split-file", str(rr / "split_handheld.csv"), "--exclude-split-file",
                 str(tmp_path / "lockbox_bad.csv"), "--arms", "frozen", *small, "--out", str(tmp_path / "x")])


def test_plot_writes_one_figure_per_scenario(tmp_path):
    pytest.importorskip("matplotlib")
    rows = []
    for scen in ds.SCENARIOS:
        for arm in ds.ARMS:
            for t in range(4):
                rows.append({"scenario": scen, "arm": arm, "chunk": t, "rule": "deployed", "patients_seen": 100 * t,
                             "patient_sens": 0.8 + 0.01 * t, "patient_spec": 0.7 + 0.02 * t,
                             "patient_oracle_spec": 0.78 + 0.01 * t})
    refs = pd.DataFrame([{"reference": "mixed", "rule": "patient", "patient_sens": 0.83, "patient_spec": 0.89,
                          "patient_oracle_spec": 0.89}])
    paths = ds.plot(pd.DataFrame(rows), refs, str(tmp_path), 0.85, 0.825)
    assert len(paths) == 2 and all((tmp_path / p.split("/")[-1]).stat().st_size > 10_000 for p in paths)
