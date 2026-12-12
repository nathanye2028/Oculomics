"""external_once.py: the once-only Messidor-2 look, on a synthetic set with a fake scorer.

Checks the order the plan requires (manifest verified, ledger opened, predictions hashed,
only then labels read), the once-only refusal, the retry after a crash, tamper refusal,
the label-free scoring table, the pairing formats, the truths and the verdict arithmetic.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import external_once as eo  # noqa: E402

RUNS = [(k, s) for k in range(2) for s in range(2)]          # 4 runs stand in for 25


# --------------------------------------------------------------------------- #
# A synthetic Messidor: 40 exams x 2 photos; Original PNGs and Extension JPGs
# --------------------------------------------------------------------------- #
def _exam_photos(i):
    if i < 24:
        return [f"20051020_{i:05d}_0100_PP.png", f"20051020_{i:05d}_0200_PP.png"]
    return [f"IM{2 * i:06d}.JPG", f"IM{2 * i + 1:06d}.JPG"]


def _truth(i):
    """(icdr per photo, dme per photo, gradable per photo) for exam i."""
    if i == 0:
        return (2, 0), (0, 0), (0, 0)            # no gradable photo: a retake
    if i % 5 == 0:
        return (1, 0), (1, 0), (1, 1)            # DME only: IDx-positive, DR-negative
    if i % 3 == 0:
        return (3, 0), (0, 0), (1, 1)            # referable DR
    return (0, 0), (0, 0), (1, 1)


def _val(seed=0):
    """Validation scores per run: rule A truth DR, rule B truth DR-or-edema (sorted patients)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, s in RUNS:
        entry = {"run": f"exp_cv_mixed/fold{k}/seed{s}"}
        for rule in ("A", "B"):
            y = (np.arange(60) % 4 == 0).astype(int)
            sc = np.clip(0.3 + 0.5 * y + rng.normal(0, 0.15, 60), 0, 1)
            entry[rule] = (y, sc, np.array([f"v{j:03d}" for j in range(60)]))
        out[(k, s)] = entry
    return out


VAL = _val()


def val_loader(a):
    return VAL, [a.cv_predictions]


class FakeScorer:
    """p_dr high for referable photos, p_edema high for DME photos (it peeks at the synthetic
    truth through the file name, which a real model cannot: fine for testing the plumbing)."""
    def __init__(self, fail=False):
        self.fail, self.scored = fail, 0

    def check(self):
        return 0.0

    def decode(self, df, images_dir, n=8):
        return True

    def score(self, df, images_dir):
        if self.fail:
            raise RuntimeError("GPU fell over")
        rows = []
        for k, s in RUNS:
            for f, p in zip(df["file"], df["patient"]):
                i = int(p[4:])
                j = _exam_photos(i).index(f)
                icdr, dme, _ = _truth(i)
                rows.append({"file": f, "patient": p, "fold": k, "seed": s,
                             "p_dr_referable": 0.9 if icdr[j] >= 2 else 0.1 + 0.01 * k,
                             "p_edema": 0.95 if dme[j] == 1 else 0.05})
        self.scored += 1
        return pd.DataFrame(rows)


@pytest.fixture
def world(tmp_path):
    img = tmp_path / "images"
    img.mkdir()
    pair, lab = [], []
    for i in range(40):
        icdr, dme, grad = _truth(i)
        for j, f in enumerate(_exam_photos(i)):
            if not (i == 39 and j == 1):                              # one listed photo missing on disk
                (img / f).write_bytes(f"pixels {f}".encode())
            pair.append({"Exam": f"exam{i:03d}", "Image": f})
            lab.append({"id_code": f, "diagnosis": icdr[j], "adjudicated_dme": dme[j], "adjudicated_gradable": grad[j]})
    pd.DataFrame(pair).to_csv(tmp_path / "pairing.csv", index=False)
    pd.DataFrame(lab).to_csv(tmp_path / "messidor_data.csv", index=False)
    ck = tmp_path / "ck_cv_mixed"
    for k, s in RUNS:
        (ck / f"fold{k}").mkdir(parents=True, exist_ok=True)
        (ck / f"fold{k}" / f"seed{s}.pt").write_bytes(f"weights {k} {s}".encode())
    cuts = []
    for (k, s), e in VAL.items():
        for rule in ("A", "B"):
            for t in (0.85, 0.875):
                y, sc, _ = e[rule]
                cuts.append({"run": e["run"], "fold": k, "seed": s, "rule": rule, "target": t,
                             "cutoff": eo.cutoff_from(y, sc, t), "val_patients": 60, "val_positives": 15})
    cuts = pd.DataFrame(cuts)
    cuts.to_csv(tmp_path / "cutoffs_all.csv", index=False)
    cuts[(cuts["rule"] == "A") & np.isclose(cuts["target"], 0.85)].to_csv(tmp_path / "external_cutoffs.csv", index=False)
    (tmp_path / "predictions_cv.csv").write_text("run,part\n")
    a = argparse.Namespace(images=str(img), pairing=str(tmp_path / "pairing.csv"),
                           labels=str(tmp_path / "messidor_data.csv"), checkpoints=str(ck / "fold*" / "seed*.pt"),
                           cutoffs=str(tmp_path / "external_cutoffs.csv"), cutoffs_all=str(tmp_path / "cutoffs_all.csv"),
                           cv_predictions=str(tmp_path / "predictions_cv.csv"), runs=str(tmp_path),
                           mbrset_root=None, mbrset_labels="unused.csv", out=str(tmp_path / "manifest.json"))
    return tmp_path, a


def make_manifest(a):
    m = eo.build_manifest(a, val_loader)
    with open(a.out, "w") as f:
        json.dump(m, f, indent=2, sort_keys=True)
    return eo.sha256(a.out)


def look_args(tmp_path, a, sha, **kw):
    d = dict(manifest=a.out, manifest_sha256=sha, out=str(tmp_path / "once"), ledger=str(tmp_path / "ledger.json"),
             device="cpu", batch_size=8, num_workers=0, n_boot=50, preflight=False)
    d.update(kw)
    return argparse.Namespace(**d)


def ledger(tmp_path):
    with open(tmp_path / "ledger.json") as f:
        return json.load(f)["looks"]


# --------------------------------------------------------------------------- #
def test_pairing_long_wide_and_no_exam_column(tmp_path):
    long = tmp_path / "long.csv"
    pd.DataFrame({"exam": ["e1", "e1", "e2"], "image": ["a.png", "b.png", "c.jpg"]}).to_csv(long, index=False)
    p = eo.read_pairing(str(long))
    assert list(p["exam"]) == ["e1", "e1", "e2"] and set(p["listed"]) == {"a.png", "b.png", "c.jpg"}
    wide = tmp_path / "wide.csv"
    wide.write_text("Exam;Left;Right\ne1;a.png;b.png\ne2;c.jpg;\n")
    p = eo.read_pairing(str(wide))
    assert p.groupby("exam").size().to_dict() == {"e1": 2, "e2": 1}
    anon = tmp_path / "anon.csv"
    anon.write_text("left,right\na.png,b.png\nc.jpg,d.jpg\n")
    assert eo.read_pairing(str(anon))["exam"].nunique() == 2
    dup = tmp_path / "dup.csv"
    dup.write_text("exam,image\ne1,a.png\ne2,A.PNG\n")
    with pytest.raises(SystemExit, match="twice"):
        eo.read_pairing(str(dup))


def test_scoring_table_is_label_free_and_matches_by_name(world):
    tmp_path, a = world
    pairing = eo.read_pairing(a.pairing)
    df, missing = eo.scoring_table(pairing, a.images)
    assert missing == [_exam_photos(39)[1]]
    assert len(df) == 79 and df["patient"].nunique() == 40
    for col in ("final_icdr", "final_edema", "final_quality"):
        assert df[col].isna().all()                             # nothing about labels reaches the scorer
    assert df["subset"].value_counts().to_dict() == {"original": 48, "extension": 31}
    # a sheet that names the originals' .tif still finds the .png on disk
    pairing2 = pairing.assign(listed=pairing["listed"].str.replace(".png", ".tif", regex=False))
    assert len(eo.scoring_table(pairing2, a.images)[0]) == 79


def test_truths_retakes_and_rules():
    photos = pd.DataFrame({"patient": ["p1", "p1", "p2", "p2", "p3", "p3"],
                           "gradable": [True, True, True, True, False, False],
                           "icdr": [0, 1, 3, 0, 4, 4], "dme": [1, 0, 0, 0, 0, 0]})
    per = eo.patient_truths(photos)
    assert per.loc["p1", "dr"] == 0 and per.loc["p1", "idx"] == 1      # DME only
    assert per.loc["p2", "dr"] == 1 and per.loc["p2", "idx"] == 1
    assert not per.loc["p3", "gradable"] and np.isnan(per.loc["p3", "dr"])   # retake: grades of ungradable photos ignored


def test_manifest_then_look_then_refused(world):
    tmp_path, a = world
    sha = make_manifest(a)
    m = json.load(open(a.out))
    assert m["cutoffs"]["reproduced_max_abs_diff"] == 0.0 and len(m["checkpoints"]) == 4
    assert m["images"]["missing"] == [_exam_photos(39)[1]] and "external_once.py" in m["code"]["files"]
    assert eo.cmd_look(look_args(tmp_path, a, sha), FakeScorer, val_loader) == 0
    look = ledger(tmp_path)[0]
    assert look["completed_utc"] and look["predictions_sha256"] == eo.sha256(tmp_path / "once" / "predictions.csv")
    pred = pd.read_csv(tmp_path / "once" / "predictions.csv")
    assert set(pred.columns) == {"file", "patient", "fold", "seed", "p_dr_referable", "p_edema"}   # no label in it
    v = json.load(open(tmp_path / "once" / "verdict.json"))
    assert v["retakes"] == 1 and v["patients"] == 40 and v["runs"] == 4
    # the fake scorer separates perfectly on photos: rule A refers every DR patient and no DME-only one
    ep2, ep1 = v["verdict"]["2 IDx-DR definition (DR or DME)"], v["verdict"]["1 referable DR"]
    assert ep1["sensitivity"] == 1.0 and ep1["specificity"] == 1.0 and ep1["pass"]
    n_dme_only = sum(1 for i in range(1, 40) if i % 5 == 0)
    n_dr = sum(1 for i in range(1, 40) if i % 5 and i % 3 == 0)
    assert ep2["sensitivity"] == pytest.approx(n_dr / (n_dr + n_dme_only)) and not ep2["pass"]
    rb = [r for r in v["rows"] if r["rule"] == "B" and r["patients_set"] == "all" and r["endpoint"].startswith("2")][0]
    assert rb["sensitivity"] == 1.0                                 # rule B sees the edema head
    assert {r["patients_set"] for r in v["rows"]} == {"all", "original", "extension"}
    assert "sens_lo" in v["rows"][0]
    with pytest.raises(SystemExit, match="already scored"):
        eo.cmd_look(look_args(tmp_path, a, sha, out=str(tmp_path / "again")), FakeScorer, val_loader)


def test_predictions_hashed_before_labels_are_read(world, monkeypatch):
    tmp_path, a = world
    sha = make_manifest(a)
    real = eo.read_labels
    seen = {}

    def guarded(path, files):
        look = ledger(tmp_path)[-1]
        seen["hashed"] = "predictions_sha256" in look and not look.get("completed_utc")
        return real(path, files)
    monkeypatch.setattr(eo, "read_labels", guarded)
    assert eo.cmd_look(look_args(tmp_path, a, sha), FakeScorer, val_loader) == 0
    assert seen == {"hashed": True}


def test_crash_leaves_an_open_look_that_may_be_retried(world):
    tmp_path, a = world
    sha = make_manifest(a)
    with pytest.raises(RuntimeError):
        eo.cmd_look(look_args(tmp_path, a, sha), lambda: FakeScorer(fail=True), val_loader)
    looks = ledger(tmp_path)
    assert len(looks) == 1 and not looks[0].get("completed_utc") and "predictions_sha256" not in looks[0]
    assert eo.cmd_look(look_args(tmp_path, a, sha), FakeScorer, val_loader) == 0
    looks = ledger(tmp_path)
    assert len(looks) == 2 and looks[1]["attempt"] == 2 and looks[1]["completed_utc"]


@pytest.mark.parametrize("what", ["cutoffs", "image", "labels", "manifest_sha"])
def test_any_change_refuses_before_the_ledger(world, what):
    tmp_path, a = world
    sha = make_manifest(a)
    if what == "cutoffs":                       # bytes change, every registered cutoff still reproduces
        c = pd.read_csv(a.cutoffs_all)
        c = pd.concat([c, c.head(1).assign(rule="C")])
        c.to_csv(a.cutoffs_all, index=False)
    elif what == "image":
        (tmp_path / "images" / _exam_photos(3)[0]).write_bytes(b"other pixels")
    elif what == "labels":
        with open(a.labels, "a") as f:
            f.write("\n")
    else:
        sha = "0" * 64
    with pytest.raises(SystemExit, match="refused"):
        eo.cmd_look(look_args(tmp_path, a, sha), FakeScorer, val_loader)
    assert not os.path.exists(tmp_path / "ledger.json")            # nothing opened


def test_frozen_cutoffs_must_be_reproduced(world):
    tmp_path, a = world
    c = pd.read_csv(a.cutoffs)
    c.loc[2, "cutoff"] += 0.01
    c.to_csv(a.cutoffs, index=False)
    with pytest.raises(SystemExit, match="not reproduced"):
        eo.build_manifest(a, val_loader)


def test_preflight_scores_nothing(world):
    tmp_path, a = world
    sha = make_manifest(a)
    s = FakeScorer()
    assert eo.cmd_look(look_args(tmp_path, a, sha, preflight=True), lambda: s, val_loader) == 0
    assert s.scored == 0 and not os.path.exists(tmp_path / "ledger.json")


def test_counts(world, capsys):
    tmp_path, a = world
    assert eo.cmd_counts(a) == 0
    out = capsys.readouterr().out
    assert "exams 40, photos listed 80, on disk 79" in out and "retakes 1" in out
