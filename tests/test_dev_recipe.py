"""The development recipe's two trainer options (REPORT §10.17): eye-level training labels
(``--eye-labels``) and the epoch picked by per-patient eye-mean AUROC (``--select
patient_eye_mean``). MobileNetV4-Medium at 512 px needs no code: --backbone / --image-size."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from test_retinareach import BACKBONE, _fundus, _make_brset


class _DS:
    """What eye_level_labels reads from a MultiTargetDataset."""

    def __init__(self, df, y, targets):
        self.df, self._rr_targets = df, list(targets)
        self.labels = torch.as_tensor(np.asarray(y, dtype=float), dtype=torch.float32)

    def label_array(self):
        return self.labels.numpy().copy()


def test_every_graded_photo_takes_its_eyes_label_and_ungraded_photos_stay_unlabelled():
    from train_phone_ceiling import eye_level_labels
    nan = np.nan
    df = pd.DataFrame({
        "patient":    [1, 1, 1, 1, 2, 2, 3, 3, 4],
        "laterality": ["right", "right", "left", "left", "right", "right", "right", "right", None],
        "file":       [f"f{i}.jpg" for i in range(9)]})
    #                 1R: one referable, one not   1L: clean   2R: graded + ungraded   3R: none graded   4: no eye
    ref =   [1, 0, 0, 0, 1, nan, nan, nan, 0]
    edema = [0, 1, 0, 0, 0, nan, nan, nan, 1]
    ds = _DS(df, np.column_stack([ref, edema]), ["dr_referable", "edema"])
    changed = eye_level_labels(ds)
    y = ds.label_array()
    assert list(y[:, 0][:4]) == [1, 1, 0, 0]                 # the referable eye's other photo; not the other eye
    assert y[4, 0] == 1 and np.isnan(y[5, 0])                 # an ungraded photo is never taught to look referable
    assert np.isnan(y[6:8, 0]).all() and y[8, 0] == 0         # nothing graded: nothing to give; no laterality: own eye
    assert list(y[:, 1][:4]) == [1, 1, 0, 0] and y[8, 1] == 1  # each target on its own
    assert changed == {"dr_referable": 1, "edema": 1}
    assert ds.labels.dtype == torch.float32


def test_patient_eye_mean_auroc_scores_the_pre_registered_rule():
    from sklearn.metrics import roc_auc_score
    from train_phone_ceiling import patient_eye_mean_auroc
    df = pd.DataFrame({"patient": [1, 1, 1, 1, 2, 2, 3, 3, 4, 4],
                       "laterality": ["right", "right", "left", "left"] + ["right", "left"] * 3,
                       "file": [f"f{i}.jpg" for i in range(10)],
                       "final_quality": ["yes"] * 9 + ["no"]})
    y = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=float)
    p = np.array([.9, .1, .3, .3, .6, .2, .4, .45, .2, .99])  # patient 4's high photo is ungradable
    # eye means: 1 -> max(.5, .3) = .5; 2 -> .6; 3 -> .45; 4 -> .2 (its gradable photo only)
    want = roc_auc_score([1, 0, 1, 0], [0.5, 0.6, 0.45, 0.2])
    assert patient_eye_mean_auroc(df, y, p) == pytest.approx(want)
    assert np.isnan(patient_eye_mean_auroc(df, np.zeros(10), p))       # one class: undefined


def _make_mbrset4(root, n_pat, rng):
    """mBRSET's layout: four photos per patient, two per eye. Every third patient has
    referable DR in the right eye; for half of them the second right-eye photo shows no
    lesion and is graded 0 (the single-photo eyes of REPORT §10.16)."""
    (root / "images").mkdir(parents=True)
    rows = []
    for pid in range(n_pat):
        ref, single = pid % 3 == 0, pid % 6 == 0
        for k in (1, 2, 3, 4):
            eye = "right" if k <= 2 else "left"
            lesion = ref and eye == "right" and not (single and k == 2)
            f = f"{pid}.{k}.jpg"
            _fundus(root / "images" / f, lesion, (0.8, 1.1, 1.3), False, rng)
            rows.append({"patient": pid, "age": 50 + pid % 20, "sex": pid % 2, "dm_time": pid % 15,
                         "file": f, "laterality": eye, "final_artifacts": "no",
                         "final_quality": "no" if (pid % 7 == 3 and k == 4) else "yes",
                         "final_icdr": (np.nan if (pid % 7 == 3 and k == 4) else 2 if lesion else 0),
                         "final_edema": "no"})
    pd.DataFrame(rows).to_csv(root / "labels_mbrset.csv", index=False)
    return pd.DataFrame(rows)


def test_dev_recipe_trains_on_eye_labels_and_picks_the_epoch_per_patient(tmp_path, capsys):
    from train_phone_ceiling import main as ceiling
    rng = np.random.default_rng(11)
    table = _make_mbrset4(tmp_path / "mbrset", 48, rng)
    _make_brset(tmp_path / "brset", 30, rng)
    out, ck = tmp_path / "dev" / "seed0", tmp_path / "ck" / "seed0.pt"
    assert ceiling(["--root", str(tmp_path / "mbrset"), "--mix-root", str(tmp_path / "brset"),
                    "--eye-labels", "--select", "patient_eye_mean",
                    "--backbone", BACKBONE, "--no-pretrained", "--image-size", "64", "--epochs", "2",
                    "--batch-size", "8", "--num-workers", "0", "--device", "cpu", "--n-boot", "10",
                    "--ema-decay", "0", "--out", str(out), "--ckpt", str(ck)]) == 0
    log = capsys.readouterr().out
    assert "val patient eye-mean AUROC=" in log and "val mean AUROC" not in log
    res = json.loads((out / "results.json").read_text())
    assert res["selection"] == "patient_eye_mean" and res["best_val_mean_auroc"] is None
    assert 0.0 <= res["best_val_score"] <= 1.0
    # exactly the single-photo eyes' graded-0 photos in the phone TRAINING split changed
    split = pd.read_csv(out / "split_handheld.csv")
    train = set(split.loc[split["split"] == "train", "file"])
    single = {f"{p}.2.jpg" for p in table["patient"].unique() if p % 6 == 0}
    assert res["eye_label_changes"]["phone"]["dr_referable"] == len(single & train) > 0
    assert res["eye_label_changes"]["tabletop"]["dr_referable"] == 0     # BRSET: one photo per eye here
    saved = torch.load(ck, map_location="cpu", weights_only=False)
    assert saved["selection"] == "patient_eye_mean" and saved["eye_label_changes"] == res["eye_label_changes"]
    # the validation and test photos keep their own grades: the patient's truth is unchanged
    val = pd.read_csv(out / "predictions_val_mixed.csv")
    assert len(val) == (split["split"] == "val").sum()


def test_the_default_recipe_is_unchanged(tmp_path, capsys):
    from train_phone_ceiling import main as ceiling
    rng = np.random.default_rng(12)
    _make_mbrset4(tmp_path / "mbrset", 30, rng)
    out = tmp_path / "base" / "seed0"
    assert ceiling(["--root", str(tmp_path / "mbrset"), "--backbone", BACKBONE, "--no-pretrained",
                    "--image-size", "64", "--epochs", "1", "--batch-size", "8", "--num-workers", "0",
                    "--device", "cpu", "--n-boot", "10", "--out", str(out),
                    "--ckpt", str(tmp_path / "ck.pt")]) == 0
    assert "val mean AUROC=" in capsys.readouterr().out
    res = json.loads((out / "results.json").read_text())
    assert res["selection"] == "photo" and res["eye_label_changes"] is None
    assert res["best_val_mean_auroc"] == res["best_val_score"]
