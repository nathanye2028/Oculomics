#!/usr/bin/env python3
"""
camera_atlas.py
===============
The frozen cross-validation models (REPORT 10.19: arm ``mixed``, MobileNetV4-Medium at
512 px, 25 runs) on cameras they never trained on. Development evidence only: no
pre-registered bar is judged here, and Messidor-2 (the once-only external test, REPORT
10.20) is refused.

    # GPU: every checkpoint on every photo of one dataset, one decode per photo
    python camera_atlas.py score --dataset brset_nikon --checkpoints 'ck_cv_mixed/fold*/seed*.pt' \\
        --out exp_atlas/brset_nikon
    # CPU: the atlas over every scored dataset plus the two cameras the runs already scored
    python camera_atlas.py analyze --atlas exp_atlas --cv-predictions exp_cv/predictions.csv \\
        --runs exp_cv_mixed --out exp_atlas/atlas

What ``score`` checks before it scores anything: the first fold's runs re-score
``--check-photos`` of their own mBRSET test photos and must match the scores each run saved
(``predictions_mixed.csv``) to 1e-5, so the atlas reads the models exactly as the
cross-validation did.

What ``analyze`` reports, per dataset (mean over runs, with the range):
* AUROC of the per-patient score (eye-mean, worse eye; one-photo patients where a dataset
  has no patient ids). Ranking, no cutoff.
* Sensitivity and specificity at each run's shipped cutoffs (Weibull position for
  validation sensitivity 0.85 and 0.875 on its mBRSET phone validation patients), the
  same cutoffs as REPORT 10.19.
* Oracle specificity: specificity at the highest cutoff that reaches sensitivity 0.85 on
  the dataset itself (what a perfectly re-set cutoff would give; ranking quality at the
  operating point).
* Label-free re-thresholding on the dataset's own unlabelled scores
  (``retinareach.label_free_threshold``: ``em`` and ``rate``, Platt reference fit on the
  run's phone validation patients), and the prevalence EM estimated against the truth.
* Score shift: the median logit of referable and non-referable patients.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ONCE_ONLY = ("messidor2", "messidor")
TARGETS = (0.85, 0.875)
DATASETS = ("brset_nikon", "ddr", "aptos")


# --------------------------------------------------------------------------- #
# Dataset tables in the project's schema (file, patient, laterality, final_icdr,
# final_edema, final_quality) and their image folders
# --------------------------------------------------------------------------- #
def _schema(files, icdr, edema=None, quality=None, patient=None, laterality=None) -> pd.DataFrame:
    files = pd.Series(files, dtype=str).str.strip().to_numpy()
    n = len(files)
    icdr = pd.to_numeric(pd.Series(icdr), errors="coerce").to_numpy(dtype=float)
    icdr = np.where(np.isin(icdr, [0, 1, 2, 3, 4]), icdr, np.nan)
    return pd.DataFrame({
        "file": files,
        "patient": files if patient is None else pd.Series(patient).astype(str).to_numpy(),
        "laterality": np.full(n, np.nan) if laterality is None else np.asarray(laterality),
        "final_icdr": icdr,
        "final_edema": np.full(n, np.nan) if edema is None else np.asarray(edema),
        "final_quality": np.full(n, np.nan) if quality is None else np.asarray(quality)})


def table_for(dataset: str, root: str) -> Tuple[pd.DataFrame, str]:
    """(table, images_dir) for one atlas dataset."""
    if dataset.lower() in ONCE_ONLY:
        raise SystemExit("[fatal] Messidor-2 is the once-only external test (REPORT 10.20); "
                         "the atlas never scores it")
    if dataset == "brset_nikon":
        from brset_dataset import load_any
        src = load_any(root, "brset")
        df = src["df"]
        cam = df["camera"].astype(str)
        canon_patients = set(df.loc[cam.str.contains("Canon", case=False), "patient"].astype(str))
        nikon = df[cam.str.contains("NIKON", case=False)].copy()
        both = nikon["patient"].astype(str).isin(canon_patients)
        print(f"[info] BRSET Nikon: {len(nikon)} photos, {nikon['patient'].nunique()} patients; "
              f"{int(both.sum())} photos of {nikon.loc[both, 'patient'].nunique()} patients who also "
              f"have Canon photos are dropped (some Canon photos trained the runs)")
        return nikon[~both].reset_index(drop=True), src["images_dir"]
    if dataset == "ddr":
        csv = os.path.join(root, "DR_grading.csv")
        img = os.path.join(root, "DR_grading", "DR_grading")
        t = pd.read_csv(csv)
        df = _schema(t["id_code"], t["diagnosis"])
        return df, img
    if dataset == "aptos":
        t = pd.read_csv(os.path.join(root, "train.csv"))
        df = _schema(t["id_code"].astype(str) + ".png", t["diagnosis"])
        return df, os.path.join(root, "train_images")
    raise SystemExit(f"[fatal] unknown atlas dataset {dataset!r}; known: {DATASETS}")


def run_name(ckpt: str) -> str:
    m = re.search(r"fold(\d+)[/\\]seed(\d+)\.pt$", ckpt)
    if not m:
        raise SystemExit(f"[fatal] {ckpt}: expected .../fold<k>/seed<s>.pt")
    return f"fold{m.group(1)}_seed{m.group(2)}"


# --------------------------------------------------------------------------- #
# score (GPU)
# --------------------------------------------------------------------------- #
def load_nets(paths: Sequence[str], dev):
    import torch
    from retinareach import build_from_checkpoint
    nets, size, targets = [], None, None
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = build_from_checkpoint(ck).to(dev).eval()
        s = int(ck["config"].get("image_size", 512))
        if size is not None and (s != size or list(net.targets) != targets):
            raise SystemExit(f"[fatal] {p}: image size or targets differ from the other checkpoints")
        size, targets = s, list(net.targets)
        nets.append((run_name(p), net))
    return nets, size, targets


def score_frame(nets, df: pd.DataFrame, img_dir: str, size: int, targets: List[str], dev,
                batch_size: int = 64, num_workers: int = 8, tta: bool = False) -> pd.DataFrame:
    """Every net on every photo of ``df`` (one decode per photo): the photo table plus
    ``p_<target>__<run>`` columns. The evaluation path is the trainers' own
    (``MultiTargetDataset`` in val mode: FOV crop, resize, normalisation)."""
    import torch
    from torch.utils.data import DataLoader
    from fundus_utils import seed_worker
    from train_retinareach import MultiTargetDataset
    ds = MultiTargetDataset(df, img_dir, targets, "val", size)
    if len(ds) < len(df):
        print(f"[warn] {len(df) - len(ds)} listed photos are not on disk and are skipped")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    worker_init_fn=seed_worker, pin_memory=dev.type == "cuda")
    outs: Dict[str, list] = {name: [] for name, _ in nets}
    with torch.no_grad():
        for i, b in enumerate(dl):
            x = b["image"].to(dev, non_blocking=dev.type == "cuda")
            views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]   # the training flips
            for name, net in nets:
                outs[name].append(torch.stack([torch.sigmoid(net(v)) for v in views]).mean(0).float().cpu())
            if i % 20 == 0:
                print(f"  batch {i}/{len(dl)}", flush=True)
    out = ds.df.reset_index(drop=True).copy()
    for name, _ in nets:
        p = torch.cat(outs[name]).numpy()
        for j, t in enumerate(targets):
            out[f"p_{t}__{name}"] = p[:, j]
    return out


def check_against_saved(nets, runs_dir: str, mbrset_root: str, size: int, targets, dev,
                        n_photos: int, tol: float = 1e-5) -> float:
    """Re-score the first ``n_photos`` mBRSET test photos of fold 0 with fold 0's nets and
    compare with what each run saved. Returns the largest difference (raises above tol)."""
    from brset_dataset import load_any
    from metadata_model import load_table
    from train_mbrset import splits_from_file
    table = load_table(mbrset_root, "mbrset")[0]
    img_dir = load_any(mbrset_root, "mbrset")["images_dir"]
    fold0 = [(n, net) for n, net in nets if n.startswith("fold0_")]
    if not fold0:
        raise SystemExit("[fatal] the check needs fold 0's checkpoints")
    split = splits_from_file(table, os.path.join(runs_dir, "fold0", "seed0", "split_handheld.csv"))
    test = split["test"].head(n_photos)
    sc = score_frame(fold0, test, img_dir, size, targets, dev, num_workers=4)
    worst = 0.0
    for name, _ in fold0:
        seed = name.split("_seed")[1]
        saved = pd.read_csv(os.path.join(runs_dir, "fold0", f"seed{seed}", "predictions_mixed.csv"),
                            dtype={"file": str}).set_index("file")
        for t in targets:
            col = f"p_{t}"
            if col not in saved.columns:
                continue
            m = saved[col].reindex(sc["file"].astype(str)).to_numpy(dtype=float)
            d = float(np.nanmax(np.abs(m - sc[f"{col}__{name}"].to_numpy(dtype=float))))
            worst = max(worst, d)
    print(f"[check] {len(sc)} fold-0 mBRSET test photos x {len(fold0)} runs: largest |dp| vs the "
          f"runs' saved scores {worst:.2e}")
    if not worst <= tol:
        raise SystemExit(f"[fatal] re-scoring differs from the saved scores by {worst:.2e} > {tol}: "
                         f"the atlas would not read the models as the cross-validation did")
    return worst


def cmd_score_phone(a) -> int:
    """Every fold's five nets on the fold's own mBRSET validation and test photos, in the layout
    of exp_cv/predictions.csv; with --tta the cutoffs downstream are re-placed on the
    augmented validation scores, as a device using TTA would ship them."""
    import torch
    from brset_dataset import load_any
    from fundus_utils import seed_everything
    from metadata_model import load_table, target_vector
    from patient_rule import photo_frame
    from train_mbrset import pick_device, splits_from_file
    seed_everything(0, deterministic=True)
    dev = pick_device() if a.device == "auto" else torch.device(a.device)
    nets, size, targets = load_nets(sorted(glob.glob(a.checkpoints)), dev)
    table = load_table(a.mbrset_root, "mbrset")[0]
    img_dir = load_any(a.mbrset_root, "mbrset")["images_dir"]
    rows = []
    for k in sorted({int(re.match(r"fold(\d+)_", n).group(1)) for n, _ in nets}):
        fold_nets = [(n, net) for n, net in nets if n.startswith(f"fold{k}_")]
        split = splits_from_file(table, os.path.join(a.runs, f"fold{k}", "seed0", "split_handheld.csv"))
        for part in ("val", "test"):
            sc = score_frame(fold_nets, split[part], img_dir, size, targets, dev, a.batch_size, a.num_workers, tta=a.tta)
            for name, _ in fold_nets:
                seed = int(name.split("_seed")[1])
                fr = photo_frame(sc, target_vector(sc, "dr_referable"), sc[f"p_dr_referable__{name}"].to_numpy(dtype=float))
                for col, v in (("part", part), ("seed", seed), ("arm", "mixed"),
                               ("run", os.path.join(a.runs, f"fold{k}", f"seed{seed}"))):
                    fr.insert(0, col, v)
                rows.append(fr)
        print(f"[info] fold {k} scored (tta={a.tta})", flush=True)
    out = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[done] {len(out)} photo rows -> {a.out}")
    return 0


def cmd_score(a) -> int:
    import torch
    from fundus_utils import seed_everything
    from train_mbrset import pick_device
    if a.dataset.lower() in ONCE_ONLY:
        raise SystemExit("[fatal] Messidor-2 is the once-only external test (REPORT 10.20)")
    seed_everything(0, deterministic=True)          # TF32 off, as every trainer scores
    dev = pick_device() if a.device == "auto" else torch.device(a.device)
    paths = sorted(glob.glob(a.checkpoints))
    if not paths:
        raise SystemExit(f"[fatal] no checkpoints match {a.checkpoints!r}")
    nets, size, targets = load_nets(paths, dev)
    print(f"[info] {len(nets)} checkpoints, {size} px, targets {targets}, device {dev}")
    worst = check_against_saved(nets, a.runs, a.mbrset_root, size, targets, dev, a.check_photos)
    df, img_dir = table_for(a.dataset, a.root)
    sc = score_frame(nets, df, img_dir, size, targets, dev, a.batch_size, a.num_workers, tta=a.tta)
    os.makedirs(a.out, exist_ok=True)
    sc.to_csv(os.path.join(a.out, "scores.csv"), index=False)
    with open(os.path.join(a.out, "provenance.json"), "w") as f:
        json.dump({"dataset": a.dataset, "root": a.root, "images_dir": img_dir, "photos": int(len(sc)),
                   "checkpoints": paths, "image_size": size, "targets": targets,
                   "check_max_abs_diff": worst, "tta": bool(a.tta)}, f, indent=2)
    print(f"[done] {len(sc)} photos x {len(nets)} runs -> {a.out}/scores.csv")
    return 0


# --------------------------------------------------------------------------- #
# analyze (CPU)
# --------------------------------------------------------------------------- #
def patients(photos: pd.DataFrame) -> pd.DataFrame:
    """``patient_rule.patient_scores`` (eye-mean, worse eye) on a photo frame with
    columns patient, eye, gradable, truth, p; only scorable patients kept."""
    from patient_rule import patient_scores
    per = patient_scores(photos, "eye_mean")
    ok = per["gradable"].astype(bool) & per["truth"].notna() & per["score"].notna()
    return per[ok]


def photo_rows(table: pd.DataFrame, p: np.ndarray, target: str = "dr_referable") -> pd.DataFrame:
    from metadata_model import target_vector
    from patient_rule import photo_frame
    return photo_frame(table, target_vector(table, target), p)


def sens_spec(y: np.ndarray, s: np.ndarray, c: float) -> Tuple[float, float]:
    f = s >= c
    pos, neg = y == 1, y == 0
    return (float(f[pos].mean()) if pos.any() else float("nan"),
            float((~f[neg]).mean()) if neg.any() else float("nan"))


def rate_cutoff(s: np.ndarray, prevalence: float, target_sens: float, source_spec: float) -> float:
    """``retinareach.label_free_threshold``'s ``rate`` rule with a given prevalence: flag the
    top fraction prevalence * target_sens + (1 - prevalence) * (1 - source_spec)."""
    import math
    f = float(np.clip(prevalence * target_sens + (1.0 - prevalence) * (1.0 - source_spec), 0.0, 1.0))
    k = int(min(max(math.ceil(f * len(s)), 1), len(s)))
    return float(np.sort(np.asarray(s, dtype=float))[::-1][k - 1])


def run_metrics(y_val: np.ndarray, s_val: np.ndarray, y: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    """One run on one dataset: the run's phone-validation cutoffs and label-free
    thresholds applied to the dataset's per-patient scores ``s`` with truth ``y``."""
    from cv_verdict import weibull_cutoff
    from metadata_model import _auc
    from patient_rule import threshold_at_sensitivity
    from retinareach import fit_threshold_reference, label_free_threshold, _logit_np
    r: Dict[str, float] = {"patients": int(len(y)), "positives": int((y == 1).sum()),
                           "prevalence": float((y == 1).mean()) if len(y) else float("nan"),
                           "auroc": float(_auc(y, s)) if 0 < (y == 1).sum() < len(y) else float("nan")}
    cuts = {t: weibull_cutoff(s_val[y_val == 1], t) for t in TARGETS}
    for t, c in cuts.items():
        r[f"cutoff_{t}"] = c
        r[f"sens_{t}"], r[f"spec_{t}"] = sens_spec(y, s, c)
        r[f"referred_{t}"] = float((s >= c).mean())
    if (y == 1).any() and (y == 0).any():
        oc = threshold_at_sensitivity(y.astype(int), s, 0.85)
        r["oracle_spec_0.85"] = float((s[y == 0] < oc).mean())
        r["oracle_cutoff_0.85"] = float(oc)
    ref = fit_threshold_reference(s_val, y_val, cuts[0.85], 0.85)
    for m in ("em", "rate"):
        try:
            c, info = label_free_threshold(s, ref, m)
        except ValueError as e:                  # e.g. a degenerate reference
            r[f"note_{m}"] = str(e)
            continue
        r[f"sens_{m}"], r[f"spec_{m}"] = sens_spec(y, s, c)
        r[f"est_prev_{m}"] = float(info.get("est_prev", float("nan")))
    # ``rate`` with the clinic's true referable rate (as if known from local registry data):
    # separates EM's prevalence error from the rule's own (the source false-alarm rate)
    if len(y) and ref.source_spec == ref.source_spec:
        c = rate_cutoff(s, r["prevalence"], ref.target_sens, ref.source_spec)
        r["sens_rate_known_prev"], r["spec_rate_known_prev"] = sens_spec(y, s, c)
    lg = _logit_np(s)
    r["median_logit_pos"] = float(np.median(lg[y == 1])) if (y == 1).any() else float("nan")
    r["median_logit_neg"] = float(np.median(lg[y == 0])) if (y == 0).any() else float("nan")
    return r


def validation_patients(cvp: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Each run's mBRSET phone validation patients (truth, score), as cv_verdict reads them."""
    out = {}
    for run, g in cvp[cvp["part"] == "val"].groupby("run"):
        per = patients(g[["patient", "eye", "gradable", "truth", "p"]].assign(patient=g["patient"].astype(str)))
        out[run_key(run)] = (per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float))
    return out


def run_key(run: str) -> str:
    m = re.search(r"fold(\d+)[/\\]seed(\d+)", run)
    return f"fold{m.group(1)}_seed{m.group(2)}" if m else run


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean over runs with min and max, per dataset."""
    num = rows.select_dtypes("number").columns.drop(["fold", "seed"], errors="ignore")
    g = rows.groupby("dataset", sort=False)[list(num)]
    mean, lo, hi = g.mean(), g.min(), g.max()
    out = mean.copy()
    for c in num:
        out[c + "_min"], out[c + "_max"] = lo[c], hi[c]
    out["runs"] = rows.groupby("dataset", sort=False).size()
    return out


def cv_pooled_check(cvp: pd.DataFrame, val: Dict) -> Dict[str, float]:
    """REPORT 10.19's primary numbers recomputed from the pooled predictions: mean over
    seeds of the fold-pooled sensitivity and specificity at validation target 0.85."""
    from cv_verdict import weibull_cutoff
    sens, spec = [], []
    test = cvp[cvp["part"] == "test"]
    for seed, gs in test.groupby("seed"):
        ys, fs = [], []
        for run, g in gs.groupby("run"):
            per = patients(g[["patient", "eye", "gradable", "truth", "p"]].assign(patient=g["patient"].astype(str)))
            yv, sv = val[run_key(run)]
            c = weibull_cutoff(sv[yv == 1], 0.85)
            ys.append(per["truth"].to_numpy(dtype=int))
            fs.append(per["score"].to_numpy(dtype=float) >= c)
        y, f = np.concatenate(ys), np.concatenate(fs)
        sens.append(f[y == 1].mean())
        spec.append((~f[y == 0]).mean())
    return {"sensitivity": float(np.mean(sens)), "specificity": float(np.mean(spec))}


def cmd_analyze(a) -> int:
    from metadata_model import load_table
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    val = validation_patients(cvp)
    if a.skip_check:          # another arm (e.g. mixed+Nikon): REPORT 10.19's numbers do not apply
        chk = {"sensitivity": float("nan"), "specificity": float("nan")}
        print("[check] skipped: --skip-check (not the REPORT 10.19 runs)")
    else:
        chk = cv_pooled_check(cvp, val)
        print(f"[check] REPORT 10.19 primary recomputed: sensitivity {chk['sensitivity']:.4f}, "
              f"specificity {chk['specificity']:.4f} (published 0.8542 / 0.9002)")
        if abs(chk["sensitivity"] - 0.8542) > 5e-4 or abs(chk["specificity"] - 0.9002) > 5e-4:
            raise SystemExit("[fatal] the atlas does not reproduce REPORT 10.19's primary result")
    rows: List[dict] = []

    def add(dataset: str, key: str, per: pd.DataFrame):
        yv, sv = val[key]
        r = run_metrics(yv, sv, per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float))
        fold, seed = re.match(r"fold(\d+)_seed(\d+)", key).groups()
        rows.append({"dataset": dataset, "run": key, "fold": int(fold), "seed": int(seed), **r})

    # phone (mBRSET): each run on its own fold's test patients (out of fold)
    for run, g in cvp[cvp["part"] == "test"].groupby("run"):
        add("mbrset_phone (in-domain, out of fold)", run_key(run),
            patients(g[["patient", "eye", "gradable", "truth", "p"]]))
    # tabletop Canon: each run's held-out BRSET Canon test photos (predictions_home_mixed.csv)
    if a.brset_root:
        bt = load_table(a.brset_root, "brset")[0].assign(file=lambda d: d["file"].astype(str))
        for f in sorted(glob.glob(os.path.join(a.runs, "fold*", "seed*", "predictions_home_mixed.csv"))):
            h = pd.read_csv(f, dtype={"file": str})
            t = bt.set_index("file").reindex(h["file"]).reset_index()
            add("brset_canon (trained camera, held-out patients)", run_key(f),
                patients(photo_rows(t, h["p_dr_referable"].to_numpy(dtype=float))))
    # atlas datasets scored by ``score``
    for d in DATASETS:
        f = os.path.join(a.atlas, d, "scores.csv")
        if not os.path.isfile(f):
            print(f"[warn] {f} missing: {d} not in the atlas")
            continue
        sc = pd.read_csv(f, dtype={"file": str, "patient": str})
        for col in [c for c in sc.columns if c.startswith("p_dr_referable__")]:
            add(d, col.split("__", 1)[1], patients(photo_rows(sc, sc[col].to_numpy(dtype=float))))
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "atlas_runs.csv"), index=False)
    summ = summarise(res)
    summ.to_csv(os.path.join(a.out, "atlas_summary.csv"))
    cols = ["patients", "positives", "prevalence", "auroc", "sens_0.85", "spec_0.85", "sens_0.875",
            "spec_0.875", "oracle_spec_0.85", "sens_em", "spec_em", "est_prev_em", "sens_rate",
            "spec_rate", "sens_rate_known_prev", "spec_rate_known_prev", "median_logit_pos", "median_logit_neg"]
    lines = ["CAMERA ATLAS (development evidence; no bar judged). Mean over runs; per-patient eye-mean "
             "score; cutoffs placed on each run's mBRSET phone validation patients.",
             f"REPORT 10.19 primary reproduced: {chk['sensitivity']:.4f} / {chk['specificity']:.4f}", ""]
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        lines.append(summ[[c for c in cols if c in summ.columns]].round(3).T.to_string())
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(a.out, "atlas_summary.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


# --------------------------------------------------------------------------- #
# extras (CPU): local-label recalibration curve and seed ensembles
# --------------------------------------------------------------------------- #
LOCAL_N = (10, 20, 30, 50, 100)


def local_recalibration(y: np.ndarray, s: np.ndarray, n_pos: int, target: float, draws: int,
                        rng: np.random.Generator) -> Dict[str, float]:
    """A site grades ``n_pos`` of its referable patients and sets its own cutoff at the
    Weibull position for sensitivity ``target`` on them (the rule's own placement); the
    cutoff is then judged on the site's other patients. Mean over ``draws``."""
    from cv_verdict import weibull_cutoff
    pos = np.flatnonzero(y == 1)
    if len(pos) < n_pos + 5:
        return {"n_pos": n_pos, "target": target, "draws": 0}
    se, sp, both = [], [], []
    for _ in range(draws):
        pick = rng.choice(pos, n_pos, replace=False)
        c = weibull_cutoff(s[pick], target)
        rest = np.ones(len(y), bool)
        rest[pick] = False
        a, b = sens_spec(y[rest], s[rest], c)
        se.append(a); sp.append(b); both.append(a >= 0.85 and b >= 0.825)
    return {"n_pos": n_pos, "target": target, "draws": draws, "sens": float(np.mean(se)),
            "sens_sd": float(np.std(se)), "spec": float(np.mean(sp)), "spec_sd": float(np.std(sp)),
            "p_both": float(np.mean(both))}


BUDGETS = (50, 100, 200, 400)


def tolerance_cutoff(pos_scores: np.ndarray, target: float, delta: float = 0.10) -> Tuple[float, bool]:
    """A cutoff with a finite-sample guarantee: P(sensitivity >= target) >= 1 - delta on new
    referable patients exchangeable with ``pos_scores``. With the cutoff at the j-th lowest
    of n referable scores, the share of new referable patients at or above it is
    Beta(n - j + 1, j) (continuous scores), so j is the largest order with
    P(Beta(n - j + 1, j) >= target) >= 1 - delta. Returns (cutoff, guaranteed); when even the
    lowest score cannot give the guarantee (n too small), the lowest score and False."""
    from scipy.stats import beta
    x = np.sort(np.asarray(pos_scores, dtype=float)[np.isfinite(pos_scores)])
    n = len(x)
    if n == 0:
        return float("nan"), False
    js = np.arange(1, n + 1)
    ok = beta.sf(target, n - js + 1, js) >= 1.0 - delta
    if not ok.any():
        return float(x[0]), False
    return float(x[js[ok].max() - 1]), True


def guaranteed_recalibration(y: np.ndarray, s: np.ndarray, n_pos: int, draws: int, rng: np.random.Generator,
                             target: float = 0.85, delta: float = 0.10) -> List[dict]:
    """As ``local_recalibration`` (the site grades ``n_pos`` of its referable patients), for the
    rule's Weibull placement and for ``tolerance_cutoff``: how often sensitivity reaches the
    target, and what the guarantee costs in specificity."""
    from cv_verdict import weibull_cutoff
    pos = np.flatnonzero(y == 1)
    if len(pos) < n_pos + 5:
        return []
    res = {m: ([], [], []) for m in ("weibull", "tolerance")}
    guaranteed = 0
    for _ in range(draws):
        pick = rng.choice(pos, n_pos, replace=False)
        rest = np.ones(len(y), bool)
        rest[pick] = False
        ct, g = tolerance_cutoff(s[pick], target, delta)
        guaranteed += g
        for m, c in (("weibull", weibull_cutoff(s[pick], target)), ("tolerance", ct)):
            a, b = sens_spec(y[rest], s[rest], c)
            res[m][0].append(a); res[m][1].append(b); res[m][2].append(a >= 0.85 and b >= 0.825)
    return [{"method": m, "n_pos": n_pos, "draws": draws, "sens": float(np.mean(v[0])),
             "p_sens_ge_target": float(np.mean(np.asarray(v[0]) >= target)), "spec": float(np.mean(v[1])),
             "spec_sd": float(np.std(v[1])), "p_both": float(np.mean(v[2])),
             "guaranteed": guaranteed / draws if m == "tolerance" else float("nan")}
            for m, v in res.items()]


MIN_POS_FOR_GUARANTEE = 15
CERTIFY_SPEC = 0.85


def site_protocol(y: np.ndarray, s: np.ndarray, n: int, source_spec: float, draws: int,
                  rng: np.random.Generator, target: float = 0.85, delta: float = 0.10) -> Dict[str, float]:
    """The site-calibration protocol of the cross-camera report, as one fixed decision rule:
      1. grade ``n`` patients drawn at random from the site;
      2. with at least 15 referable among them, cutoff = ``tolerance_cutoff`` on those
         (P(sensitivity >= target) >= 1 - delta); with fewer, ``rate`` with the sample's
         referable rate;
      3. certify the camera only if the sample's non-referable patients show specificity
         >= 0.85 at that cutoff (0.025 above the 0.825 bar).
    Judged on the site's other patients. Returns how often the site is certified and how
    often a certified (or refused) site truly meets both targets."""
    if len(y) < n + 30:
        return {"budget": n, "draws": 0}
    cert, both, se, sp, used_tol = [], [], [], [], 0
    for _ in range(draws):
        pick = rng.choice(len(y), n, replace=False)
        rest = np.ones(len(y), bool)
        rest[pick] = False
        yp, sp_ = y[pick], s[pick]
        if (yp == 1).sum() >= MIN_POS_FOR_GUARANTEE:
            c, _ = tolerance_cutoff(sp_[yp == 1], target, delta)
            used_tol += 1
        else:
            c = rate_cutoff(s, float(yp.mean()), target, source_spec)
        neg = yp == 0
        cert.append(bool(neg.any() and (sp_[neg] < c).mean() >= CERTIFY_SPEC))
        a, b = sens_spec(y[rest], s[rest], c)
        se.append(a); sp.append(b); both.append(a >= 0.85 and b >= 0.825)
    cert, both = np.asarray(cert), np.asarray(both)
    return {"budget": n, "draws": draws, "used_guarantee": used_tol / draws, "certified": float(cert.mean()),
            "both_if_certified": float(both[cert].mean()) if cert.any() else float("nan"),
            "both_if_refused": float(both[~cert].mean()) if (~cert).any() else float("nan"),
            "sens_if_certified": float(np.mean(np.asarray(se)[cert])) if cert.any() else float("nan"),
            "spec_if_certified": float(np.mean(np.asarray(sp)[cert])) if cert.any() else float("nan"),
            "both_overall": float(both.mean())}


def spec_lower_bound(k: int, n: int, delta: float = 0.10) -> float:
    """One-sided (1 - delta) Clopper-Pearson lower bound on a proportion k / n."""
    from scipy.stats import beta
    return 0.0 if k <= 0 else float(beta.ppf(delta, k, n - k + 1))


def site_protocol_v2(y: np.ndarray, s: np.ndarray, n: int, draws: int, rng: np.random.Generator,
                     target_sens: float = 0.85, target_spec: float = 0.825,
                     delta_sens: float = 0.10, delta_spec: float = 0.10) -> Dict[str, float]:
    """Protocol v2, written after v1 (``site_protocol``) failed on the phone: certify only if
      1. the graded sample holds >= 15 referable patients, cutoff = ``tolerance_cutoff`` on them
         (P(sens >= target_sens) >= 1 - delta_sens), and
      2. the one-sided (1 - delta_spec) Clopper-Pearson lower bound of the sample's specificity at
         that cutoff is >= target_spec.
    The cutoff uses the referable patients only, so given the cutoff the bound on the
    non-referable ones is valid, and P(certified and failing a target) <= delta_sens +
    delta_spec (union bound) on any camera. Otherwise the site is refused (grade more)."""
    if len(y) < n + 30:
        return {"budget": n, "draws": 0}
    cert, fail, both, se, sp = [], [], [], [], []
    for _ in range(draws):
        pick = rng.choice(len(y), n, replace=False)
        rest = np.ones(len(y), bool)
        rest[pick] = False
        yp, sp_ = y[pick], s[pick]
        ok = False
        c = float("nan")
        if (yp == 1).sum() >= MIN_POS_FOR_GUARANTEE:
            c, _ = tolerance_cutoff(sp_[yp == 1], target_sens, delta_sens)
            neg = sp_[yp == 0]
            ok = len(neg) > 0 and spec_lower_bound(int((neg < c).sum()), len(neg), delta_spec) >= target_spec
        cert.append(ok)
        if ok:
            a, b = sens_spec(y[rest], s[rest], c)
            se.append(a); sp.append(b)
            good = a >= target_sens and b >= target_spec
            both.append(good); fail.append(not good)
        else:
            fail.append(False)
    cert = np.asarray(cert)
    return {"budget": n, "draws": draws, "certified": float(cert.mean()),
            "certified_and_failing": float(np.mean(fail)),
            "both_if_certified": float(np.mean(both)) if both else float("nan"),
            "sens_if_certified": float(np.mean(se)) if se else float("nan"),
            "spec_if_certified": float(np.mean(sp)) if sp else float("nan")}


def grading_budget(y: np.ndarray, s: np.ndarray, n: int, shipped: float, source_spec: float,
                   draws: int, rng: np.random.Generator, target: float = 0.85) -> List[dict]:
    """A new site grades ``n`` patients drawn at random from its own stream, then sets its
    cutoff one of two ways, judged on its other patients:
      weibull  the rule's own placement on the referable patients in the sample (the
               shipped cutoff if the sample holds fewer than 3);
      rate     flag the top fraction prev * target + (1 - prev) * (1 - source_spec) of all
               its scores, prev = the sample's referable rate.
    Mean over ``draws``."""
    from cv_verdict import weibull_cutoff
    if len(y) < n + 30:
        return []
    out = {m: ([], [], []) for m in ("weibull", "rate")}
    fell_back = 0
    for _ in range(draws):
        pick = rng.choice(len(y), n, replace=False)
        rest = np.ones(len(y), bool)
        rest[pick] = False
        yp, sp_ = y[pick], s[pick]
        if (yp == 1).sum() >= 3:
            cw = weibull_cutoff(sp_[yp == 1], target)
        else:
            cw, fell_back = shipped, fell_back + 1
        cr = rate_cutoff(s, float(yp.mean()), target, source_spec)
        for m, c in (("weibull", cw), ("rate", cr)):
            a, b = sens_spec(y[rest], s[rest], c)
            out[m][0].append(a); out[m][1].append(b); out[m][2].append(a >= 0.85 and b >= 0.825)
    return [{"method": m, "budget": n, "draws": draws, "sens": float(np.mean(v[0])),
             "sens_sd": float(np.std(v[0])), "spec": float(np.mean(v[1])), "spec_sd": float(np.std(v[1])),
             "p_both": float(np.mean(v[2])), "fell_back": fell_back / draws if m == "weibull" else 0.0}
            for m, v in out.items()]


def per_patient_sets(a) -> Dict[str, Dict[str, pd.DataFrame]]:
    """dataset -> run -> per-patient frame (truth, score), for every dataset the atlas has."""
    out: Dict[str, Dict[str, pd.DataFrame]] = {}
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    out["mbrset_phone"] = {run_key(r): patients(g[["patient", "eye", "gradable", "truth", "p"]])
                           for r, g in cvp[cvp["part"] == "test"].groupby("run")}
    for d in DATASETS:
        f = os.path.join(a.atlas, d, "scores.csv")
        if os.path.isfile(f):
            sc = pd.read_csv(f, dtype={"file": str, "patient": str})
            out[d] = {c.split("__", 1)[1]: patients(photo_rows(sc, sc[c].to_numpy(dtype=float)))
                      for c in sc.columns if c.startswith("p_dr_referable__")}
    return out


def ensemble_rows(a) -> List[dict]:
    """One device per fold = the mean of its five seeds' photo scores, cutoff placed on the
    fold's validation patients (shared by its seeds) scored by that mean. mBRSET: the
    fold's own test patients; atlas datasets: every patient."""
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    cvp = cvp.assign(fold=cvp["run"].map(lambda r: int(re.search(r"fold(\d+)", r).group(1))))
    rows = []
    keep = ["patient", "eye", "gradable", "truth"]
    for k, g in cvp.groupby("fold"):
        def ens(part):
            h = g[g["part"] == part]
            p = h.groupby("file")["p"].mean()
            first = h.drop_duplicates("file").set_index("file")[keep]
            return patients(first.assign(p=p.reindex(first.index)).reset_index())
        v = ens("val")
        yv, sv = v["truth"].to_numpy(dtype=int), v["score"].to_numpy(dtype=float)
        t = ens("test")
        rows.append({"dataset": "mbrset_phone", "device": f"fold{k}_ensemble", "fold": k,
                     **run_metrics(yv, sv, t["truth"].to_numpy(dtype=int), t["score"].to_numpy(dtype=float))})
        for d in DATASETS:
            f = os.path.join(a.atlas, d, "scores.csv")
            if not os.path.isfile(f):
                continue
            sc = pd.read_csv(f, dtype={"file": str, "patient": str})
            cols = [c for c in sc.columns if c.startswith(f"p_dr_referable__fold{k}_seed")]
            per = patients(photo_rows(sc, sc[cols].mean(axis=1).to_numpy(dtype=float)))
            rows.append({"dataset": d, "device": f"fold{k}_ensemble", "fold": k,
                         **run_metrics(yv, sv, per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float))})
    return rows


def referral_by_grade(a) -> pd.DataFrame:
    """Share of patients referred at each run's shipped 0.85 cutoff, by the patient's worst
    graded ICDR grade (atlas datasets): separates misses of severe disease from a grading
    boundary at moderate NPDR. Mean over runs."""
    from cv_verdict import weibull_cutoff
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    cut = {k: weibull_cutoff(s[y == 1], 0.85) for k, (y, s) in validation_patients(cvp).items()}
    rows = []
    for d in DATASETS:
        f = os.path.join(a.atlas, d, "scores.csv")
        if not os.path.isfile(f):
            continue
        sc = pd.read_csv(f, dtype={"file": str, "patient": str})
        grade = sc.assign(patient=sc["patient"].astype(str)).groupby("patient")["final_icdr"].max()
        for c in [c for c in sc.columns if c.startswith("p_dr_referable__")]:
            run = c.split("__", 1)[1]
            per = patients(photo_rows(sc, sc[c].to_numpy(dtype=float)))
            g = grade.reindex(per.index)
            flag = per["score"].to_numpy(dtype=float) >= cut[run]
            for gr in (0, 1, 2, 3, 4):
                m = (g == gr).to_numpy()
                if m.any():
                    rows.append({"dataset": d, "run": run, "grade": gr, "patients": int(m.sum()),
                                 "referred": float(flag[m].mean())})
    r = pd.DataFrame(rows)
    return r.groupby(["dataset", "grade"]).agg(patients=("patients", "first"),
                                                referred=("referred", "mean")).reset_index()


def cmd_budget(a) -> int:
    """grading_budget for every run on every dataset: weibull vs rate per budget."""
    from cv_verdict import weibull_cutoff
    rng = np.random.default_rng(20261212)
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    ref = {}
    for k, (yv, sv) in validation_patients(cvp).items():
        c = weibull_cutoff(sv[yv == 1], 0.85)
        ref[k] = (c, float((sv[yv == 0] < c).mean()))
    rows = []
    for d, runs in per_patient_sets(a).items():
        for run, per in sorted(runs.items()):
            y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
            for n in BUDGETS:
                for r in grading_budget(y, s, n, ref[run][0], ref[run][1], a.draws, rng, a.target):
                    rows.append({"dataset": d, "run": run, "target": a.target, **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "grading_budget_runs.csv"), index=False)
    sm = (res.groupby(["dataset", "budget", "method"])
          [["sens", "sens_sd", "spec", "spec_sd", "p_both", "fell_back"]].mean().reset_index())
    sm.to_csv(os.path.join(a.out, "grading_budget.csv"), index=False)
    txt = ("GRADING BUDGET (a new site grades n random patients of its own, then sets its cutoff by the "
           f"rule's Weibull placement on the referable ones, or by rate with the sample's referable rate; "
           f"target {a.target}; mean over runs of {a.draws} draws)\n" + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "grading_budget.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


GUARANTEE_N = (15, 20, 30, 50, 100)


def cmd_protocol(a) -> int:
    """site_protocol for every run on every dataset."""
    from cv_verdict import weibull_cutoff
    rng = np.random.default_rng(20261214)
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    spec_src = {}
    for k, (yv, sv) in validation_patients(cvp).items():
        c = weibull_cutoff(sv[yv == 1], 0.85)
        spec_src[k] = float((sv[yv == 0] < c).mean())
    rows = []
    for d, runs in per_patient_sets(a).items():
        for run, per in sorted(runs.items()):
            y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
            for n in (100, 200, 400, 800):
                r = (site_protocol_v2(y, s, n, a.draws, rng) if a.version == 2
                     else site_protocol(y, s, n, spec_src[run], a.draws, rng))
                if r.get("draws"):
                    rows.append({"dataset": d, "run": run, **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "protocol_runs.csv"), index=False)
    sm = res.groupby(["dataset", "budget"]).mean(numeric_only=True).drop(columns=["draws"]).reset_index()
    sm.to_csv(os.path.join(a.out, "protocol.csv"), index=False)
    head = ("SITE PROTOCOL v1 (grade n random patients; >= 15 referable: sensitivity-guaranteed cutoff, else rate; "
            f"certify if the sample's specificity >= {CERTIFY_SPEC}") if a.version == 1 else (
            "SITE PROTOCOL v2 (grade n random patients; certify only with >= 15 referable, the sensitivity-guaranteed "
            "cutoff and a 90 % lower bound on the sample's specificity >= 0.825; P(certified and failing) <= 0.20")
    txt = (head + f"; judged on the site's other patients; mean over runs of {a.draws} draws)\n"
           + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "protocol.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


def gating_rows(y_val: np.ndarray, s_val: np.ndarray, photos: pd.DataFrame) -> List[dict]:
    """Does the device need its own quality gate? One run's photos (patient, eye, gradable,
    truth, p) scored per patient (rule A) three ways at the run's shipped cutoff (Weibull,
    0.85, on its phone validation patients, which keep the graders' gate):
      label           only photos the graders called gradable count (the evaluation so far);
      every photo     every photo counts (a device with no gate);
      every, paired   every photo counts, on the patients the label arm scores.
    Plus, per photo, how the DR score behaves on ungradable photos."""
    from cv_verdict import weibull_cutoff
    from metadata_model import _auc
    c = weibull_cutoff(s_val[y_val == 1], 0.85)
    lab = patients(photos)
    every = patients(photos.assign(gradable=True))
    arms = (("label", lab), ("every photo", every), ("every, paired", every.loc[every.index.intersection(lab.index)]))
    n_all = int(photos.loc[photos["truth"].notna(), "patient"].nunique())
    rows = []
    for arm, per in arms:
        y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
        se, sp = sens_spec(y, s, c)
        rows.append({"arm": arm, "patients": int(len(y)), "positives": int(y.sum()),
                     "not_scored": n_all - int(len(y)) if arm != "every, paired" else float("nan"),
                     "auroc": float(_auc(y, s)) if 0 < y.sum() < len(y) else float("nan"),
                     "sens": se, "spec": sp, "referred": float((s >= c).mean())})
    ph = photos[photos["truth"].notna()]
    for t in (0, 1):
        g = ph[ph["truth"] == t]
        bad = ~g["gradable"].astype(bool)
        rows.append({"arm": f"photos, truth {t}", "photos": int(len(g)), "ungradable": int(bad.sum()),
                     "p_gradable": float(g.loc[~bad, "p"].mean()), "p_ungradable": float(g.loc[bad, "p"].mean()),
                     "flagged_gradable": float((g.loc[~bad, "p"] >= c).mean()),
                     "flagged_ungradable": float((g.loc[bad, "p"] >= c).mean()) if bad.any() else float("nan"),
                     "auroc_p_for_ungradable": float(_auc(bad.to_numpy(dtype=int), g["p"].to_numpy(dtype=float)))
                     if 0 < bad.sum() < len(g) else float("nan")})
    return rows


def cmd_gating(a) -> int:
    """``gating_rows`` for every run, on its mBRSET test patients and on BRSET Nikon (the two
    datasets with graders' quality labels)."""
    cvp = pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str})
    val = validation_patients(cvp)
    rows = []
    for run, g in cvp[cvp["part"] == "test"].groupby("run"):
        k = run_key(run)
        for r in gating_rows(*val[k], g[["patient", "eye", "gradable", "truth", "p"]]):
            rows.append({"dataset": "mbrset_phone", "run": k, **r})
    f = os.path.join(a.atlas, "brset_nikon", "scores.csv")
    sc = pd.read_csv(f, dtype={"file": str, "patient": str})
    for col in [c for c in sc.columns if c.startswith("p_dr_referable__")]:
        k = col.split("__", 1)[1]
        for r in gating_rows(*val[k], photo_rows(sc, sc[col].to_numpy(dtype=float))):
            rows.append({"dataset": "brset_nikon", "run": k, **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "gating_runs.csv"), index=False)
    sm = res.groupby(["dataset", "arm"], sort=False).mean(numeric_only=True).dropna(axis=1, how="all").reset_index()
    sm.to_csv(os.path.join(a.out, "gating.csv"), index=False)
    txt = ("DOES THE DEVICE NEED ITS OWN QUALITY GATE? (rule A at each run's shipped 0.85 cutoff; 'label' = only "
           "photos graders called gradable count, 'every photo' = no gate; mean over the 25 runs)\n"
           + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "gating.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


def ensemble_phone_pool(cvp: pd.DataFrame) -> pd.DataFrame:
    """Every mBRSET patient once, scored by its test fold's seed ensemble (the mean of the five
    seeds' photo scores), rule A within each fold, stacked; sorted by patient."""
    cvp = cvp[cvp["part"] == "test"].assign(fold=cvp["run"].map(lambda r: int(re.search(r"fold(\d+)", r).group(1))))
    keep = ["patient", "eye", "gradable", "truth"]
    parts = []
    for _, g in cvp.groupby("fold"):
        p = g.groupby("file")["p"].mean()
        first = g.drop_duplicates("file").set_index("file")[keep]
        parts.append(patients(first.assign(p=p.reindex(first.index)).reset_index()))
    per = pd.concat(parts)
    if per.index.duplicated().any():
        raise SystemExit("[fatal] a patient is a test patient of two folds")
    return per.sort_index()


def device_pools(atlas: str, cv_predictions: str) -> Dict[str, Dict[str, Dict[str, pd.DataFrame]]]:
    """dataset -> device ('single', 'ensemble') -> pool key -> per-patient frame (truth, score).
    Phone: the whole cohort per seed (single) or once (ensemble). Atlas datasets: every patient,
    per run (single) or per fold (ensemble, the mean of the fold's five seeds' photo scores).
    Pools of one dataset hold the same patients in the same order, so equal random draws pair them."""
    cvp = pd.read_csv(cv_predictions, dtype={"file": str, "patient": str})
    out = {"mbrset_phone_pooled": {"single": {k: v.sort_index() for k, v in pooled_phone_sets(cvp).items()},
                                   "ensemble": {"all": ensemble_phone_pool(cvp)}}}
    for d in DATASETS:
        f = os.path.join(atlas, d, "scores.csv")
        if not os.path.isfile(f):
            continue
        sc = pd.read_csv(f, dtype={"file": str, "patient": str})
        cols = [c for c in sc.columns if c.startswith("p_dr_referable__")]
        single = {c.split("__", 1)[1]: patients(photo_rows(sc, sc[c].to_numpy(dtype=float))) for c in cols}
        folds = sorted({c.split("__", 1)[1].split("_")[0] for c in cols})
        ens = {k: patients(photo_rows(sc, sc[[c for c in cols if c.split("__", 1)[1].startswith(k + "_")]]
                                       .mean(axis=1).to_numpy(dtype=float))) for k in folds}
        out[d] = {"single": single, "ensemble": ens}
    return out


def cmd_devices(a) -> int:
    """The default site plan (``site_calibrate.DEFAULT_PLAN``), sites drawn with replacement and
    judged on the whole pool, for four devices: one model, its fold's seed ensemble, and both
    with test-time augmentation (``--tta-atlas``). Draw i of every pool of a dataset picks the
    same patients, so devices are compared on the same simulated sites."""
    from metadata_model import _auc
    from patient_rule import threshold_at_sensitivity
    from site_calibrate import DEFAULT_PLAN, simulate_plan
    sources = {"": device_pools(a.atlas, a.cv_predictions)}
    if a.tta_atlas:
        sources["tta "] = device_pools(a.tta_atlas, os.path.join(a.tta_atlas, "phone", "predictions.csv"))
    rows = []
    for tag, pools in sources.items():
        for d, devs in pools.items():
            for dev, by_key in devs.items():
                for key, per in sorted(by_key.items()):
                    y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
                    rng = np.random.default_rng([20261217, DATASETS.index(d) + 1 if d in DATASETS else 0])
                    r = simulate_plan(y, s, DEFAULT_PLAN, a.draws, rng, split=True, with_replacement=True)
                    oc = threshold_at_sensitivity(y, s, 0.85)
                    rows.append({"dataset": d, "device": tag + dev, "pool": key, "patients": int(len(y)),
                                 "auroc": float(_auc(y, s)), "oracle_spec_0.85": float((s[y == 0] < oc).mean()), **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "devices_runs.csv"), index=False)
    cols = ["auroc", "oracle_spec_0.85", "certified", "certified_and_failing", "not_certifiable", "mean_graded",
            "both_if_certified", "sens_if_certified", "spec_if_certified"]
    order = {k: i for i, k in enumerate(("single", "ensemble", "tta single", "tta ensemble"))}
    sm = (res.groupby(["dataset", "device"])[cols].mean().reset_index()
          .assign(_o=lambda f: f["device"].map(order)).sort_values(["dataset", "_o"]).drop(columns="_o"))
    sm["pools"] = sm.apply(lambda r: int(((res["dataset"] == r["dataset"]) & (res["device"] == r["device"])).sum()), axis=1)
    sm.to_csv(os.path.join(a.out, "devices.csv"), index=False)
    txt = (f"DEVICES UNDER THE DEFAULT SITE PLAN {'/'.join(map(str, DEFAULT_PLAN))} (sites drawn with replacement, "
           f"judged on the whole pool; {a.draws} draws per pool, the same patients drawn for every device; "
           "mean over pools)\n" + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "devices.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


# Planned looks (``site_calibrate --plan``), fixed before the simulation ran (11 December 2026):
# name -> (cumulative graded patients at each look, budget split over the looks?). "naive" reruns
# the single-decision rule at every look, the misuse the plan replaces.
SEQUENTIAL_CONFIGS = (
    ("fixed 200", (200,), True), ("fixed 400", (400,), True), ("fixed 800", (800,), True),
    ("plan 400/800", (400, 800), True), ("plan 200/400/800", (200, 400, 800), True),
    ("naive 200/400/800", (200, 400, 800), False),
    ("fixed 100", (100,), True), ("plan 100/200", (100, 200), True), ("naive 100/200", (100, 200), False),
)


def pooled_phone_sets(cvp: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """seed -> every mBRSET patient once (1,291), each scored by the run that held it out: the
    five folds' test patients of one seed, rule A computed within each run, stacked. A phone
    site of the whole cohort, at the price of five models' score scales mixed in one pool."""
    out: Dict[str, list] = {}
    for run, g in cvp[cvp["part"] == "test"].groupby("run"):
        seed = run_key(run).split("_", 1)[1]
        out.setdefault(seed, []).append(patients(g[["patient", "eye", "gradable", "truth", "p"]]))
    pooled = {}
    for seed, parts in out.items():
        per = pd.concat(parts)
        if per.index.duplicated().any():
            raise SystemExit(f"[fatal] {seed}: a patient is a test patient of two folds")
        pooled[seed] = per
    return pooled


def cmd_sequential(a) -> int:
    """``site_calibrate.simulate_plan`` for every configuration, run and dataset (a configuration
    is skipped where the pool is smaller than its last look plus 30). ``--phone-pooled`` runs
    the phone site of ``pooled_phone_sets`` alone instead."""
    from site_calibrate import simulate_plan
    rng = np.random.default_rng(20261215)
    rows = []
    sets = ({"mbrset_phone_pooled": pooled_phone_sets(pd.read_csv(a.cv_predictions, dtype={"file": str, "patient": str}))}
            if getattr(a, "phone_pooled", False) else per_patient_sets(a))
    for d, runs in sets.items():
        for run, per in sorted(runs.items()):
            y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
            for name, plan, split in SEQUENTIAL_CONFIGS:
                r = simulate_plan(y, s, plan, a.draws, rng, split=split,
                                  with_replacement=getattr(a, "with_replacement", False))
                if r.get("draws"):
                    rows.append({"dataset": d, "run": run, "config": name, **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "sequential_runs.csv"), index=False)
    order = {n: i for i, (n, _, _) in enumerate(SEQUENTIAL_CONFIGS)}
    cols = ["certified", "certified_and_failing", "not_certifiable", "mean_graded", "both_if_certified",
            "sens_if_certified", "spec_if_certified"]
    sm = (res.groupby(["dataset", "config"])[cols].mean().reset_index()
          .assign(_o=lambda f: f["config"].map(order)).sort_values(["dataset", "_o"]).drop(columns="_o"))
    worst = res.groupby(["dataset", "config"])["certified_and_failing"].max().rename("worst_run_failing")
    sm = sm.merge(worst.reset_index(), on=["dataset", "config"])
    sm.to_csv(os.path.join(a.out, "sequential.csv"), index=False)
    txt = ("SITE PROTOCOL v2 WITH PLANNED LOOKS (graded patients at each look; 'plan' splits delta_sens = "
           "delta_spec = 0.10 evenly over the looks, 'naive' reruns the one-look rule; stop at the first "
           "CERTIFIED or NOT CERTIFIABLE; " + ("sites drawn with replacement, judged on the whole pool"
           if getattr(a, "with_replacement", False) else "judged on the patients not graded")
           + f"; mean over runs of {a.draws} draws)\n"
           + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "sequential.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


def cmd_guarantee(a) -> int:
    """guaranteed_recalibration for every run on every dataset."""
    rng = np.random.default_rng(20261213)
    rows = []
    for d, runs in per_patient_sets(a).items():
        for run, per in sorted(runs.items()):
            y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
            for n in GUARANTEE_N:
                for r in guaranteed_recalibration(y, s, n, a.draws, rng, a.target, a.delta):
                    rows.append({"dataset": d, "run": run, **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "guarantee_runs.csv"), index=False)
    sm = (res.groupby(["dataset", "n_pos", "method"])
          [["sens", "p_sens_ge_target", "spec", "spec_sd", "p_both", "guaranteed"]].mean().reset_index())
    sm.to_csv(os.path.join(a.out, "guarantee.csv"), index=False)
    txt = (f"SENSITIVITY-GUARANTEED SITE CUTOFF (a site grades n of its referable patients; Weibull placement vs "
           f"the order-statistic bound P(sens >= {a.target}) >= {1 - a.delta:.2f}; judged on the site's other "
           f"patients; mean over runs of {a.draws} draws)\n" + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "guarantee.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


def collect_predictions(runs_dir: str, mbrset_root: str) -> pd.DataFrame:
    """exp_cv/predictions.csv's layout (run, arm, seed, part, file, patient, eye, gradable,
    truth, p) rebuilt from each run's saved phone scores (predictions_val_mixed.csv,
    predictions_mixed.csv), for arms not scored by patient_cutoff.py."""
    from metadata_model import load_table, target_vector
    from patient_rule import photo_frame
    table = load_table(mbrset_root, "mbrset")[0].assign(file=lambda d: d["file"].astype(str)).set_index("file")
    parts = []
    for f in sorted(glob.glob(os.path.join(runs_dir, "fold*", "seed*", "predictions_*mixed.csv"))):
        name = os.path.basename(f)
        if name not in ("predictions_val_mixed.csv", "predictions_mixed.csv"):
            continue
        run = os.path.dirname(f)
        seed = int(re.search(r"seed(\d+)", run).group(1))
        h = pd.read_csv(f, dtype={"file": str})
        t = table.reindex(h["file"]).reset_index()
        fr = photo_frame(t, target_vector(t, "dr_referable"), h["p_dr_referable"].to_numpy(dtype=float))
        fr.insert(0, "part", "val" if name.startswith("predictions_val") else "test")
        fr.insert(0, "seed", seed)
        fr.insert(0, "arm", "mixed")
        fr.insert(0, "run", run)
        parts.append(fr)
    if not parts:
        raise SystemExit(f"[fatal] no predictions_(val_)mixed.csv under {runs_dir}/fold*/seed*")
    return pd.concat(parts, ignore_index=True)


def cmd_collect(a) -> int:
    pred = collect_predictions(a.runs, a.mbrset_root)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pred.to_csv(a.out, index=False)
    print(f"[done] {len(pred)} photo rows from {pred['run'].nunique()} runs -> {a.out}")
    return 0


COMPARE_COLS = ("auroc", "oracle_spec_0.85", "sens_0.85", "spec_0.85", "sens_em", "spec_em")


def compare_arms(base: pd.DataFrame, new: pd.DataFrame, folds: Sequence[int] = (0,)) -> pd.DataFrame:
    """Paired by run (same fold and seed): new arm minus base arm, per dataset and metric, with
    the number of runs where the new arm is higher. Datasets in both tables only."""
    b = base[base["fold"].isin(folds)].copy()
    n = new[new["fold"].isin(folds)].copy()
    norm = lambda d: d.split(" (")[0]
    b["ds"], n["ds"] = b["dataset"].map(norm), n["dataset"].map(norm)
    m = b.merge(n, on=["ds", "fold", "seed"], suffixes=("_base", "_new"))
    rows = []
    for ds, g in m.groupby("ds", sort=False):
        for c in COMPARE_COLS:
            if f"{c}_base" not in g or f"{c}_new" not in g:
                continue
            d = g[f"{c}_new"] - g[f"{c}_base"]
            rows.append({"dataset": ds, "metric": c, "runs": int(d.notna().sum()),
                         "base": float(g[f"{c}_base"].mean()), "new": float(g[f"{c}_new"].mean()),
                         "delta": float(d.mean()), "new_higher": int((d > 0).sum())})
    return pd.DataFrame(rows)


def cmd_compare(a) -> int:
    base, new = pd.read_csv(a.base), pd.read_csv(a.new)
    res = compare_arms(base, new, tuple(a.folds))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res.to_csv(a.out, index=False)
    spread = {}
    for name, t in (("base", base[base["fold"].isin(a.folds)]), ("new", new[new["fold"].isin(a.folds)])):
        per_ds = t.groupby("dataset")["sens_0.85"].mean()
        spread[name] = (float(per_ds.min()), float(per_ds.max()))
    txt = (f"ARM COMPARISON (paired by fold and seed; folds {list(a.folds)})\n" + res.round(4).to_string(index=False)
           + f"\nshipped-cutoff sensitivity across datasets: base {spread['base'][0]:.3f}-{spread['base'][1]:.3f}, "
             f"new {spread['new'][0]:.3f}-{spread['new'][1]:.3f}")
    print(txt)
    with open(os.path.splitext(a.out)[0] + ".txt", "w") as f:
        f.write(txt + "\n")
    return 0


def cmd_extras(a) -> int:
    rng = np.random.default_rng(20261211)
    os.makedirs(a.out, exist_ok=True)
    bg = referral_by_grade(a)
    bg.to_csv(os.path.join(a.out, "referral_by_grade.csv"), index=False)
    print("REFERRED AT THE SHIPPED 0.85 CUTOFF, BY WORST ICDR GRADE (mean over runs)\n"
          + bg.round(3).to_string(index=False) + "\n", flush=True)
    sets = per_patient_sets(a)
    rec = []
    for d, runs in sets.items():
        for run, per in sorted(runs.items()):
            y, s = per["truth"].to_numpy(dtype=int), per["score"].to_numpy(dtype=float)
            for n in LOCAL_N:
                for t in TARGETS:
                    rec.append({"dataset": d, "run": run, **local_recalibration(y, s, n, t, a.draws, rng)})
    rec = pd.DataFrame(rec)
    os.makedirs(a.out, exist_ok=True)
    rec.to_csv(os.path.join(a.out, "local_recalibration_runs.csv"), index=False)
    rs = (rec[rec["draws"] > 0].groupby(["dataset", "target", "n_pos"])
          [["sens", "sens_sd", "spec", "spec_sd", "p_both"]].mean().reset_index())
    rs.to_csv(os.path.join(a.out, "local_recalibration.csv"), index=False)
    ens = pd.DataFrame(ensemble_rows(a))
    ens.to_csv(os.path.join(a.out, "ensemble_devices.csv"), index=False)
    cols = ["auroc", "sens_0.85", "spec_0.85", "sens_0.875", "spec_0.875", "oracle_spec_0.85",
            "sens_em", "spec_em", "sens_rate", "spec_rate"]
    es = ens.groupby("dataset", sort=False)[[c for c in cols if c in ens.columns]].mean()
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        txt = "\n".join(["REFERRED AT THE SHIPPED 0.85 CUTOFF, BY WORST ICDR GRADE (mean over runs)",
                         bg.round(3).to_string(index=False), "",
                         "LOCAL RECALIBRATION (a site grades n of its referable patients and sets its own "
                         f"cutoff; mean over runs of {a.draws} draws)", rs.round(3).to_string(index=False), "",
                         "SEED-ENSEMBLE DEVICES (one per fold: mean of its five seeds; mean over folds)",
                         es.round(3).to_string()])
    print(txt)
    with open(os.path.join(a.out, "extras.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen cross-validation models on unseen cameras.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--dataset", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--checkpoints", default="ck_cv_mixed/fold*/seed*.pt")
    s.add_argument("--runs", default="exp_cv_mixed")
    s.add_argument("--mbrset-root", required=True)
    s.add_argument("--check-photos", type=int, default=64)
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--num-workers", type=int, default=8)
    s.add_argument("--device", default="auto")
    s.add_argument("--tta", action="store_true", help="average over the training flips")
    s.add_argument("--out", required=True)
    sp = sub.add_parser("score-phone")
    sp.add_argument("--checkpoints", default="ck_cv_mixed/fold*/seed*.pt")
    sp.add_argument("--runs", default="exp_cv_mixed")
    sp.add_argument("--mbrset-root", required=True)
    sp.add_argument("--batch-size", type=int, default=64)
    sp.add_argument("--num-workers", type=int, default=8)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--tta", action="store_true")
    sp.add_argument("--out", required=True)
    z = sub.add_parser("analyze")
    z.add_argument("--atlas", default="exp_atlas")
    z.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    z.add_argument("--runs", default="exp_cv_mixed")
    z.add_argument("--brset-root", default=None)
    z.add_argument("--skip-check", action="store_true",
                   help="not the REPORT 10.19 runs: skip reproducing their primary result")
    z.add_argument("--out", default="exp_atlas/atlas")
    e = sub.add_parser("extras")
    e.add_argument("--atlas", default="exp_atlas")
    e.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    e.add_argument("--draws", type=int, default=200)
    e.add_argument("--out", default="exp_atlas/extras")
    b = sub.add_parser("budget")
    b.add_argument("--atlas", default="exp_atlas")
    b.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    b.add_argument("--draws", type=int, default=200)
    b.add_argument("--target", type=float, default=0.85)
    b.add_argument("--out", default="exp_atlas/budget")
    q = sub.add_parser("guarantee")
    q.add_argument("--atlas", default="exp_atlas")
    q.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    q.add_argument("--draws", type=int, default=200)
    q.add_argument("--target", type=float, default=0.85)
    q.add_argument("--delta", type=float, default=0.10)
    q.add_argument("--out", default="exp_atlas/guarantee")
    o = sub.add_parser("protocol")
    o.add_argument("--atlas", default="exp_atlas")
    o.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    o.add_argument("--draws", type=int, default=200)
    o.add_argument("--version", type=int, choices=(1, 2), default=1)
    o.add_argument("--out", default="exp_atlas/protocol")
    gt = sub.add_parser("gating")
    gt.add_argument("--atlas", default="exp_atlas")
    gt.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    gt.add_argument("--out", default="exp_atlas/gating")
    dv = sub.add_parser("devices")
    dv.add_argument("--atlas", default="exp_atlas")
    dv.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    dv.add_argument("--tta-atlas", default=None, help="the TTA atlas (exp_atlas_tta, with phone/predictions.csv)")
    dv.add_argument("--draws", type=int, default=1000)
    dv.add_argument("--out", default="exp_atlas/devices")
    sq = sub.add_parser("sequential")
    sq.add_argument("--atlas", default="exp_atlas")
    sq.add_argument("--cv-predictions", default="exp_cv/predictions.csv")
    sq.add_argument("--draws", type=int, default=200)
    sq.add_argument("--phone-pooled", action="store_true",
                    help="only the phone, every patient once per seed (pooled out-of-fold test patients)")
    sq.add_argument("--with-replacement", action="store_true",
                    help="draw each site's patients with replacement and judge on the whole pool (no judging noise)")
    sq.add_argument("--out", default="exp_atlas/sequential")
    k = sub.add_parser("collect")
    k.add_argument("--runs", required=True)
    k.add_argument("--mbrset-root", required=True)
    k.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True, help="atlas_runs.csv of the reference arm")
    c.add_argument("--new", required=True, help="atlas_runs.csv of the new arm")
    c.add_argument("--folds", type=int, nargs="+", default=[0])
    c.add_argument("--out", default="exp_atlas/compare/compare.csv")
    a = ap.parse_args(argv)
    return {"score": cmd_score, "analyze": cmd_analyze, "extras": cmd_extras, "budget": cmd_budget,
            "guarantee": cmd_guarantee, "protocol": cmd_protocol, "compare": cmd_compare,
            "sequential": cmd_sequential, "gating": cmd_gating, "devices": cmd_devices,
            "collect": cmd_collect, "score-phone": cmd_score_phone}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
