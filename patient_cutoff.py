#!/usr/bin/env python3
"""
patient_cutoff.py
=================
The per-patient referral cutoff for the models trained on phone photos (phone-only,
mixed, mixed_sim: ``train_phone_ceiling.py``), re-set on their saved checkpoints -- no
retraining, no new split, every photo kept::

    python patient_cutoff.py --runs exp_phone_ceiling exp_phone_mixed exp_phone_mixed_sim \\
        --out exp_patient_cutoff              # GPU, minutes: scores each run's phone val + test photos
    python patient_cutoff.py --from-predictions exp_patient_cutoff/predictions.csv \\
        --out exp_patient_cutoff              # the rules again from the saved photo scores, no GPU

Why
---
The model scores photos, but the referral is decided per patient: refer if any
gradable photo reaches the cutoff. The cutoff in use (``photo``) was set on single
photos -- the highest at which 85 % of the validation split's referable PHOTOS reach
it. A patient brings four photos (two per eye), so a healthy patient has four chances
to be flagged and a referable one four chances to be caught: per patient the
sensitivity overshoots the target (0.89 against 0.85) and the specificity falls to
0.72-0.77, although the photo ranking allows 0.87-0.90 at 0.85 sensitivity (five
seeds, REPORT §10.14). The cutoff answers a question about photos; the device is
judged on patients.

The fix: set the cutoff where the decision is made, on validation PATIENTS. Nothing
else changes -- same models, same photos (every gradable photo still counts, any of
them can trigger a referral), same validation split (no training photo given up) --
and the number of patients behind the cutoff is the same as before in substance: the
validation split's 101 referable photos come from 36 referable patients, and a
patient's photos rise and fall together.

Rules (all on referable DR, truth = referable in any photo; every cutoff from the
phone validation split, these models' home camera, unless stated)
---------------------------------------------------------------------------------
photo             the cutoff in use: any gradable photo >= the photo-level cutoff stored
                  in the checkpoint (``referral_outcomes.py``'s rule; the reference)
patient           primary of the 28 November run. The same decision -- any gradable photo >= the cutoff, i.e.
                  the patient's highest photo -- with the cutoff placed on validation
                  patients so that on average ``--target-sens`` of NEW referable
                  patients reach it (:func:`cutoff_at`: the Weibull plotting position,
                  ``(1 - target) * (n + 1)``-th lowest referable patient score,
                  interpolated; the plain "highest cutoff the validation patients
                  pass" rule falls ~1 point short on new patients at n = 36)
patient_eye_mean  each eye's gradable photos averaged, the worse eye: the patient's
                  repeat photos of one eye read as one measurement; cutoff as above.
                  PRE-REGISTERED PRIMARY (29 November, REPORT §10.16) for the next
                  unseen test, arm ``mixed`` (``--primary`` / ``--primary-arm``)
patient_crossfit  the primary rule with every labelled phone patient informing the
                  cutoff: the test patients in ``--folds`` patient folds (stratified by
                  truth, ``--repeats`` random assignments, averaged); each fold judged
                  by a cutoff set on the validation patients plus the OTHER folds, so
                  no patient is judged by a cutoff its own label helped set
patient_at_<s>    the primary rule placed at a higher validation sensitivity ``s``
                  (``--margins``): what a safety margin on sensitivity costs in
                  specificity
oracle_spec       per aggregation, the specificity where the TEST patients' own ROC
                  crosses the target sensitivity: the best any cutoff could do on these
                  patients (it reads their labels: a ceiling, not a device)

Phone labels set these cutoffs, as they set the photo cutoff and trained these models:
reference lines on the camera ladder, never the label-free RetinaReach device
(``patient_rule.py`` re-sets that one's cutoffs on tabletop patients).

Checks written beside the results (rescoring only): the re-scored test photos against
the scores each run saved (``predictions_<model>.csv``); the stored photo cutoff
recomputed from the re-scored validation photos; the ``photo`` rule's patient counts
against the run's own ``referral.csv``.

Outputs (``--out``): ``predictions.csv`` (one row per photo x split x run), ``checks.csv``,
``cutoff.csv`` (one row per arm x seed x rule) and ``cutoff_summary.txt`` (mean over seeds,
seeds meeting both IDx-DR targets, each rule paired against ``photo``).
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
from metadata_model import threshold_at_sensitivity  # noqa: E402
from patient_rule import oracle_spec, patient_scores, photo_frame, refer  # noqa: E402

PRIMARY = "dr_referable"
# Fixed 29 November 2026, before any model was trained on the lockbox split (REPORT §10.16):
# the rule and the arm the next unseen phone test is judged by. 28 November's run judged
# "patient" (pass --primary patient to read it the way it was read).
PREREGISTERED = "patient_eye_mean"
PREREGISTERED_ARM = "mixed"
QUANTILES = ("weibull", "plain")
RUNS = ("exp_phone_ceiling", "exp_phone_mixed", "exp_phone_mixed_sim")
ORDER = ("photo", "patient", "patient_eye_mean", "patient_crossfit")


# --------------------------------------------------------------------------- #
# The cutoff
# --------------------------------------------------------------------------- #
def cutoff_at(y: np.ndarray, s: np.ndarray, target_sens: float, quantile: str = "weibull") -> float:
    """The cutoff for ``target_sens`` from labelled scores ``(y, s)`` (one per patient).

    ``weibull``: the ``(1 - target_sens)`` quantile of the referable scores at the
    Weibull plotting position, ``(1 - target_sens) * (n + 1)`` in rank, interpolated
    between neighbours. A new referable patient's score falls below the k-th lowest of
    n with probability k / (n + 1), so this cutoff misses ``1 - target_sens`` of new
    referable patients on average. ``plain``: the highest cutoff at which these
    patients reach ``target_sens`` (``metadata_model.threshold_at_sensitivity``, the
    trainer's photo rule), which on new patients falls short of the target by about
    ``(1 - target_sens) / n`` -- a point of sensitivity at n = 36."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = np.isfinite(s) & ~pd.isna(y)
    y, s = y[ok].astype(int), s[ok]
    if not (y == 1).any():
        return float("nan")
    if quantile == "plain":
        return float(threshold_at_sensitivity(y, s, target_sens))
    if quantile != "weibull":
        raise ValueError(f"quantile {quantile!r}; known: {QUANTILES}")
    return float(np.quantile(s[y == 1], 1.0 - target_sens, method="weibull"))


def _labelled(per: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """(truth, score) of the patients that can set or be judged by a cutoff: a
    gradable photo (else a retake) and a grade."""
    ok = per["gradable"].astype(bool) & per["truth"].notna() & per["score"].notna()
    return per.loc[ok, "truth"].astype(int).to_numpy(), per.loc[ok, "score"].to_numpy(dtype=float)


def patient_cutoff(per: pd.DataFrame, target_sens: float, quantile: str = "weibull") -> float:
    """:func:`cutoff_at` on one row per patient (``patient_rule.patient_scores``)."""
    return cutoff_at(*_labelled(per), target_sens, quantile)


def fold_ids(y: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    """A fold per patient, stratified by truth: each class dealt round-robin after a shuffle."""
    out = np.empty(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        out[idx] = np.arange(len(idx)) % folds
    return out


def crossfit_flags(yv: np.ndarray, sv: np.ndarray, yt: np.ndarray, st: np.ndarray, fold: np.ndarray,
                   target_sens: float, quantile: str = "weibull") -> Tuple[np.ndarray, List[float]]:
    """One fold assignment of the test patients: each fold flagged at the cutoff set on
    the validation patients plus the other folds. Returns (flags, the folds' cutoffs)."""
    flag, cuts = np.zeros(len(yt), dtype=bool), []
    for k in np.unique(fold):
        out = fold == k
        c = cutoff_at(np.concatenate([yv, yt[~out]]), np.concatenate([sv, st[~out]]), target_sens, quantile)
        flag[out] = st[out] >= c
        cuts.append(c)
    return flag, cuts


def crossfit(per_val: pd.DataFrame, per_test: pd.DataFrame, target_sens: float, folds: int = 5,
             repeats: int = 20, seed: int = 0, quantile: str = "weibull") -> Dict[str, float]:
    """The cutoff set on the validation patients plus every test fold but one, applied
    to that fold; pooled over the folds and averaged over ``repeats`` fold assignments.
    No test patient's own label touches the cutoff that judges it."""
    yv, sv = _labelled(per_val)
    yt, st = _labelled(per_test)
    if not (yt == 1).any() or not (yt == 0).any():
        return {}
    rng = np.random.default_rng(seed)
    sens, spec, refd, thr = [], [], [], []
    for _ in range(repeats):
        flag, cuts = crossfit_flags(yv, sv, yt, st, fold_ids(yt, folds, rng), target_sens, quantile)
        thr += cuts
        sens.append(flag[yt == 1].mean())
        spec.append(1.0 - flag[yt == 0].mean())
        refd.append(flag.mean())
    return {"sensitivity": float(np.mean(sens)), "specificity": float(np.mean(spec)),
            "referred": float(np.mean(refd)), "threshold": float(np.mean(thr)),
            "sens_sd_repeats": float(np.std(sens)), "spec_sd_repeats": float(np.std(spec)),
            "patients": int(len(yt))}


def _in_sample(per: pd.DataFrame, threshold: float) -> Tuple[float, float]:
    """Sensitivity and specificity of ``threshold`` on the patients that set it."""
    y, s = _labelled(per)
    if threshold != threshold or not len(y):
        return float("nan"), float("nan")
    f = s >= threshold
    return (float(f[y == 1].mean()) if (y == 1).any() else float("nan"),
            float(1.0 - f[y == 0].mean()) if (y == 0).any() else float("nan"))


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
def rule_specs(target_sens: float, margins: Sequence[float]) -> List[Tuple[str, str, str, float]]:
    """(rule, aggregation, calibration, validation sensitivity) for every fixed-cutoff rule."""
    out = [("photo", "any", "photo", target_sens), ("patient", "any", "val", target_sens),
           ("patient_eye_mean", "eye_mean", "val", target_sens)]
    out += [(f"patient_at_{m:g}", "any", "val", float(m)) for m in margins if m != target_sens]
    return out


def evaluate(pred: pd.DataFrame, target_sens: float = 0.85, target_spec: float = 0.825,
             margins: Sequence[float] = (0.875, 0.90), folds: int = 5, repeats: int = 20,
             n_boot: int = 1000, quantile: str = "weibull") -> pd.DataFrame:
    """``pred``: one row per photo (:func:`rescore`). Per arm x seed, every rule's cutoff
    from the validation patients (``photo``: the stored photo cutoff) and its outcome on
    the test patients."""
    need = {"arm", "seed", "part", "patient", "eye", "gradable", "truth", "p", "photo_threshold"}
    if need - set(pred.columns):
        raise ValueError(f"predictions lack columns {sorted(need - set(pred.columns))}")
    rows = []
    for (arm, seed), d in pred.groupby(["arm", "seed"], sort=False):
        val, test = d[d["part"] == "val"], d[d["part"] == "test"]
        if val.empty or test.empty:
            raise ValueError(f"{arm} seed {seed}: needs val and test photos (have {sorted(d['part'].unique())})")
        photo_thr = d["photo_threshold"].unique()
        if len(photo_thr) != 1:
            raise ValueError(f"{arm} seed {seed}: {len(photo_thr)} different photo cutoffs")
        aggs = {"any", "eye_mean"}
        pv = {a: patient_scores(val, a) for a in aggs}
        pt = {a: patient_scores(test, a) for a in aggs}
        orc = {a: oracle_spec(pt[a], target_sens) for a in aggs}
        base = {"arm": arm, "seed": int(seed)}
        for rule, agg, cal, t in rule_specs(target_sens, margins):
            thr = float(photo_thr[0]) if cal == "photo" else patient_cutoff(pv[agg], t, quantile)
            o = refer(pt[agg], thr, n_boot, int(seed)) if thr == thr else {}
            vs, vp = _in_sample(pv[agg], thr)
            sens, spec = o.get("sensitivity", float("nan")), o.get("specificity", float("nan"))
            rows.append({**base, "rule": rule, "aggregation": agg, "calibration": cal, "cal_sens": t,
                         "threshold": thr, "val_sensitivity": vs, "val_specificity": vp,
                         **{k: v for k, v in o.items() if k not in ("sensitivity", "specificity", "sens_ci",
                                                                    "spec_ci")},
                         "sensitivity": sens, "specificity": spec,
                         "sens_lo": o.get("sens_ci", [np.nan] * 2)[0], "sens_hi": o.get("sens_ci", [np.nan] * 2)[1],
                         "spec_lo": o.get("spec_ci", [np.nan] * 2)[0], "spec_hi": o.get("spec_ci", [np.nan] * 2)[1],
                         "oracle_spec": orc[agg],
                         "meets_targets": bool(sens >= target_sens and spec >= target_spec)})
        cf = crossfit(pv["any"], pt["any"], target_sens, folds, repeats, int(seed), quantile)
        sens, spec = cf.get("sensitivity", float("nan")), cf.get("specificity", float("nan"))
        rows.append({**base, "rule": "patient_crossfit", "aggregation": "any",
                     "calibration": f"val + {folds - 1}/{folds} of test", "cal_sens": target_sens, **cf,
                     "oracle_spec": orc["any"], "meets_targets": bool(sens >= target_sens and spec >= target_spec)})
    return pd.DataFrame(rows)


def _rule_order(r: str) -> Tuple[int, str]:
    return (ORDER.index(r) if r in ORDER else len(ORDER), r)


def summarise(res: pd.DataFrame, checks: Optional[pd.DataFrame], target_sens: float, target_spec: float,
              quantile: str = "weibull", primary: str = PREREGISTERED, primary_arm: str = PREREGISTERED_ARM) -> str:
    fmt = lambda v: f"{v:.3f}" if abs(v) <= 1 else f"{v:.1f}"
    seeds = sorted(res["seed"].unique().tolist())
    lines = [f"PER-PATIENT CUTOFF, referable DR in any eye, phone test split (seeds {seeds}; targets "
             f"sens >= {target_sens}, spec >= {target_spec}; meet = seeds meeting both)",
             "photo = the cutoff in use (set on validation PHOTOS; refer if any gradable photo reaches it). "
             "patient = the same decision, the cutoff set on validation PATIENTS "
             f"({quantile} quantile: on average {target_sens} of new referable patients reach it). "
             "patient_eye_mean = each eye's photos averaged, the worse eye, cutoff the same way. "
             "patient_crossfit = the patient rule with the validation patients plus the other test folds "
             "setting each fold's cutoff (no patient judged by a cutoff its own label set). "
             "patient_at_<s> = the patient rule placed at validation sensitivity s. "
             "val_sens / val_spec = the cutoff on the validation patients that set it (in-sample). "
             f"oracle_spec = specificity where the test patients' own ROC crosses sensitivity {target_sens} "
             "(a ceiling, not a device). per1000 = per 1,000 phone patients screened."]
    cols = ["threshold", "val_sensitivity", "val_specificity", "sensitivity", "specificity", "referred",
            "per1000_missed", "per1000_unnecessary", "oracle_spec"]
    for arm, r in res.groupby("arm", sort=False):
        g = r.groupby("rule", sort=False)
        t = g[[c for c in cols if c in r.columns]].mean()
        t.insert(0, "seeds", g["seed"].nunique())
        t["meet"] = g["meets_targets"].sum().astype(int)
        t = t.loc[sorted(t.index, key=_rule_order)]
        lines += [f"\n--- {arm} ---", t.to_string(float_format=fmt)]
        base = r[r["rule"] == "photo"].set_index("seed")[["sensitivity", "specificity"]]
        pr = []
        for rule, q in r.groupby("rule", sort=False):
            if rule == "photo":
                continue
            dlt = q.set_index("seed")[["sensitivity", "specificity"]] - base
            pr.append({"rule": rule, **{f"d_{c[:4]}": dlt[c].mean() for c in ("sensitivity", "specificity")},
                       "d_spec_min": dlt["specificity"].min(), "d_spec_max": dlt["specificity"].max(),
                       "spec_up_seeds": int((dlt["specificity"] > 0).sum()), "seeds": int(dlt["specificity"].notna().sum())})
        if pr:
            p = pd.DataFrame(pr).set_index("rule")
            p = p.loc[sorted(p.index, key=_rule_order)]
            lines += [f"each rule minus photo, paired by seed (same patients):", p.to_string(float_format=lambda v: f"{v:+.3f}")]
        if primary in set(r["rule"]):
            q = r[r["rule"] == primary]
            se, sp = q["sensitivity"].mean(), q["specificity"].mean()
            tag = " (the pre-registered arm)" if arm == primary_arm else ""
            lines.append(f"PRIMARY {primary}{tag}: mean sensitivity {se:.3f}, specificity {sp:.3f} -> "
                         f"{'meets' if se >= target_sens and sp >= target_spec else 'does not meet'} both targets "
                         f"({int(q['meets_targets'].sum())}/{len(q)} seeds meet both, reported, not judged)")
        per_seed = r[r["rule"].isin(["photo", primary])].pivot_table(
            index="seed", columns="rule", values=["tp", "fn", "fp", "tn"], aggfunc="first")
        if len(per_seed) and {"photo", primary} <= set(per_seed.columns.get_level_values(1)):
            lines.append(f"per seed, patients TP / FN / FP / TN: photo -> {primary}")
            for s, row in per_seed.iterrows():
                cnt = lambda rule: " / ".join(str(int(row[(k, rule)])) if row[(k, rule)] == row[(k, rule)] else "-"
                                              for k in ("tp", "fn", "fp", "tn"))
                lines.append(f"  seed {s}: {cnt('photo')}  ->  {cnt(primary)}")
    if checks is not None and len(checks):
        c = checks
        lines += ["\nCHECKS (re-scored photos against what each run saved):",
                  f"  test photos re-scored vs the run's predictions file: max |difference| "
                  f"{c['test_max_abs_diff'].max():.2e} over {int(c['test_photos'].sum())} photos; "
                  f"files matched in {int(c['test_files_match'].sum())}/{len(c)} runs",
                  f"  photo cutoff recomputed on the re-scored validation photos vs the stored one: max |difference| "
                  f"{c['photo_cutoff_abs_diff'].max():.2e}",
                  f"  photo rule's patient counts = the run's referral.csv in "
                  f"{int(c['photo_counts_match'].sum())}/{int(c['photo_counts_match'].notna().sum())} runs"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Checkpoints -> photo scores (GPU)
# --------------------------------------------------------------------------- #
def run_dirs(dirs: Sequence[str]) -> List[Tuple[str, dict]]:
    """(run dir, results.json) for each ``train_phone_ceiling.py`` run: a run dir itself
    or every ``seed<n>/`` of a sweep."""
    out = []
    for d in dirs:
        found = [d] if os.path.isfile(os.path.join(d, "results.json")) else sorted(
            os.path.dirname(f) for f in glob.glob(os.path.join(d, "seed*", "results.json"))
            if re.fullmatch(r"seed\d+", os.path.basename(os.path.dirname(f))))
        if not found:
            raise SystemExit(f"[fatal] {d}: no results.json and no seed*/results.json")
        for r in found:
            with open(os.path.join(r, "results.json")) as f:
                res = json.load(f)
            if "model" not in res or "ckpt" not in res.get("args", {}):
                raise SystemExit(f"[fatal] {r}/results.json is not a train_phone_ceiling.py run")
            out.append((r, res))
    return out


def rescore(dirs: Sequence[str], root: Optional[str] = None, device: str = "auto", batch_size: int = 32,
            num_workers: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Each run's own checkpoint on its own phone validation and test photos (the
    run's ``split_handheld.csv``), as trained. Returns (photo rows, checks)."""
    import torch
    from torch.utils.data import DataLoader
    from brset_dataset import load_any
    from fundus_utils import seed_everything, seed_worker
    from metadata_model import load_table
    from referral_outcomes import eye_table, patient_outcomes
    from retinareach import build_from_checkpoint
    from train_mbrset import pick_device, splits_from_file
    from train_retinareach import MultiTargetDataset, predict
    seed_everything(0, deterministic=True)               # TF32 off, as every trainer scores
    dev = pick_device() if device == "auto" else torch.device(device)
    tables: Dict[Tuple[str, str], tuple] = {}
    photos, checks = [], []
    for run, res in run_dirs(dirs):
        a, arm = res["args"], res["model"]
        seed, ds_name = int(a.get("seed", 0)), a.get("dataset", "mbrset")
        droot = root or a["root"]
        if (droot, ds_name) not in tables:
            tables[(droot, ds_name)] = (load_table(droot, ds_name)[0], load_any(droot, ds_name)["images_dir"])
        table, img_dir = tables[(droot, ds_name)]
        ck_path = a["ckpt"]
        if not os.path.isfile(ck_path):
            raise SystemExit(f"[fatal] {run}: checkpoint {ck_path} not found (run from the directory the sweep ran in)")
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        net = build_from_checkpoint(ck).to(dev).eval()
        k = net.targets.index(PRIMARY)
        size = int(ck["config"].get("image_size", a.get("image_size", 384)))
        split = splits_from_file(table, os.path.join(run, "split_handheld.csv"))
        photo_thr = float(ck["thresholds"]["trained"][PRIMARY])
        target_sens = float(a.get("target_sens", 0.85))
        scored = {}
        for part in ("val", "test"):
            ds = MultiTargetDataset(split[part], img_dir, net.targets, "val", size)
            dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            worker_init_fn=seed_worker, pin_memory=dev.type == "cuda")
            q = predict(net, dl, dev)[:, k]
            y = ds.label_array()[:, k]
            scored[part] = (ds, q, y)
            f = photo_frame(ds.df, y, q)
            for col, v in (("part", part), ("seed", seed), ("arm", arm), ("run", run)):
                f.insert(0, col, v)
            f["photo_threshold"] = photo_thr
            photos.append(f)
        # checks: same photos and scores as the run saved; the stored cutoff reproduced
        ds, q, _ = scored["test"]
        chk = {"arm": arm, "seed": seed, "run": run, "test_photos": len(ds), "test_files_match": False,
               "test_max_abs_diff": float("nan"), "photo_cutoff_abs_diff": float("nan"),
               "photo_counts_match": np.nan}
        saved_p = os.path.join(run, f"predictions_{arm}.csv")
        if os.path.exists(saved_p):
            saved = pd.read_csv(saved_p, dtype={"file": str})
            chk["test_files_match"] = set(saved["file"]) == set(ds.df["file"].astype(str))
            m = saved.set_index("file")[f"p_{PRIMARY}"].reindex(ds.df["file"].astype(str)).to_numpy()
            chk["test_max_abs_diff"] = float(np.nanmax(np.abs(m - q))) if np.isfinite(m).any() else float("nan")
        vds, vq, vy = scored["val"]
        ok = ~np.isnan(vy)
        chk["photo_cutoff_abs_diff"] = abs(threshold_at_sensitivity(vy[ok].astype(int), vq[ok], target_sens)
                                           - photo_thr)
        saved_r = os.path.join(run, "referral.csv")
        if os.path.exists(saved_r):
            ref = pd.read_csv(saved_r)
            ref = ref[(ref["model"] == arm) & (ref["rule"] == PRIMARY)
                      & ((ref["cutoff"] == "photo") if "cutoff" in ref else True)]
            if len(ref):
                pr = pd.DataFrame({"file": ds.df["file"].astype(str), "patient": ds.df["patient"].astype(str),
                                   f"p_{PRIMARY}": q, f"threshold_{PRIMARY}": photo_thr})
                mine = patient_outcomes(eye_table(pr, table, PRIMARY), n_boot=0)
                chk["photo_counts_match"] = all(int(mine[c]) == int(ref[c].iloc[0]) for c in ("tp", "fn", "fp", "tn"))
        checks.append(chk)
        del net
        print(f"  scored {run}: {arm} seed {seed}, val {len(vds)} / test {len(ds)} photos, "
              f"test max |dp| vs saved {chk['test_max_abs_diff']:.1e}")
    return pd.concat(photos, ignore_index=True), pd.DataFrame(checks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Per-patient referral cutoff for the phone-trained models, "
                                            "re-set on their saved checkpoints.")
    p.add_argument("--runs", nargs="*", default=None, metavar="DIR",
                   help=f"train_phone_ceiling.py sweeps (seed*/) or run dirs to re-score (default: {' '.join(RUNS)})")
    p.add_argument("--from-predictions", nargs="+", default=None, metavar="CSV",
                   help="an earlier run's predictions.csv (one or more, pooled): the rules again, no GPU")
    p.add_argument("--root", default=None, help="override the runs' recorded phone dataset root")
    p.add_argument("--target-sens", type=float, default=0.85)
    p.add_argument("--target-spec", type=float, default=0.825)
    p.add_argument("--quantile", default="weibull", choices=QUANTILES,
                   help="where the patient cutoff sits (weibull: on target for new patients on average)")
    p.add_argument("--margins", type=float, nargs="*", default=[0.875, 0.90],
                   help="higher validation sensitivities to place the primary rule at, for the margin table")
    p.add_argument("--primary", default=PREREGISTERED,
                   help="the rule the summary judges (pre-registered 29 Nov: patient_eye_mean; the 28 Nov run: patient)")
    p.add_argument("--primary-arm", default=PREREGISTERED_ARM, help="the pre-registered arm (mixed)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--out", default="exp_patient_cutoff")
    a = p.parse_args(argv)
    if a.from_predictions and a.runs:
        p.error("give --runs or --from-predictions, not both")
    if a.folds < 2:
        p.error("--folds must be at least 2")
    os.makedirs(a.out, exist_ok=True)
    checks = None
    if a.from_predictions:
        pred = pd.concat([pd.read_csv(f, dtype={"patient": str, "eye": str, "file": str})
                          for f in a.from_predictions], ignore_index=True)
        cpath = os.path.join(os.path.dirname(os.path.abspath(a.from_predictions[0])), "checks.csv")
        checks = pd.read_csv(cpath) if os.path.exists(cpath) else None
    else:
        pred, checks = rescore(a.runs or list(RUNS), a.root, a.device, a.batch_size, a.num_workers)
        pred.to_csv(os.path.join(a.out, "predictions.csv"), index=False)
        checks.to_csv(os.path.join(a.out, "checks.csv"), index=False)
    dup = pred.duplicated(["arm", "seed", "part", "file"])
    if dup.any():
        raise SystemExit(f"[fatal] {int(dup.sum())} photo rows repeat an arm, seed and split (a run given twice?)")
    res = evaluate(pred, a.target_sens, a.target_spec, a.margins, a.folds, a.repeats, a.n_boot, a.quantile)
    res.to_csv(os.path.join(a.out, "cutoff.csv"), index=False)
    txt = summarise(res, checks, a.target_sens, a.target_spec, a.quantile, a.primary, a.primary_arm)
    print(txt)
    with open(os.path.join(a.out, "cutoff_summary.txt"), "w") as f:
        f.write(txt + "\n")
    print(f"\nwrote {a.out}/: cutoff.csv, cutoff_summary.txt"
          + ("" if a.from_predictions else ", predictions.csv, checks.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
