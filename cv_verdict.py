"""The verdict of the pre-registered cross-validation (REPORT §10.19).

Reads ``patient_cutoff.py``'s photo predictions for the 25 runs (5 folds x seeds 0-4;
one row per photo x split x run: run, arm, seed, part, file, patient, eye, gradable,
truth, p) and the fold files of ``make_cv_splits.py``. Per run, the pre-registered rule
(``patient_eye_mean``: each eye's gradable photos averaged, the worse eye) gets its cutoff
on that run's validation patients at the Weibull position for validation sensitivity 0.85,
and refers that run's test patients. Each patient is a test patient in exactly one fold,
so per seed the five folds' referrals cover every patient once.

Endpoints (each its own claim): sensitivity and specificity pooled over the folds per
seed, then the mean over seeds, with a 95 % percentile interval from a patient bootstrap
(``--n-boot`` 2,000 resamples of test patients within each fold; the same resample for
every seed; the 25 models and their cutoffs held fixed).

1. referable DR: truth = ICDR 2 or worse in any graded photo;
2. IDx-DR's definition: truth = referable DR or edema in any graded photo (1 if either;
   0 if DR is graded not referable and no photo is graded edema; ungraded otherwise);
   the same referrals.

Pass with confidence: both lower bounds at the targets (sensitivity 0.85, specificity
0.825). Reported, not judged: the same numbers without the development patients (the old
split's test patients, ``--dev-split-file``), the lockbox test patients alone
(``--lockbox-split-file``), per seed and per fold, and the edema head's per-patient AUROC
(``--edema-from-runs``: each run's saved ``predictions_<arm>.csv``).

    python cv_verdict.py --predictions exp_cv/predictions.csv --fold-dir cv \\
        --root /data/users4/nshaik3/Datasets/mBRSET \\
        --dev-split-file exp_rr_canon/seed0/split_handheld.csv \\
        --lockbox-split-file ~/oc_cutoff/lockbox/split_handheld_lockbox.csv \\
        --edema-from-runs --out exp_cv/cv_verdict.txt
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_lockbox_split import patient_truth  # noqa: E402
from metadata_model import _auc  # noqa: E402
from patient_cutoff import patient_cutoff  # noqa: E402
from patient_rule import patient_scores  # noqa: E402

TARGET_SENS, TARGET_SPEC = 0.85, 0.825
VAL_TARGET = 0.85
AGG = "eye_mean"
FOLDS, SEEDS = 5, (0, 1, 2, 3, 4)
BOOT_SEED = 20261204


def fold_of_run(run: str) -> int:
    m = re.findall(r"fold(\d+)", str(run))
    if not m:
        raise SystemExit(f"[fatal] run {run!r}: no 'fold<k>' in its path")
    return int(m[-1])


def read_folds(fold_dir: str, folds: int = FOLDS) -> Dict[int, pd.DataFrame]:
    out = {}
    for k in range(folds):
        p = os.path.join(fold_dir, f"split_handheld_fold{k}.csv")
        if not os.path.isfile(p):
            raise SystemExit(f"[fatal] missing fold file {p}")
        out[k] = pd.read_csv(p, dtype={"patient": str, "file": str})
    return out


def referrals(pred: pd.DataFrame, folds: Dict[int, pd.DataFrame], seeds: Sequence[int] = SEEDS
              ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per patient (fold, gradable, dr truth, flag_<seed>) and one row per run
    (fold, seed, cutoff, validation sensitivity). Refuses an incomplete or inconsistent set."""
    pred = pred.assign(patient=pred["patient"].astype(str), fold=pred["run"].map(fold_of_run))
    if pred["arm"].nunique() != 1:
        raise SystemExit(f"[fatal] one arm expected, found {sorted(pred['arm'].unique())}")
    have = set(map(tuple, pred[["fold", "seed"]].drop_duplicates().to_numpy()))
    want = {(k, s) for k in folds for s in seeds}
    if have != want:
        raise SystemExit(f"[fatal] incomplete or extra runs: missing {sorted(want - have)}, "
                         f"extra {sorted(have - want)}; no verdict")
    if pred.groupby(["fold", "seed"])["run"].nunique().max() > 1:
        raise SystemExit("[fatal] two runs for one fold and seed")
    base, runs = None, []
    for k, fdf in folds.items():
        want_test = set(fdf.loc[fdf["split"] == "test", "patient"].astype(str))
        want_val = set(fdf.loc[fdf["split"] == "val", "patient"].astype(str))
        for s in seeds:
            g = pred[(pred["fold"] == k) & (pred["seed"] == s)]
            if set(g.loc[g["part"] == "test", "patient"]) != want_test or set(g.loc[g["part"] == "val", "patient"]) != want_val:
                raise SystemExit(f"[fatal] fold {k} seed {s}: its val/test patients differ from the fold file")
            pv = patient_scores(g[g["part"] == "val"], AGG)
            pt = patient_scores(g[g["part"] == "test"], AGG)
            cut = patient_cutoff(pv, VAL_TARGET)
            okv = pv["gradable"].astype(bool) & pv["truth"].notna() & pv["score"].notna()
            vsens = float((pv.loc[okv & (pv["truth"] == 1), "score"] >= cut).mean())
            runs.append({"fold": k, "seed": s, "run": g["run"].iloc[0], "cutoff": cut, "val_sensitivity": vsens})
            t = pt.assign(fold=k, flag=(pt["score"] >= cut) & pt["score"].notna())
            col = t[["fold", "gradable", "truth"]].rename(columns={"truth": "dr"})
            if base is None:
                base = col.copy()
            elif k not in set(base["fold"]):
                base = pd.concat([base, col])
            base.loc[t.index, f"flag_{s}"] = t["flag"].to_numpy()
    base = base.sort_index()
    if base.index.duplicated().any():
        raise SystemExit("[fatal] a patient is a test patient in two folds")
    return base, pd.DataFrame(runs)


def add_idx_truth(per: pd.DataFrame, edema: pd.Series) -> pd.DataFrame:
    ed = edema.reindex(per.index)
    idx = np.where((per["dr"] == 1) | (ed == 1), 1.0, np.where(per["dr"] == 0, 0.0, np.nan))
    return per.assign(edema=ed.to_numpy(), idx=idx)


def rates(y: np.ndarray, F: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per seed (rows of ``F``) sensitivity and specificity with patient weights ``w``."""
    pos, neg = w * y, w * (1 - y)
    return (F * pos).sum(1) / pos.sum(), ((1 - F) * neg).sum(1) / neg.sum()


def endpoint(per: pd.DataFrame, truth: str, mask: pd.Series, seeds: Sequence[int], n_boot: int,
             rng: np.random.Generator) -> Dict[str, object]:
    ok = mask & per["gradable"].astype(bool) & per[truth].notna()
    d = per[ok]
    y = d[truth].to_numpy(dtype=float)
    F = np.vstack([d[f"flag_{s}"].to_numpy(dtype=float) for s in seeds])
    se, sp = rates(y, F, np.ones(len(d)))
    out = {"patients": int(len(d)), "positives": int(y.sum()), "sensitivity": float(se.mean()),
           "specificity": float(sp.mean()), "seed_sens": se, "seed_spec": sp,
           "seeds_meeting_both": int(((se >= TARGET_SENS) & (sp >= TARGET_SPEC)).sum())}
    if n_boot:
        folds = d["fold"].to_numpy()
        groups = [np.flatnonzero(folds == k) for k in np.unique(folds)]
        bs = np.empty((n_boot, 2))
        for b in range(n_boot):
            w = np.zeros(len(d))
            for gi in groups:
                w += np.bincount(rng.choice(gi, size=len(gi), replace=True), minlength=len(d))
            s1, s2 = rates(y, F, w)
            bs[b] = s1.mean(), s2.mean()
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out.update({"sens_lo": float(lo[0]), "sens_hi": float(hi[0]), "spec_lo": float(lo[1]), "spec_hi": float(hi[1])})
    return out


def edema_auroc(pred: pd.DataFrame, per: pd.DataFrame, seeds: Sequence[int]) -> Optional[float]:
    """The edema head, eye-mean per patient, pooled over folds per seed; mean over seeds."""
    vals = []
    test = pred[pred["part"] == "test"].assign(patient=lambda x: x["patient"].astype(str))
    for s in seeds:
        parts = []
        for run, g in test[test["seed"] == s].groupby("run"):
            f = os.path.join(run, f"predictions_{g['arm'].iloc[0]}.csv")
            if not os.path.isfile(f):
                return None
            e = pd.read_csv(f, dtype={"file": str})[["file", "p_edema"]]
            parts.append(g.merge(e, on="file", how="left"))
        d = pd.concat(parts)
        d = d[d["gradable"].astype(bool)]
        sc = d.groupby(["patient", "eye"])["p_edema"].mean().groupby(level=0).max()
        t = per["edema"].reindex(sc.index)
        ok = t.notna() & sc.notna()
        vals.append(_auc(t[ok].astype(int).to_numpy(), sc[ok].to_numpy()))
    return float(np.mean(vals))


def test_patients(path: Optional[str]) -> Optional[set]:
    if not path:
        return None
    d = pd.read_csv(path, dtype={"patient": str})
    return set(d.loc[d["split"] == "test", "patient"])


def verdict(per: pd.DataFrame, runs: pd.DataFrame, seeds: Sequence[int], n_boot: int,
            dev: Optional[set] = None, lockbox: Optional[set] = None, seed: int = BOOT_SEED
            ) -> Tuple[pd.DataFrame, List[str]]:
    rng = np.random.default_rng(seed)
    subsets = [("all patients", pd.Series(True, index=per.index))]
    if dev is not None:
        subsets.append(("without the development patients", ~per.index.isin(dev)))
    if lockbox is not None:
        subsets.append(("lockbox test patients only", pd.Series(per.index.isin(lockbox), index=per.index)))
    rows, lines = [], []
    for ep, truth in (("1 referable DR", "dr"), ("2 IDx-DR definition (DR or edema)", "idx")):
        for name, mask in subsets:
            r = endpoint(per, truth, pd.Series(mask, index=per.index), seeds, n_boot, rng)
            rows.append({"endpoint": ep, "patients_set": name, **{k: v for k, v in r.items() if not k.startswith("seed_")},
                         **{f"sens_seed{s}": v for s, v in zip(seeds, r["seed_sens"])},
                         **{f"spec_seed{s}": v for s, v in zip(seeds, r["seed_spec"])}})
            if name == "all patients":
                ok = r.get("sens_lo", -1) >= TARGET_SENS and r.get("spec_lo", -1) >= TARGET_SPEC
                lines.append(f"ENDPOINT {ep}: sensitivity {r['sensitivity']:.3f} "
                             f"({r.get('sens_lo', float('nan')):.3f}-{r.get('sens_hi', float('nan')):.3f}), "
                             f"specificity {r['specificity']:.3f} ({r.get('spec_lo', float('nan')):.3f}-"
                             f"{r.get('spec_hi', float('nan')):.3f}), {r['positives']} of {r['patients']} referable -> "
                             f"{'PASS WITH CONFIDENCE' if ok else 'NOT SHOWN'} (needs lower bounds >= "
                             f"{TARGET_SENS} and >= {TARGET_SPEC})")
    return pd.DataFrame(rows), lines


def per_fold(per: pd.DataFrame, runs: pd.DataFrame, seeds: Sequence[int]) -> pd.DataFrame:
    out = []
    for k, d in per.groupby("fold"):
        ok = d["gradable"].astype(bool) & d["dr"].notna()
        y = d.loc[ok, "dr"].to_numpy(dtype=float)
        F = np.vstack([d.loc[ok, f"flag_{s}"].to_numpy(dtype=float) for s in seeds])
        se, sp = rates(y, F, np.ones(len(y)))
        r = runs[runs["fold"] == k]
        out.append({"fold": k, "patients": int(ok.sum()), "referable": int(y.sum()), "sensitivity": se.mean(),
                    "specificity": sp.mean(), "cutoff": r["cutoff"].mean(), "val_sensitivity": r["val_sensitivity"].mean()})
    return pd.DataFrame(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="patient_cutoff.py's predictions.csv for the 25 runs")
    ap.add_argument("--fold-dir", required=True, help="make_cv_splits.py's output folder")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="mBRSET root (for the edema grades)")
    src.add_argument("--labels", help="a label CSV in the mBRSET schema")
    ap.add_argument("--dataset", default="mbrset")
    ap.add_argument("--dev-split-file", default=None, help="the old split: its test patients are development data")
    ap.add_argument("--lockbox-split-file", default=None)
    ap.add_argument("--edema-from-runs", action="store_true", help="read p_edema from each run's predictions file")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="write the report here too (and <stem>.csv, <stem>_folds.csv)")
    a = ap.parse_args(argv)
    if a.labels:
        labels = pd.read_csv(a.labels)
    else:
        from metadata_model import load_table
        labels, _ = load_table(a.root, a.dataset)
    labels = labels.assign(patient=labels["patient"].astype(str))
    pred = pd.read_csv(a.predictions, dtype={"patient": str, "file": str})
    folds = read_folds(a.fold_dir)
    per, runs = referrals(pred, folds)
    per = add_idx_truth(per, patient_truth(labels, "edema"))
    table, lines = verdict(per, runs, SEEDS, a.n_boot, test_patients(a.dev_split_file), test_patients(a.lockbox_split_file))
    pf = per_fold(per, runs, SEEDS)
    ea = edema_auroc(pred, per, SEEDS) if a.edema_from_runs else None
    fmt = lambda v: f"{v:.3f}"
    head = (f"CROSS-VALIDATION VERDICT (REPORT §10.19): arm {pred['arm'].iloc[0]}, {len(folds)} folds x seeds "
            f"{list(SEEDS)}, rule patient_eye_mean at validation sensitivity {VAL_TARGET}; mean over seeds of "
            f"fold-pooled rates; 95 % patient-bootstrap interval ({a.n_boot} resamples within folds; models and "
            f"cutoffs fixed); {len(per)} patients, {int((~per['gradable'].astype(bool)).sum())} retakes")
    show = table[["endpoint", "patients_set", "patients", "positives", "sensitivity", "sens_lo", "sens_hi",
                  "specificity", "spec_lo", "spec_hi", "seeds_meeting_both"]]
    seed_cols = [c for c in table.columns if c.startswith(("sens_seed", "spec_seed"))]
    txt = "\n".join([head, "", *lines, "", show.to_string(index=False, float_format=fmt), "",
                     "per seed (all patients):", table[table["patients_set"] == "all patients"][["endpoint"] + seed_cols]
                     .to_string(index=False, float_format=fmt), "", "per fold (referable DR, mean over seeds):",
                     pf.to_string(index=False, float_format=fmt), "",
                     f"edema head, per-patient eye-mean AUROC (mean over seeds): "
                     f"{'not computed' if ea is None else f'{ea:.3f}'}"])
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(txt + "\n")
        stem = os.path.splitext(a.out)[0]
        table.to_csv(stem + ".csv", index=False)
        pf.to_csv(stem + "_folds.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
