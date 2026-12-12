"""The verdict of the pre-registered cross-validation (REPORT §10.19, as amended 9 December).

Reads ``patient_cutoff.py``'s photo predictions for the 25 runs (5 folds x seeds 0-4;
one row per photo x split x run: run, arm, seed, part, file, patient, eye, gradable,
truth, p) and the fold files of ``make_cv_splits.py``. Per run, the pre-registered rule
(``patient_eye_mean``: each eye's gradable photos averaged, the worse eye) gets its cutoff
on that run's validation patients at the Weibull position for validation sensitivity 0.85,
and refers that run's test patients. Each patient is a test patient in exactly one fold,
so per seed the five folds' referrals cover every patient once.

Endpoints (each its own claim), on the mean over seeds of the fold-pooled rates:

1. referable DR: truth = ICDR 2 or worse in any graded photo;
2. IDx-DR's definition: truth = referable DR or edema in any graded photo (1 if either;
   0 if DR is graded not referable and no photo is graded edema; ungraded otherwise);
   the same referrals.

**Pass** if the mean sensitivity is at least 0.85 and the mean specificity at least 0.825
(point estimates). The 95 % interval is reported, not judged: a bootstrap (``--n-boot``
2,000) that resamples each fold's test patients and each fold's validation patients, and
re-places every run's cutoff on its resampled validation patients, so it counts where the
cutoffs land as well as which patients were tested. One resample of a fold serves all
five seeds.

Also reported, not judged: the rule at validation targets 0.875 and 0.90 (an operating
table); the same numbers without the development patients (``--dev-split-file``: the old
split's test patients) and for the lockbox test patients alone (``--lockbox-split-file``);
per seed and per fold; the edema head's per-patient AUROC (``--edema-from-runs``).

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
from patient_rule import patient_scores  # noqa: E402

TARGET_SENS, TARGET_SPEC = 0.85, 0.825
PRIMARY_TARGET = 0.85
REPORTED_TARGETS = (0.875, 0.90)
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


def weibull_cutoff(pos_scores: np.ndarray, target: float) -> float:
    """``patient_cutoff.cutoff_at`` (weibull) from the referable validation scores alone."""
    s = pos_scores[np.isfinite(pos_scores)]
    return float(np.quantile(s, 1.0 - target, method="weibull")) if len(s) else float("nan")


class CV:
    """The 25 runs' patient scores. ``per``: one row per patient (fold, gradable, dr);
    ``test[(k, s)]``: test scores in ``per`` order (NaN outside fold k or without a
    gradable photo); ``val[k]``: fold k's validation patients (truth, scored), and
    ``vscore[(k, s)]`` their scores."""

    def __init__(self, pred: pd.DataFrame, folds: Dict[int, pd.DataFrame], seeds: Sequence[int] = SEEDS):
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
        self.seeds, self.arm = list(seeds), pred["arm"].iloc[0]
        parts, tests, vals, runs = [], {}, {}, []
        for k, fdf in folds.items():
            want_test = set(fdf.loc[fdf["split"] == "test", "patient"].astype(str))
            want_val = set(fdf.loc[fdf["split"] == "val", "patient"].astype(str))
            for s in seeds:
                g = pred[(pred["fold"] == k) & (pred["seed"] == s)]
                if (set(g.loc[g["part"] == "test", "patient"]) != want_test
                        or set(g.loc[g["part"] == "val", "patient"]) != want_val):
                    raise SystemExit(f"[fatal] fold {k} seed {s}: its val/test patients differ from the fold file")
                pv = patient_scores(g[g["part"] == "val"], AGG).sort_index()
                pt = patient_scores(g[g["part"] == "test"], AGG).sort_index()
                okv = pv["gradable"].astype(bool) & pv["truth"].notna() & pv["score"].notna()
                vals[(k, s)] = (pv.loc[okv, "truth"].to_numpy(dtype=int), pv.loc[okv, "score"].to_numpy(dtype=float))
                tests[(k, s)] = pt["score"].where(pt["gradable"].astype(bool))
                runs.append({"fold": k, "seed": s, "run": g["run"].iloc[0]})
                if s == seeds[0]:
                    parts.append(pt[["gradable", "truth"]].rename(columns={"truth": "dr"}).assign(fold=k))
        per = pd.concat(parts).sort_index()
        if per.index.duplicated().any():
            raise SystemExit("[fatal] a patient is a test patient in two folds")
        self.per = per
        self.runs = pd.DataFrame(runs)
        self.fold_pos = {k: np.flatnonzero(per["fold"].to_numpy() == k) for k in folds}
        self.test = {key: v.reindex(per.index).to_numpy(dtype=float) for key, v in tests.items()}
        self.val = vals

    def flags(self, target: float, val_idx: Optional[Dict[int, np.ndarray]] = None) -> Tuple[np.ndarray, Dict]:
        """Referral flags, seeds x patients, and the cutoffs; ``val_idx`` resamples each
        fold's validation patients (indices into that fold's scored validation patients)."""
        F = np.zeros((len(self.seeds), len(self.per)))
        cuts = {}
        for (k, s), sc in self.test.items():
            y, v = self.val[(k, s)]
            if val_idx is not None:
                y, v = y[val_idx[k] % len(y)], v[val_idx[k] % len(v)]
            c = weibull_cutoff(v[y == 1], target)
            cuts[(k, s)] = c
            pos = self.fold_pos[k]
            F[self.seeds.index(s), pos] = np.nan_to_num(sc[pos] >= c, nan=0.0)
        return F, cuts


def add_idx_truth(per: pd.DataFrame, edema: pd.Series) -> pd.DataFrame:
    ed = edema.reindex(per.index)
    idx = np.where((per["dr"] == 1) | (ed == 1), 1.0, np.where(per["dr"] == 0, 0.0, np.nan))
    return per.assign(edema=ed.to_numpy(), idx=idx)


def rates(y: np.ndarray, F: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per seed (rows of ``F``) sensitivity and specificity with patient weights ``w``."""
    pos, neg = w * y, w * (1 - y)
    return (F * pos).sum(1) / pos.sum(), ((1 - F) * neg).sum(1) / neg.sum()


def evaluate(cv: CV, per: pd.DataFrame, subsets: List[Tuple[str, np.ndarray]], targets: Sequence[float],
             n_boot: int, seed: int = BOOT_SEED) -> pd.DataFrame:
    """Point estimates and bootstrap intervals for every endpoint x patient set x target."""
    gradable = per["gradable"].astype(bool).to_numpy()
    truths = {"1 referable DR": per["dr"].to_numpy(dtype=float),
              "2 IDx-DR definition (DR or edema)": per["idx"].to_numpy(dtype=float)}
    cells = [(ep, name, t) for ep in truths for name, _ in subsets for t in targets]
    masks = dict(subsets)

    def score(F_by_t, w):
        out = {}
        for ep, name, t in cells:
            y = truths[ep]
            ok = gradable & np.isfinite(y) & masks[name]
            se, sp = rates(y[ok], F_by_t[t][:, ok], w[ok])
            out[(ep, name, t)] = (se, sp)
        return out

    F0 = {t: cv.flags(t)[0] for t in targets}
    point = score(F0, np.ones(len(per)))
    boots = {c: [] for c in cells}
    rng = np.random.default_rng(seed)
    nval = {k: len(cv.val[(k, cv.seeds[0])][0]) for k in cv.fold_pos}
    for _ in range(n_boot):
        w = np.zeros(len(per))
        for pos in cv.fold_pos.values():
            w += np.bincount(rng.choice(pos, size=len(pos), replace=True), minlength=len(per))
        vidx = {k: rng.integers(0, n, size=n) for k, n in nval.items()}
        Fb = {t: cv.flags(t, vidx)[0] for t in targets}
        for c, (se, sp) in score(Fb, w).items():
            boots[c].append((se.mean(), sp.mean()))
    rows = []
    for c in cells:
        ep, name, t = c
        se, sp = point[c]
        y = truths[ep]
        ok = gradable & np.isfinite(y) & masks[name]
        r = {"endpoint": ep, "patients_set": name, "val_target": t, "patients": int(ok.sum()),
             "positives": int(np.nansum(y[ok])), "sensitivity": float(se.mean()), "specificity": float(sp.mean()),
             "seeds_meeting_both": int(((se >= TARGET_SENS) & (sp >= TARGET_SPEC)).sum()),
             **{f"sens_seed{s}": v for s, v in zip(cv.seeds, se)}, **{f"spec_seed{s}": v for s, v in zip(cv.seeds, sp)}}
        if n_boot:
            b = np.array(boots[c])
            (slo, plo), (shi, phi) = np.percentile(b, 2.5, axis=0), np.percentile(b, 97.5, axis=0)
            r.update({"sens_lo": slo, "sens_hi": shi, "spec_lo": plo, "spec_hi": phi})
        rows.append(r)
    return pd.DataFrame(rows)


def verdict_lines(table: pd.DataFrame) -> List[str]:
    lines = []
    for ep in table["endpoint"].unique():
        r = table[(table["endpoint"] == ep) & (table["patients_set"] == "all patients")
                  & (table["val_target"] == PRIMARY_TARGET)].iloc[0]
        ok = r["sensitivity"] >= TARGET_SENS and r["specificity"] >= TARGET_SPEC
        ci = lambda a, b: f" (95 % interval {r[a]:.3f}-{r[b]:.3f})" if a in r and pd.notna(r.get(a)) else ""
        lines.append(f"ENDPOINT {ep}: sensitivity {r['sensitivity']:.3f}{ci('sens_lo', 'sens_hi')}, specificity "
                     f"{r['specificity']:.3f}{ci('spec_lo', 'spec_hi')}, {r['positives']} of {r['patients']} referable, "
                     f"{r['seeds_meeting_both']}/{len([c for c in r.index if c.startswith('sens_seed')])} seeds meeting "
                     f"both -> {'PASS' if ok else 'FAIL'} (needs mean sensitivity >= {TARGET_SENS} and mean "
                     f"specificity >= {TARGET_SPEC}; the interval is reported, not judged)")
    return lines


def per_fold(cv: CV, per: pd.DataFrame) -> pd.DataFrame:
    F, cuts = cv.flags(PRIMARY_TARGET)
    y = per["dr"].to_numpy(dtype=float)
    ok = per["gradable"].astype(bool).to_numpy() & np.isfinite(y)
    out = []
    for k, pos in cv.fold_pos.items():
        m = np.zeros(len(per), bool)
        m[pos] = True
        m &= ok
        se, sp = rates(y[m], F[:, m], np.ones(int(m.sum())))
        vs = []
        for s in cv.seeds:
            yv, v = cv.val[(k, s)]
            vs.append(float((v[yv == 1] >= cuts[(k, s)]).mean()))
        out.append({"fold": k, "patients": int(m.sum()), "referable": int(y[m].sum()), "sensitivity": se.mean(),
                    "specificity": sp.mean(), "cutoff": np.mean([cuts[(k, s)] for s in cv.seeds]),
                    "val_sensitivity": float(np.mean(vs))})
    return pd.DataFrame(out)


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


def subsets_for(per: pd.DataFrame, dev: Optional[set] = None, lockbox: Optional[set] = None):
    out = [("all patients", np.ones(len(per), bool))]
    if dev is not None:
        out.append(("without the development patients", ~per.index.isin(dev)))
    if lockbox is not None:
        out.append(("lockbox test patients only", per.index.isin(lockbox)))
    return out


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
    cv = CV(pred, read_folds(a.fold_dir))
    per = add_idx_truth(cv.per, patient_truth(labels, "edema"))
    subsets = subsets_for(per, test_patients(a.dev_split_file), test_patients(a.lockbox_split_file))
    table = evaluate(cv, per, subsets, (PRIMARY_TARGET,) + REPORTED_TARGETS, a.n_boot)
    lines = verdict_lines(table)
    pf = per_fold(cv, per)
    ea = edema_auroc(pred, per, cv.seeds) if a.edema_from_runs else None
    fmt = lambda v: f"{v:.3f}"
    head = (f"CROSS-VALIDATION VERDICT (REPORT §10.19, amended 9 December): arm {cv.arm}, {len(cv.fold_pos)} folds x "
            f"seeds {cv.seeds}, rule patient_eye_mean; mean over seeds of fold-pooled rates; 95 % interval from "
            f"{a.n_boot} bootstrap resamples of test and validation patients within folds, cutoffs re-placed; "
            f"{len(per)} patients, {int((~per['gradable'].astype(bool)).sum())} retakes")
    cols = ["endpoint", "patients_set", "val_target", "patients", "positives", "sensitivity", "sens_lo", "sens_hi",
            "specificity", "spec_lo", "spec_hi", "seeds_meeting_both"]
    show = table[[c for c in cols if c in table.columns]]
    seed_cols = [c for c in table.columns if c.startswith(("sens_seed", "spec_seed"))]
    prim = table[(table["patients_set"] == "all patients") & (table["val_target"] == PRIMARY_TARGET)]
    txt = "\n".join([head, "", *lines, "", show.to_string(index=False, float_format=fmt), "",
                     f"per seed (all patients, validation target {PRIMARY_TARGET}):",
                     prim[["endpoint"] + seed_cols].to_string(index=False, float_format=fmt), "",
                     "per fold (referable DR, validation target 0.85, mean over seeds):",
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
