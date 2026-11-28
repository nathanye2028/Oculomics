"""
pool_age_folds.py
=================
Pool a cross-fitted retinal age clock: ``train_retinal_age.py --fold K`` runs for
K = 0 .. n_folds-1 (``run_retinal_age.sh`` with ``FOLDS=5``), each fold's TEST
partition only, so every patient appears once and their predicted age comes from
the clock that never trained on them.

The bias correction is the per-fold one the trainer already applied
(``gap_corrected = gap - (a + b*age)``, a/b fit on that fold's healthy VALIDATION
rows, Beheshti et al. 2019). This script checks it worked: among healthy test rows
the gap should no longer depend on age (slope of gap on age, before and after).

    python pool_age_folds.py --dir exp_retinal_age_cf --cond medium_mix

Writes ``<dir>/predictions_oof_<cond>.csv`` (per image: dataset, file, patient,
split, cohort, age, pred_age, gap, gap_corrected, fold, plus metadata; with several
seeds, the per-image mean over seeds and ``n_seeds``) and prints pooled MAE and the
slope check. vessel_associations.py on disease/systemic-oculomics reads the CSV
(``--age-gap``) for the forest plot.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict

import numpy as np
import pandas as pd

_RUN = re.compile(r"^(?P<cond>.+)_fold(?P<fold>\d+)_seed(?P<seed>\d+)\.json$")
NUM = ("age", "pred_age", "gap", "gap_corrected")
INCOMPLETE = 3          # exit code: folds still running (run_retinal_age.sh tells it from an error)


def _preds(rec: dict, json_path: str) -> pd.DataFrame:
    for p in (rec.get("predictions_csv"),
              os.path.join(os.path.dirname(json_path),
                           os.path.basename(json_path)[:-len(".json")] + "_predictions.csv")):
        if p and os.path.isfile(p):
            return pd.read_csv(p)
    raise SystemExit(f"[fatal] predictions CSV of {json_path} not found ({rec.get('predictions_csv')}); "
                     f"copy it next to the JSON")


def pool_seed(runs: Dict[int, tuple]) -> pd.DataFrame:
    n = next(iter(runs.values()))[0].get("n_folds")
    if sorted(runs) != list(range(n)):
        raise SystemExit(f"[fatal] folds present {sorted(runs)}, expected 0..{n - 1}")
    seeds = {r.get("fold_seed") for r, _ in runs.values()}
    if len(seeds) != 1:
        raise SystemExit(f"[fatal] the folds use different fold seeds {seeds}: not one partition")
    frames = []
    for k, (rec, path) in sorted(runs.items()):
        f = _preds(rec, path)
        f = f[f["split"] == "test"].copy()
        f["fold"] = k
        frames.append(f)
    rows = pd.concat(frames, ignore_index=True)
    twice = rows.groupby([rows["dataset"], rows["patient"].astype(str)])["fold"].nunique()
    if twice.max() > 1:
        raise SystemExit(f"[fatal] {int((twice > 1).sum())} patients are tested in two folds")
    return rows


def slope(age, gap) -> float:
    age, gap = np.asarray(age, float), np.asarray(gap, float)
    ok = np.isfinite(age) & np.isfinite(gap)
    return float(np.polyfit(age[ok], gap[ok], 1)[0]) if ok.sum() > 2 and age[ok].std() > 0 else float("nan")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Pool a cross-fitted retinal age clock's fold runs.")
    p.add_argument("--dir", required=True, help="results dir holding <cond>_fold<k>_seed<s>.json")
    p.add_argument("--cond", required=True, help="condition, e.g. medium_mix")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every complete seed")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    by_seed: Dict[int, Dict[int, tuple]] = {}
    for path in glob.glob(os.path.join(a.dir, f"{a.cond}_fold*_seed*.json")):
        m = _RUN.match(os.path.basename(path))
        if not m or m["cond"] != a.cond:
            continue
        with open(path) as f:
            by_seed.setdefault(int(m["seed"]), {})[int(m["fold"])] = (json.load(f), path)
    if not by_seed:
        raise SystemExit(f"[fatal] no {a.cond}_fold<k>_seed<s>.json under {a.dir}")
    if a.seeds:
        missing = [s for s in a.seeds if s not in by_seed]
        if missing:
            raise SystemExit(f"[fatal] no runs for seed(s) {missing}")
        seeds = a.seeds                                       # named: incomplete is an error
    else:
        seeds = []
        for s, runs in sorted(by_seed.items()):
            n = next(iter(runs.values()))[0].get("n_folds")
            if sorted(runs) == list(range(n or 0)):
                seeds.append(s)
            else:
                print(f"[warn] seed {s} incomplete: folds {sorted(runs)} of {n}; not pooled")
        if not seeds:
            print("[info] no seed has every fold finished yet")
            return INCOMPLETE
    pooled = []
    for s in seeds:
        rows = pool_seed(by_seed[s])
        rows["seed"] = s
        pooled.append(rows)
        print(f"seed {s}: {len(rows)} test images, {rows['patient'].nunique()} patients, "
              f"{rows['fold'].nunique()} folds")
    allr = pd.concat(pooled, ignore_index=True)
    meta = [c for c in allr.columns if c not in NUM + ("seed",)]
    if len(seeds) > 1:
        out = allr.groupby(["dataset", "file"], as_index=False).agg(
            **{c: (c, "mean") for c in NUM}, n_seeds=("seed", "nunique"),
            **{c: (c, "first") for c in meta if c not in ("dataset", "file")})
    else:
        out = allr.drop(columns=["seed"])
    for ds, d in out.groupby("dataset"):
        h = d[d["cohort"] == "healthy"]
        pat = h.groupby(h["patient"].astype(str))[["age", "pred_age"]].mean()
        print(f"\n[{ds}] healthy test: MAE {np.abs(h['gap']).mean():.2f} y image-level, "
              f"{np.abs(pat['pred_age'] - pat['age']).mean():.2f} y patient-level (n={len(h)} images, "
              f"{len(pat)} patients)")
        print(f"  bias check, healthy: slope of gap on age {slope(h['age'], h['gap']):+.3f} raw -> "
              f"{slope(h['age'], h['gap_corrected']):+.3f} corrected (should be ~0); mean corrected gap "
              f"{h['gap_corrected'].mean():+.2f}")
        nh = d[d["cohort"] != "healthy"]
        if len(nh):
            print(f"  non-healthy: mean corrected gap {nh['gap_corrected'].mean():+.2f} y "
                  f"({nh['patient'].nunique()} patients)")
    dst = a.out or os.path.join(a.dir, f"predictions_oof_{a.cond}.csv")
    out.to_csv(dst, index=False)
    print(f"\n[info] wrote {dst} ({len(out)} rows): every patient scored once, by a clock that never saw them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
