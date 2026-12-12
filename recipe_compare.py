"""Development comparison of training recipes on the OLD phone split (REPORT §10.17).

The old phone test split is development data since 29 November (§10.16): it chose the
pre-registered rule, so recipe decisions may be made on it, and only there. This reads
``patient_cutoff.py`` prediction files (one row per photo x split x run: patient, eye,
gradable, truth, p) for two or more recipes and reports, per recipe, the numbers the
addendum is decided on, all on the pre-registered score (each eye's gradable photos
averaged, the worse eye):

- ``auroc``     per-patient eye-mean AUROC on the old test split
- ``spec@0.85`` / ``spec@0.90``  specificity where the old test split's own patient ROC
                reaches sensitivity 0.85 / 0.90 (a ceiling for that sensitivity)
- ``rule@0.85`` / ``rule@0.90``  the rule itself: cutoff placed on the validation
                patients (Weibull position) for validation sensitivity 0.85 / 0.90, then
                sensitivity and specificity on the old test split
- ``hard``      of the patients the FIRST recipe misses at rule@0.85 in at least 80 % of
                its seeds (4 of 5), the share of (patient, seed) pairs each recipe catches

and the two verdicts fixed before the development run:

1. adopt the candidate (the second recipe) for the addendum if its mean spec@0.90 is
   higher than the first recipe's and its mean auroc is no more than 0.005 lower;
2. place the lockbox cutoff at validation sensitivity 0.90 instead of 0.85 if the
   adopted recipe's mean spec@0.90 is 0.85 or more.

    python recipe_compare.py --recipe today=exp_patient_cutoff/predictions.csv:mixed \\
        --recipe dev=exp_dev_recipe/predictions.csv:mixed --out exp_dev_recipe/recipe_compare.txt
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metadata_model import _auc  # noqa: E402
from patient_cutoff import _labelled, patient_cutoff  # noqa: E402
from patient_rule import oracle_spec, patient_scores  # noqa: E402

AGG = "eye_mean"
ADOPT_AUROC_SLACK = 0.005
SPEC_BAR_090 = 0.85
HARD_SHARE = 0.8          # 'hard' = missed by the first recipe in >= 80 % of its seeds (4 of 5)


def parse_recipe(spec: str) -> Tuple[str, str, Optional[str]]:
    """``name=path[:arm]`` -> (name, path, arm)."""
    if "=" not in spec:
        raise SystemExit(f"[fatal] --recipe {spec!r}: expected name=path[:arm]")
    name, rest = spec.split("=", 1)
    path, arm = (rest.rsplit(":", 1) if ":" in os.path.basename(rest) else (rest, None))
    return name, path, arm


def load(path: str, arm: Optional[str]) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"patient": str, "file": str})
    need = {"arm", "seed", "part", "patient", "eye", "gradable", "truth", "p"}
    if not need <= set(d.columns):
        raise SystemExit(f"[fatal] {path}: not a patient_cutoff.py predictions file (needs {sorted(need)})")
    if arm is not None:
        d = d[d["arm"] == arm]
    if d.empty or d["arm"].nunique() != 1:
        raise SystemExit(f"[fatal] {path}: name one arm (found {sorted(d['arm'].unique())})")
    return d


def rates(per: pd.DataFrame, cutoff: float) -> Tuple[float, float, pd.Series]:
    """Sensitivity, specificity and the per-patient flag (scored patients only)."""
    y, s = _labelled(per)
    ok = per["gradable"].astype(bool) & per["truth"].notna() & per["score"].notna()
    flag = pd.Series(per.loc[ok, "score"].to_numpy() >= cutoff, index=per.index[ok])
    return float(flag[y == 1].mean()), float((~flag[y == 0]).mean()), flag


def per_seed(d: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, pd.Series]]:
    """One row per seed of the comparison numbers, and each seed's misses at rule@0.85."""
    rows, misses = [], {}
    for seed, g in d.groupby("seed"):
        pv = patient_scores(g[g["part"] == "val"], AGG)
        pt = patient_scores(g[g["part"] == "test"], AGG)
        yt, st = _labelled(pt)
        r = {"seed": int(seed), "auroc": float(_auc(yt, st)),
             "spec@0.85": oracle_spec(pt, 0.85), "spec@0.90": oracle_spec(pt, 0.90),
             "test_patients": int(len(yt)), "test_referable": int(yt.sum())}
        for t in (0.85, 0.90):
            cut = patient_cutoff(pv, t)
            se, sp, flag = rates(pt, cut)
            vse, vsp, _ = rates(pv, cut)
            r.update({f"rule@{t:.2f}_sens": se, f"rule@{t:.2f}_spec": sp,
                      f"rule@{t:.2f}_val_sens": vse, f"rule@{t:.2f}_val_spec": vsp,
                      f"rule@{t:.2f}_meets": bool(se >= 0.85 and sp >= 0.825)})
            if t == 0.85:
                truth = pt.loc[flag.index, "truth"].astype(int)
                misses[int(seed)] = truth[(truth == 1) & ~flag]
        rows.append(r)
    return pd.DataFrame(rows).set_index("seed"), misses


def caught_share(d: pd.DataFrame, hard: Sequence[str]) -> float:
    """Share of (hard patient, seed) pairs flagged at rule@0.85."""
    hits, n = 0, 0
    for seed, g in d.groupby("seed"):
        pv = patient_scores(g[g["part"] == "val"], AGG)
        pt = patient_scores(g[g["part"] == "test"], AGG)
        _, _, flag = rates(pt, patient_cutoff(pv, 0.85))
        for p in hard:
            if p in flag.index:
                hits += int(flag[p]); n += 1
    return hits / n if n else float("nan")


def compare(recipes: List[Tuple[str, pd.DataFrame]]) -> Tuple[pd.DataFrame, List[str]]:
    tables, misses = {}, {}
    for name, d in recipes:
        tables[name], misses[name] = per_seed(d)
    first = recipes[0][0]
    counts = pd.concat(list(misses[first].values())).index.value_counts() if misses[first] else pd.Series(dtype=int)
    min_seeds = max(1, math.ceil(HARD_SHARE * len(misses[first])))
    hard = sorted(counts[counts >= min_seeds].index)
    cols = ["auroc", "spec@0.85", "spec@0.90", "rule@0.85_sens", "rule@0.85_spec", "rule@0.90_sens",
            "rule@0.90_spec", "rule@0.85_val_sens", "rule@0.90_val_sens"]
    summ = []
    for name, d in recipes:
        t = tables[name]
        row = {"recipe": name, "seeds": len(t), **{c: t[c].mean() for c in cols},
               "auroc_min": t["auroc"].min(), "auroc_max": t["auroc"].max(),
               "spec@0.90_min": t["spec@0.90"].min(), "spec@0.90_max": t["spec@0.90"].max(),
               "rule@0.85_meets": int(t["rule@0.85_meets"].sum()), "rule@0.90_meets": int(t["rule@0.90_meets"].sum()),
               "hard_caught": caught_share(d, hard)}
        summ.append(row)
    s = pd.DataFrame(summ).set_index("recipe")
    lines = []
    if len(recipes) >= 2:
        base, cand = recipes[0][0], recipes[1][0]
        d90 = s.loc[cand, "spec@0.90"] - s.loc[base, "spec@0.90"]
        dau = s.loc[cand, "auroc"] - s.loc[base, "auroc"]
        adopt = bool(d90 > 0 and dau >= -ADOPT_AUROC_SLACK)
        lines.append(f"VERDICT 1 (adopt {cand} over {base}): spec@0.90 {s.loc[base, 'spec@0.90']:.3f} -> "
                     f"{s.loc[cand, 'spec@0.90']:.3f} ({d90:+.3f}), auroc {s.loc[base, 'auroc']:.3f} -> "
                     f"{s.loc[cand, 'auroc']:.3f} ({dau:+.3f}): {'ADOPT' if adopt else 'do not adopt'} "
                     f"(needs spec@0.90 up and auroc down by no more than {ADOPT_AUROC_SLACK})")
        chosen = cand if adopt else base
        bar = bool(s.loc[chosen, "spec@0.90"] >= SPEC_BAR_090)
        lines.append(f"VERDICT 2 (lockbox cutoff target): {chosen} spec@0.90 {s.loc[chosen, 'spec@0.90']:.3f} "
                     f"{'>=' if bar else '<'} {SPEC_BAR_090} -> validation sensitivity "
                     f"{'0.90' if bar else '0.85'}")
    lines.append(f"hard patients (missed by {first} at rule@0.85 in >= {min_seeds} of its "
                 f"{len(misses[first])} seeds): {len(hard)}")
    return s, lines + ["", "per seed:"] + [f"--- {n} ---\n" + tables[n].to_string(float_format=lambda v: f"{v:.3f}")
                                         for n, _ in recipes]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", action="append", required=True,
                    help="name=predictions.csv[:arm]; the first is the reference, the second the candidate")
    ap.add_argument("--out", default=None, help="write the report here too (and <stem>.csv)")
    a = ap.parse_args(argv)
    recipes = [(n, load(p, arm)) for n, p, arm in map(parse_recipe, a.recipe)]
    s, lines = compare(recipes)
    head = ("RECIPES on the OLD phone split (development data since 29 Nov), eye-mean score; "
            "auroc / spec@ = old test split's own patient ROC; rule@t = cutoff on validation patients "
            "for validation sensitivity t, judged on the old test split; mean over seeds")
    txt = "\n".join([head, s.to_string(float_format=lambda v: f"{v:.3f}"), ""] + lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(txt + "\n")
        s.to_csv(os.path.splitext(a.out)[0] + ".csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
