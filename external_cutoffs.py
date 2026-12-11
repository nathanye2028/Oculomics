#!/usr/bin/env python3
"""
external_cutoffs.py
===================
REPORT 10.20, Step 1 (development, on the cross-validation's opened out-of-fold scores):
rule A (DR only) against rule B (either finding) at the plan's validation target, the
decision by the criterion written in 10.20 before Step 1 first ran, and every run's frozen
cutoff for the once-only Messidor-2 test.

The target is 0.85 (``--target``), the author's choice of 11 December 2026. Step 1 first ran
at the draft's 0.875 (exp_external/step1); the criterion picks rule A at either target.

    python external_cutoffs.py --predictions exp_cv/predictions.csv --runs . \\
        --root <mBRSET> --target 0.85 --out exp_external/step1_t085

Rules (per patient; each eye's gradable photos averaged; the worse eye):
  A  score = eye-mean of p_dr_referable; cutoff at the Weibull position for validation
     sensitivity t on the run's validation patients with referable DR.
  B  score = per eye, the larger of the eye-mean p_dr_referable and the eye-mean p_edema;
     cutoff at validation sensitivity t on the validation patients with referable DR or
     edema (IDx-DR's definition).
Endpoints as REPORT 10.19: 1 referable DR, 2 IDx-DR's definition; mean over seeds of the
fold-pooled sensitivity and specificity.

Check first: rule A must reproduce REPORT 10.19's published rows (0.85: 0.8542 / 0.9002 and
0.8435 / 0.9038; 0.875: 0.8816 / 0.8517 and 0.8727 / 0.8557) to 5e-4, or nothing is decided.

Decision (REPORT 10.20): adopt B if, at the target, its endpoint-2 mean sensitivity is higher
than A's and its endpoint-2 mean specificity is at most 0.010 lower; otherwise adopt A.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_verdict import weibull_cutoff  # noqa: E402

TARGETS = (0.85, 0.875)
DECISION_TARGET = 0.85  # the author's choice, 11 December 2026 (the draft had 0.875)
SPEC_MARGIN = 0.010
PUBLISHED = {  # REPORT 10.19 / exp_cv/cv_verdict.csv: (endpoint, target) -> (sens, spec)
    (1, 0.85): (0.8542, 0.9002), (2, 0.85): (0.8435, 0.9038),
    (1, 0.875): (0.8816, 0.8517), (2, 0.875): (0.8727, 0.8557)}


def run_fold_seed(run: str) -> Tuple[int, int]:
    m = re.search(r"fold(\d+)[/\\]seed(\d+)", run)
    if not m:
        raise SystemExit(f"[fatal] {run}: expected .../fold<k>/seed<s>")
    return int(m.group(1)), int(m.group(2))


def patient_rule_scores(photos: pd.DataFrame) -> pd.DataFrame:
    """photos: patient, eye, gradable, p_dr, p_ed -> per patient: gradable, A, B."""
    photos = photos.assign(patient=photos["patient"].astype(str))
    g = photos[photos["gradable"].astype(bool)]
    em = g.groupby(["patient", "eye"])[["p_dr", "p_ed"]].mean()
    per = photos.groupby("patient").agg(gradable=("gradable", "any"))
    per["A"] = em["p_dr"].groupby(level="patient").max().reindex(per.index)
    per["B"] = em.max(axis=1).groupby(level="patient").max().reindex(per.index)
    return per


def truths(labels: pd.DataFrame) -> pd.DataFrame:
    """Per patient: dr (referable DR in any graded photo), edema, idx (cv_verdict.add_idx_truth)."""
    from make_lockbox_split import patient_truth
    labels = labels.assign(patient=labels["patient"].astype(str))
    dr, ed = patient_truth(labels, "dr_referable"), patient_truth(labels, "edema")
    ed = ed.reindex(dr.index)
    idx = np.where((dr == 1) | (ed == 1), 1.0, np.where(dr == 0, 0.0, np.nan))
    return pd.DataFrame({"dr": dr, "edema": ed, "idx": idx}, index=dr.index)


def with_edema(pred: pd.DataFrame, runs_dir_root: str) -> pd.DataFrame:
    """The pooled predictions plus each photo's p_edema from the run's own files."""
    parts = []
    for (run, part), g in pred.groupby(["run", "part"]):
        name = "predictions_val_mixed.csv" if part == "val" else "predictions_mixed.csv"
        f = os.path.join(runs_dir_root, run, name) if not os.path.isabs(run) else os.path.join(run, name)
        if not os.path.isfile(f):
            f = os.path.join(run, name)
        e = pd.read_csv(f, dtype={"file": str})[["file", "p_edema"]]
        m = g.merge(e, on="file", how="left")
        if m["p_edema"].isna().any():
            raise SystemExit(f"[fatal] {run} {part}: {int(m['p_edema'].isna().sum())} photos without p_edema in {f}")
        parts.append(m)
    return pd.concat(parts, ignore_index=True)


def evaluate(pred: pd.DataFrame, tr: pd.DataFrame, targets: Sequence[float] = TARGETS):
    """(rates table, cutoffs table): every rule x target x endpoint, and each run's cutoffs."""
    pred = pred.assign(patient=pred["patient"].astype(str))
    rows, cuts = [], []
    flags: Dict[Tuple[str, float, int], list] = {}
    for run, g in pred.groupby("run"):
        k, s = run_fold_seed(run)
        ph = g.rename(columns={"p": "p_dr", "p_edema": "p_ed"})
        val = patient_rule_scores(ph[ph["part"] == "val"]).join(tr, how="left")
        test = patient_rule_scores(ph[ph["part"] == "test"]).join(tr, how="left")
        for rule, truth_col in (("A", "dr"), ("B", "idx")):
            v = val[val["gradable"].astype(bool) & val[truth_col].notna() & val[rule].notna()]
            for t in targets:
                c = weibull_cutoff(v.loc[v[truth_col] == 1, rule].to_numpy(dtype=float), t)
                cuts.append({"run": run, "fold": k, "seed": s, "rule": rule, "target": t, "cutoff": c,
                             "val_patients": int(len(v)), "val_positives": int((v[truth_col] == 1).sum())})
                fl = (test[rule] >= c).fillna(False)
                flags.setdefault((rule, t, s), []).append(test.assign(flag=fl.to_numpy()))
    for (rule, t, s), parts in flags.items():
        d = pd.concat(parts)
        if d.index.duplicated().any():
            raise SystemExit(f"[fatal] seed {s}: a patient is a test patient in two folds")
        d = d[d["gradable"].astype(bool)]
        for ep, col in ((1, "dr"), (2, "idx")):
            e = d[d[col].notna()]
            y, f = e[col].to_numpy(dtype=int), e["flag"].to_numpy(dtype=bool)
            rows.append({"rule": rule, "target": t, "seed": s, "endpoint": ep, "patients": int(len(e)),
                         "positives": int(y.sum()), "sens": float(f[y == 1].mean()),
                         "spec": float((~f[y == 0]).mean())})
    per_seed = pd.DataFrame(rows)
    per_seed["both"] = (per_seed["sens"] >= 0.85) & (per_seed["spec"] >= 0.825)
    table = (per_seed.groupby(["rule", "target", "endpoint"])
             .agg(patients=("patients", "first"), positives=("positives", "first"), sens=("sens", "mean"),
                  spec=("spec", "mean"), seeds_meeting_both=("both", "sum"))
             .reset_index())
    return table, per_seed, pd.DataFrame(cuts)


def check_reproduction(table: pd.DataFrame, tol: float = 5e-4) -> Dict[str, float]:
    worst = 0.0
    for (ep, t), (se, sp) in PUBLISHED.items():
        r = table[(table["rule"] == "A") & (table["endpoint"] == ep) & np.isclose(table["target"], t)]
        if r.empty:
            raise SystemExit(f"[fatal] rule A, endpoint {ep}, target {t} was not computed")
        worst = max(worst, abs(float(r["sens"].iloc[0]) - se), abs(float(r["spec"].iloc[0]) - sp))
    if worst > tol:
        raise SystemExit(f"[fatal] rule A does not reproduce REPORT 10.19 (largest difference {worst:.4f}); "
                         f"Step 1 is not decided")
    return {"largest_difference": worst}


def decide(table: pd.DataFrame, target: float = DECISION_TARGET, margin: float = SPEC_MARGIN) -> Dict[str, object]:
    def row(rule):
        r = table[(table["rule"] == rule) & (table["endpoint"] == 2) & np.isclose(table["target"], target)]
        return float(r["sens"].iloc[0]), float(r["spec"].iloc[0])
    (sa, pa), (sb, pb) = row("A"), row("B")
    adopt_b = (sb > sa) and (pb >= pa - margin)
    return {"rule": "B" if adopt_b else "A", "target": target, "A_endpoint2": [sa, pa], "B_endpoint2": [sb, pb],
            "criterion": f"B if its endpoint-2 sensitivity is higher than A's and its endpoint-2 specificity "
                         f"is at most {margin} lower, at validation target {target}"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--predictions", default="exp_cv/predictions.csv")
    ap.add_argument("--runs", default=".", help="folder the run paths in --predictions are relative to")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", help="mBRSET root")
    src.add_argument("--labels", help="a label CSV in the mBRSET schema")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=float, default=DECISION_TARGET,
                    help=f"validation target for the decision and the frozen cutoffs (one of {TARGETS})")
    a = ap.parse_args(argv)
    if not any(np.isclose(a.target, t) for t in TARGETS):
        raise SystemExit(f"[fatal] --target must be one of {TARGETS}")
    if a.labels:
        labels = pd.read_csv(a.labels)
    else:
        from metadata_model import load_table
        labels = load_table(a.root, "mbrset")[0]
    pred = pd.read_csv(a.predictions, dtype={"file": str, "patient": str})
    pred = with_edema(pred, a.runs)
    table, per_seed, cuts = evaluate(pred, truths(labels))
    chk = check_reproduction(table)
    dec = decide(table, target=a.target)
    os.makedirs(a.out, exist_ok=True)
    table.to_csv(os.path.join(a.out, "step1_rates.csv"), index=False)
    per_seed.to_csv(os.path.join(a.out, "step1_per_seed.csv"), index=False)
    cuts.to_csv(os.path.join(a.out, "cutoffs_all.csv"), index=False)
    chosen = cuts[(cuts["rule"] == dec["rule"]) & np.isclose(cuts["target"], a.target)]
    chosen.to_csv(os.path.join(a.out, "external_cutoffs.csv"), index=False)
    with open(os.path.join(a.out, "step1_decision.json"), "w") as f:
        json.dump({**dec, "reproduction": chk}, f, indent=2)
    with pd.option_context("display.width", 200):
        txt = "\n".join([
            "REPORT 10.20 STEP 1 (development, on the cross-validation's out-of-fold scores)",
            f"check: rule A reproduces REPORT 10.19 (largest difference {chk['largest_difference']:.5f})", "",
            table.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "",
            f"decision: rule {dec['rule']} ({dec['criterion']}); endpoint 2 at {a.target}: "
            f"A {dec['A_endpoint2'][0]:.4f} / {dec['A_endpoint2'][1]:.4f}, "
            f"B {dec['B_endpoint2'][0]:.4f} / {dec['B_endpoint2'][1]:.4f}",
            f"frozen cutoffs: {a.out}/external_cutoffs.csv ({len(chosen)} runs)"])
    print(txt)
    with open(os.path.join(a.out, "step1.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
