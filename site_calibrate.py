#!/usr/bin/env python3
"""
site_calibrate.py
=================
Set a new site's referral cutoff from its own graded sample, with the guarantees of the
cross-camera report's certification rule (protocol version 2; REPORT §10.21,
``overnight/CROSS_CAMERA_REPORT.md`` §4.4).

The frozen models rank patients well on cameras they never saw, but the cutoff they ship
with does not carry over (0.71 to 0.99 sensitivity across three unseen cameras). So a new
site runs the device on its own patients, has a RANDOM sample of them graded, and gives
this script one score and one grade per graded patient:

    python site_calibrate.py --patients site_sample.csv            # columns: score, referable
    python site_calibrate.py --photos device_photos.csv            # patient, eye, gradable, p, truth

The decision rule, fixed before it was simulated (``camera_atlas.site_protocol_v2``):

1. At least 15 referable patients are needed, the fewest for which the guarantee exists.
2. Cutoff = the order statistic of the referable patients' scores such that, for a new
   referable patient from the same site, P(sensitivity >= 0.85) >= 0.90
   (``camera_atlas.tolerance_cutoff``).
3. CERTIFIED only if the one-sided 90 % Clopper-Pearson lower bound of the graded
   non-referable patients' specificity at that cutoff is >= 0.825.

The cutoff uses only the referable patients, so the specificity bound is valid given it,
and P(certified while failing a target) <= 0.10 + 0.10 = 0.20 on any camera (union bound;
at most 0.112 in simulation). Otherwise the answer is GRADE MORE, with the shortfall, or
NOT CERTIFIABLE when the observed specificity itself is below 0.825.

The scores must be the device's patient scores: rule A, each eye's gradable photos
averaged, the worse eye (``--photos`` computes it from photo rows). The sample must be a
random draw from the site's screened patients; the guarantees assume it.

The 0.20 bound holds for ONE decision. "Grade more and rerun" makes it sequential, and every
rerun is another chance to certify a failing camera. A site should fix its sample size
before grading (the cross-camera simulations suggest 200-800 patients, depending on the
camera), or count each rerun against the error budget (e.g. two looks at delta 0.05 each).

Worked examples on unseen cameras (one frozen device, fold 0 / seed 0, one random sample
each; REPORT §10.21):
- BRSET Nikon, 200 graded: grade more (15 referable, one of them scoring low). 400 graded:
  certified; on the site's other patients 0.961 / 0.891.
- APTOS, 200 graded: certified; 0.912 / 0.905 (the shipped cutoff gave 0.989 / 0.839).
- DDR, 200 graded: grade more. 400 graded: certified; 0.849 / 0.885, a sensitivity miss of
  0.001 inside the guarantee's 10 % risk (the shipped cutoff gave 0.667 / 0.979).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_atlas import MIN_POS_FOR_GUARANTEE, spec_lower_bound, tolerance_cutoff  # noqa: E402

TARGET_SENS, TARGET_SPEC = 0.85, 0.825
DELTA_SENS, DELTA_SPEC = 0.10, 0.10


def needed_negatives(spec: float, target: float = TARGET_SPEC, delta: float = DELTA_SPEC,
                     limit: int = 100_000) -> Optional[int]:
    """The fewest non-referable patients for which a sample showing specificity ``spec`` would
    have its lower bound reach ``target`` (None if spec <= target)."""
    if spec <= target:
        return None
    lo, hi = 1, 1
    while hi <= limit and spec_lower_bound(int(math.floor(spec * hi)), hi, delta) < target:
        lo, hi = hi, hi * 2
    if hi > limit:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if spec_lower_bound(int(math.floor(spec * mid)), mid, delta) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def guaranteed_order(n: int, target: float = TARGET_SENS, delta: float = DELTA_SENS) -> int:
    """The highest order j (1-based) of n referable scores at which the cutoff keeps
    P(sensitivity >= target) >= 1 - delta; 0 if none (``camera_atlas.tolerance_cutoff``)."""
    from scipy.stats import beta
    ok = lambda j: beta.sf(target, n - j + 1, j) >= 1.0 - delta      # falls as j rises
    if n < 1 or not ok(1):
        return 0
    lo, hi = 1, n                       # ok(lo) holds; find the largest such j
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def calibrate(score: np.ndarray, referable: np.ndarray, target_sens: float = TARGET_SENS,
              target_spec: float = TARGET_SPEC, delta_sens: float = DELTA_SENS,
              delta_spec: float = DELTA_SPEC) -> Dict[str, object]:
    """The decision for one site's graded sample (one score and one 0/1 grade per patient)."""
    s, y = np.asarray(score, dtype=float), np.asarray(referable, dtype=float)
    ok = np.isfinite(s) & np.isfinite(y)
    s, y = s[ok], y[ok].astype(int)
    pos, neg = s[y == 1], s[y == 0]
    n_pos, n_neg = len(pos), len(neg)
    out: Dict[str, object] = {"graded": int(len(s)), "referable": n_pos, "non_referable": n_neg,
                              "referable_rate": float(n_pos / len(s)) if len(s) else float("nan"),
                              "target_sensitivity": target_sens, "target_specificity": target_spec,
                              "confidence_sensitivity": 1 - delta_sens, "confidence_specificity": 1 - delta_spec}
    if n_pos < MIN_POS_FOR_GUARANTEE:
        rate = n_pos / len(s) if len(s) and n_pos else None
        more = MIN_POS_FOR_GUARANTEE - n_pos
        out.update(decision="GRADE MORE", cutoff=None,
                   reason=f"{n_pos} referable patients graded; the sensitivity guarantee needs at least "
                          f"{MIN_POS_FOR_GUARANTEE}",
                   more_referable_needed=more,
                   more_patients_needed_approx=(int(math.ceil(more / rate)) if rate else None))
        return out
    c, guaranteed = tolerance_cutoff(pos, target_sens, delta_sens)
    assert guaranteed                                   # n_pos >= 15 always admits the guarantee
    k = int((neg < c).sum())
    spec = k / n_neg if n_neg else float("nan")
    bound = spec_lower_bound(k, n_neg, delta_spec) if n_neg else 0.0
    out.update(cutoff=float(c), sample_sensitivity=float((pos >= c).mean()),
               sample_specificity=float(spec), specificity_lower_bound=float(bound),
               referred_fraction=float((s >= c).mean()))
    if bound >= target_spec:
        out.update(decision="CERTIFIED",
                   reason=f"P(sensitivity >= {target_sens}) >= {1 - delta_sens:.2f} at this cutoff, and specificity "
                          f">= {target_spec} at {1 - delta_spec:.0%} confidence (lower bound {bound:.3f}); "
                          f"P(certified while failing a target) <= {delta_sens + delta_spec:.2f}")
        return out
    # Not certified. Is it the ranking, or the sample size? Judge the ranking at the cutoff the
    # sample estimates for the target sensitivity (Weibull position, no margin), with the
    # sampling error of the non-referable patients: refuse only when specificity there is
    # confidently below the target.
    from scipy.stats import beta
    from cv_verdict import weibull_cutoff
    c_hat = weibull_cutoff(pos, target_sens)
    k_hat = int((neg < c_hat).sum()) if n_neg else 0
    spec_hat = k_hat / n_neg if n_neg else float("nan")
    upper = float(beta.ppf(1 - delta_spec, k_hat + 1, n_neg - k_hat)) if n_neg and k_hat < n_neg else 1.0
    out.update(point_cutoff=float(c_hat), point_specificity=float(spec_hat), point_specificity_upper=upper)
    if not n_neg or upper < target_spec:
        out.update(decision="NOT CERTIFIABLE",
                   reason=f"even at the cutoff this sample estimates for sensitivity {target_sens} (no margin), "
                          f"specificity is {spec_hat:.3f} (its {1 - delta_spec:.0%} upper bound {upper:.3f} < "
                          f"{target_spec}): on this camera the ranking does not meet both targets, and grading "
                          f"more will not change that")
        return out
    rate = out["referable_rate"]
    if spec > target_spec:            # the bound is short only for want of non-referable patients
        need = needed_negatives(spec, target_spec, delta_spec)
        out.update(decision="GRADE MORE",
                   reason=f"specificity {spec:.3f} in the sample, but its {1 - delta_spec:.0%} lower bound is "
                          f"{bound:.3f} < {target_spec}",
                   more_non_referable_needed=(need - n_neg) if need else None,
                   more_patients_needed_approx=(int(math.ceil((need - n_neg) / (1 - rate))) if need else None))
        return out
    schedule = {int(N): guaranteed_order(int(N), target_sens, delta_sens) - 1 for N in (15, 20, 30, 50, 100, 200)}
    out.update(decision="GRADE MORE",
               reason=f"with {n_pos} referable patients the sensitivity guarantee lets the cutoff skip only the "
                      f"{guaranteed_order(n_pos, target_sens, delta_sens) - 1} lowest referable score(s) (specificity "
                      f"{spec:.3f} there); the ranking may have room (specificity {spec_hat:.3f}, upper bound "
                      f"{upper:.3f}, at the 85 %-sensitivity point). Grade more patients and rerun",
               guarantee_schedule=schedule)
    return out


def patients_from_photos(photos: pd.DataFrame) -> pd.DataFrame:
    """Rule A per patient from the device's photo rows (patient, eye, gradable, p, truth)."""
    from patient_rule import patient_scores
    ph = photos.copy()
    if "eye" not in ph.columns:
        ph["eye"] = "file:" + ph.get("file", pd.Series(range(len(ph)))).astype(str)
    if "gradable" not in ph.columns:
        ph["gradable"] = True
    ph["patient"] = ph["patient"].astype(str)
    per = patient_scores(ph, "eye_mean")
    return per[per["gradable"].astype(bool)].rename(columns={"truth": "referable"})


def report(out: Dict[str, object]) -> str:
    lines = [f"SITE CALIBRATION (protocol v2): {out['graded']} graded patients, {out['referable']} referable "
             f"({out['referable_rate']:.1%})", f"decision: {out['decision']}", f"  {out['reason']}"]
    if out.get("cutoff") is not None:
        lines.append(f"  cutoff {out['cutoff']:.4f}: in the sample sensitivity {out['sample_sensitivity']:.3f}, "
                     f"specificity {out['sample_specificity']:.3f} (lower bound {out['specificity_lower_bound']:.3f}), "
                     f"{out['referred_fraction']:.1%} of graded patients referred")
    for k in ("more_referable_needed", "more_non_referable_needed", "more_patients_needed_approx"):
        if out.get(k) is not None:
            lines.append(f"  {k.replace('_', ' ')}: {out[k]}")
    if out.get("guarantee_schedule"):
        lines.append("  referable patients graded -> lowest referable scores the cutoff may skip: "
                     + ", ".join(f"{n} -> {j}" for n, j in out["guarantee_schedule"].items()))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Set a new site's cutoff from its own graded sample.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--patients", help="one row per graded patient: score and referable (0/1)")
    src.add_argument("--photos", help="the device's photo rows: patient, eye, gradable, p, truth")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--truth-col", default="referable")
    ap.add_argument("--json", help="also write the decision here")
    a = ap.parse_args(argv)
    if a.patients:
        t = pd.read_csv(a.patients)
        missing = {a.score_col, a.truth_col} - set(t.columns)
        if missing:
            raise SystemExit(f"[fatal] {a.patients}: missing column(s) {sorted(missing)}")
        score, ref = t[a.score_col].to_numpy(), t[a.truth_col].to_numpy()
    else:
        per = patients_from_photos(pd.read_csv(a.photos))
        score, ref = per["score"].to_numpy(), per["referable"].to_numpy()
    out = calibrate(score, ref)
    print(report(out))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
