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

    python site_calibrate.py --patients site_sample.csv --look 1   # columns: score, referable
    python site_calibrate.py --photos device_photos.csv --look 1   # patient, eye, gradable, p, truth

(the default plan, 400 then 800 graded patients; see below).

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
NOT CERTIFIABLE when even the 90 % upper bound of specificity at the sample's own
85 %-sensitivity point is below 0.825.

The scores must be the device's patient scores: rule A, each eye's gradable photos
averaged, the worse eye (``--photos`` computes it from photo rows). The sample must be a
random draw from the site's screened patients; the guarantees assume it.

The 0.20 bound holds for ONE decision. "Grade more and rerun" makes it sequential, and every
rerun is another chance to certify a failing camera. So a site that may need more than one
look declares a PLAN before grading: the cumulative numbers of graded patients at which it
will look (at most K looks), e.g. 200, 400, 800. Each look then spends an equal share of the
budget, delta_sens / K and delta_spec / K (Bonferroni), and

    python site_calibrate.py --patients sample_400.csv --plan 200,400,800 --look 2

P(certified at any look while failing a target) <= delta_sens + delta_spec = 0.20 still holds,
whatever happens between looks, provided the look points are fixed in advance (or depend only on
how many referable patients have been graded) and the site stops at the first CERTIFIED or
NOT CERTIFIABLE. Stopping early for NOT CERTIFIABLE never raises the risk. At the plan's last
look the answer is CERTIFIED, NOT CERTIFIABLE or NOT CERTIFIED (plan used up); there is no
"grade more". ``--plan none`` makes one decision (K = 1), as the tool did before.

The default plan is 400, 800 (two looks, delta 0.05 each), the author's choice of 11 December
2026: grade 400 random patients and run ``--look 1``; unless that certifies or refuses, grade
to 800 and run ``--look 2``. A site may declare another plan, before grading.

Simulated on every atlas camera and a 1,285-patient phone site (REPORT §10.21, "Planned looks"): judged
on the site's whole population, planned sites were certified while failing at most 0.052 of the time,
and rerunning the one-look rule at each look 2.4 to 3.4 times as often. No plan dominates: against a
fixed 800, 200/400/800 stops early where the camera has headroom (APTOS, 294 patients on average) and
certifies less where it does not (Nikon 83 % against 95 %, DDR 41 % against 66 %, the phone 52 % against
85 %); 400/800 sits in between.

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
DEFAULT_PLAN = (400, 800)               # the author's choice, 11 December 2026 (REPORT §10.21)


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


def min_referable(target: float = TARGET_SENS, delta: float = DELTA_SENS) -> int:
    """The fewest referable patients for which the sensitivity guarantee exists (target**n <= delta):
    15 at delta 0.10, 19 at 0.05, 21 at 0.10 / 3."""
    n = max(1, int(math.ceil(math.log(delta) / math.log(target))) - 1)
    while guaranteed_order(n, target, delta) < 1:
        n += 1
    return n


def calibrate(score: np.ndarray, referable: np.ndarray, target_sens: float = TARGET_SENS,
              target_spec: float = TARGET_SPEC, delta_sens: float = DELTA_SENS,
              delta_spec: float = DELTA_SPEC, looks: int = 1, look: int = 1) -> Dict[str, object]:
    """The decision for one site's graded sample (one score and one 0/1 grade per patient), at
    look ``look`` of a plan of ``looks`` declared before grading; each look spends
    delta_sens / looks and delta_spec / looks."""
    if not 1 <= look <= looks:
        raise ValueError(f"look {look} is outside a plan of {looks} look(s)")
    ds, dp = delta_sens / looks, delta_spec / looks
    last = look == looks and looks > 1
    s, y = np.asarray(score, dtype=float), np.asarray(referable, dtype=float)
    ok = np.isfinite(s) & np.isfinite(y)
    s, y = s[ok], y[ok].astype(int)
    pos, neg = s[y == 1], s[y == 0]
    n_pos, n_neg = len(pos), len(neg)
    min_pos = min_referable(target_sens, ds)
    out: Dict[str, object] = {"graded": int(len(s)), "referable": n_pos, "non_referable": n_neg,
                              "referable_rate": float(n_pos / len(s)) if len(s) else float("nan"),
                              "target_sensitivity": target_sens, "target_specificity": target_spec,
                              "looks": looks, "look": look,
                              "confidence_sensitivity": 1 - ds, "confidence_specificity": 1 - dp}

    def not_yet(reason: str, **more) -> Dict[str, object]:
        if last:                                          # the plan is used up: no further look
            out.update(decision="NOT CERTIFIED", reason=reason + f"; this was the plan's last look ({looks})")
        else:
            out.update(decision="GRADE MORE", reason=reason, **more)
        return out

    if n_pos < min_pos:
        out["cutoff"] = None
        rate = n_pos / len(s) if len(s) and n_pos else None
        more = min_pos - n_pos
        return not_yet(f"{n_pos} referable patients graded; the sensitivity guarantee at "
                       f"{1 - ds:.3f} confidence needs at least {min_pos}",
                       more_referable_needed=more,
                       more_patients_needed_approx=(int(math.ceil(more / rate)) if rate else None))
    c, guaranteed = tolerance_cutoff(pos, target_sens, ds)
    assert guaranteed                                   # n_pos >= min_pos always admits the guarantee
    k = int((neg < c).sum())
    spec = k / n_neg if n_neg else float("nan")
    bound = spec_lower_bound(k, n_neg, dp) if n_neg else 0.0
    out.update(cutoff=float(c), sample_sensitivity=float((pos >= c).mean()),
               sample_specificity=float(spec), specificity_lower_bound=float(bound),
               referred_fraction=float((s >= c).mean()))
    if bound >= target_spec:
        plan = f" over the plan's {looks} looks" if looks > 1 else ""
        out.update(decision="CERTIFIED",
                   reason=f"P(sensitivity >= {target_sens}) >= {1 - ds:.3f} at this cutoff, and specificity "
                          f">= {target_spec} at {1 - dp:.1%} confidence (lower bound {bound:.3f}); "
                          f"P(certified while failing a target) <= {delta_sens + delta_spec:.2f}{plan}")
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
    upper = float(beta.ppf(1 - dp, k_hat + 1, n_neg - k_hat)) if n_neg and k_hat < n_neg else 1.0
    out.update(point_cutoff=float(c_hat), point_specificity=float(spec_hat), point_specificity_upper=upper)
    if not n_neg or upper < target_spec:
        out.update(decision="NOT CERTIFIABLE",
                   reason=f"even at the cutoff this sample estimates for sensitivity {target_sens} (no margin), "
                          f"specificity is {spec_hat:.3f} (its {1 - dp:.1%} upper bound {upper:.3f} < "
                          f"{target_spec}): on this camera the ranking does not meet both targets, and grading "
                          f"more will not change that")
        return out
    rate = out["referable_rate"]
    if spec > target_spec:            # the bound is short only for want of non-referable patients
        need = needed_negatives(spec, target_spec, dp)
        return not_yet(f"specificity {spec:.3f} in the sample, but its {1 - dp:.1%} lower bound is "
                       f"{bound:.3f} < {target_spec}",
                       more_non_referable_needed=(need - n_neg) if need else None,
                       more_patients_needed_approx=(int(math.ceil((need - n_neg) / (1 - rate))) if need else None))
    schedule = {int(N): guaranteed_order(int(N), target_sens, ds) - 1 for N in (15, 20, 30, 50, 100, 200)}
    return not_yet(f"with {n_pos} referable patients the sensitivity guarantee lets the cutoff skip only the "
                   f"{guaranteed_order(n_pos, target_sens, ds) - 1} lowest referable score(s) (specificity "
                   f"{spec:.3f} there); the ranking may have room (specificity {spec_hat:.3f}, upper bound "
                   f"{upper:.3f}, at the 85 %-sensitivity point)",
                   guarantee_schedule=schedule)


def simulate_plan(y: np.ndarray, s: np.ndarray, plan: Sequence[int], draws: int, rng: np.random.Generator,
                  split: bool = True, with_replacement: bool = False, **kw) -> Dict[str, object]:
    """Sites drawn from one pool of patients (truth ``y``, rule-A score ``s``), each following
    ``plan``: grade patients in random order and call ``calibrate`` at each cumulative count,
    stopping at the first CERTIFIED or NOT CERTIFIABLE. ``split`` spends the error budget over the
    plan's looks as declared; ``split=False`` reruns the single-decision rule at every look (the
    misuse this module warns against). A certified cutoff is judged on the patients not graded;
    with ``with_replacement`` the site's patients are drawn with replacement instead and the cutoff
    is judged on the whole pool, which is then the site's population exactly (no judging noise,
    and the pool may be smaller than the plan). Returns how often sites are certified, and
    certified while failing a target, and how many patients they grade."""
    from camera_atlas import sens_spec
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    plan = [int(n) for n in plan]
    if sorted(set(plan)) != plan or (not with_replacement and len(y) < plan[-1] + 30):
        return {"plan": "/".join(map(str, plan)), "split": split, "draws": 0}
    K = len(plan)
    cert, fail, futile, graded, at = [], [], [], [], np.zeros(K)
    se, sp = [], []
    for _ in range(draws):
        perm = rng.integers(0, len(y), plan[-1]) if with_replacement else rng.permutation(len(y))
        res, n_used = None, plan[-1]
        for k, n in enumerate(plan, 1):
            pick = perm[:n]
            res = calibrate(s[pick], y[pick], looks=K if split else 1, look=k if split else 1, **kw)
            if res["decision"] in ("CERTIFIED", "NOT CERTIFIABLE"):
                n_used = n
                break
        ok = res["decision"] == "CERTIFIED"
        cert.append(ok); futile.append(res["decision"] == "NOT CERTIFIABLE"); graded.append(n_used)
        if ok:
            at[plan.index(n_used)] += 1
            rest = np.arange(len(y)) if with_replacement else perm[n_used:]
            a, b = sens_spec(y[rest], s[rest], res["cutoff"])
            se.append(a); sp.append(b)
            fail.append(not (a >= kw.get("target_sens", TARGET_SENS) and b >= kw.get("target_spec", TARGET_SPEC)))
        else:
            fail.append(False)
    out = {"plan": "/".join(map(str, plan)), "split": split, "with_replacement": with_replacement, "draws": draws,
           "certified": float(np.mean(cert)), "certified_and_failing": float(np.mean(fail)),
           "not_certifiable": float(np.mean(futile)), "mean_graded": float(np.mean(graded)),
           "both_if_certified": float(1 - np.sum(fail) / np.sum(cert)) if np.any(cert) else float("nan"),
           "sens_if_certified": float(np.mean(se)) if se else float("nan"),
           "spec_if_certified": float(np.mean(sp)) if sp else float("nan")}
    out.update({f"certified_at_{n}": float(at[i] / draws) for i, n in enumerate(plan)})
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
    look = f", look {out['look']} of {out['looks']}" if out.get("looks", 1) > 1 else ""
    lines = [f"SITE CALIBRATION (protocol v2{look}): {out['graded']} graded patients, {out['referable']} referable "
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
    if out["decision"] == "GRADE MORE":
        nxt = out.get("next_look_graded")
        lines.append(f"  next: grade up to {nxt} patients in all and run look {out['look'] + 1}" if nxt else
                     "  a rerun on more patients is a second look: declare a plan (--plan) before grading, or "
                     "the 0.20 risk no longer holds")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Set a new site's cutoff from its own graded sample.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--patients", help="one row per graded patient: score and referable (0/1)")
    src.add_argument("--photos", help="the device's photo rows: patient, eye, gradable, p, truth")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--truth-col", default="referable")
    ap.add_argument("--plan", default=",".join(map(str, DEFAULT_PLAN)),
                    help="the looks declared before grading, as cumulative graded patients (default "
                         f"{','.join(map(str, DEFAULT_PLAN))}); 'none' for a single decision")
    ap.add_argument("--look", type=int, help="which look of --plan this is (1-based); required unless --plan none")
    ap.add_argument("--json", help="also write the decision here")
    a = ap.parse_args(argv)
    plan = None
    if a.plan.strip().lower() == "none":
        if a.look is not None:
            ap.error("--look needs a plan; --plan none makes a single decision")
    elif a.look is None:
        ap.error(f"--look is required: which look of the plan {a.plan} is this? (--plan none for a single decision)")
    else:
        try:
            plan = [int(x) for x in a.plan.split(",")]
        except ValueError:
            ap.error(f"--plan {a.plan!r}: give whole numbers separated by commas")
        if len(plan) < 1 or any(n <= 0 for n in plan) or sorted(set(plan)) != plan:
            ap.error(f"--plan {a.plan!r}: the looks must be increasing patient counts")
        if not 1 <= a.look <= len(plan):
            ap.error(f"--look {a.look} is outside a plan of {len(plan)} look(s)")
    if a.patients:
        t = pd.read_csv(a.patients)
        missing = {a.score_col, a.truth_col} - set(t.columns)
        if missing:
            raise SystemExit(f"[fatal] {a.patients}: missing column(s) {sorted(missing)}")
        score, ref = t[a.score_col].to_numpy(), t[a.truth_col].to_numpy()
    else:
        per = patients_from_photos(pd.read_csv(a.photos))
        score, ref = per["score"].to_numpy(), per["referable"].to_numpy()
    out = calibrate(score, ref, looks=len(plan) if plan else 1, look=a.look or 1)
    if plan:
        out["plan"] = plan
        if out["decision"] == "GRADE MORE":
            out["next_look_graded"] = plan[a.look]
        n_graded = len(score)
        if abs(n_graded - plan[a.look - 1]) > 0.1 * plan[a.look - 1]:
            print(f"[warn] {n_graded} graded rows at look {a.look}, the plan said {plan[a.look - 1]}: "
                  f"the looks must be where the plan put them", file=sys.stderr)
    print(report(out))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
