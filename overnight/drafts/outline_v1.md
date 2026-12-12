# Outline v1: Screening for diabetic retinopathy across cameras

Working title: **RetinaReach across cameras: where accuracy is lost when the camera changes, and what to do about it**

Reader: Nathan (author) and a mentor who knows the project; secondarily the source text for the GSEF paper's
generalisation section. Technical, plain, every number traceable to REPORT.md, a results file, or a cited paper.

## 0. Summary (half a page)
- The question: a screening model is only useful if it works on the camera the clinic actually has.
- What is established (mBRSET handheld, cross-validation), and what is not (any camera beyond BRSET Canon + mBRSET phone).
- Tonight's atlas: ranking vs operating point on BRSET Nikon, DDR, APTOS (+ the two trained cameras as reference).
- The three recommendations, ranked.

## 1. The problem: one model, many cameras
- Why handheld/low-cost cameras matter for screening reach (mBRSET context).
- The targets: IDx-DR's pre-specified endpoints (sensitivity 0.85, specificity 0.825) [cite Abràmoff 2018].
- Two separate ways a camera change hurts: (a) the ranking degrades (AUROC, oracle specificity); (b) the scores shift so a fixed cutoff lands at the wrong sensitivity. Plus (c) gradability/quality and (d) label/definition differences between datasets.

## 2. What the project has already established (from REPORT.md; factsheet)
- 2.1 The Canon -> phone gap and where it came from (score compression vs ranking).
- 2.2 What was tried: phone simulator, calibration (AdaBN, shallow), label-free thresholds (em, em2, rate, anchor), training arms (Canon-only, phone-only, mixed, mixed_sim), backbones/resolution.
- 2.3 The per-patient rule and cutoff placement (Weibull), lockbox pass, cross-validation result (primary pass, IDx-DR definition fail; cutoff noise from 30 referable validation patients).
- 2.4 Deployment-stream simulation: what "improving with use" did and did not show.
- 2.5 Open caveats in the project's own words.

## 3. Tonight's camera atlas (new results)
- 3.1 Method: the 25 frozen CV models; datasets and their differences (camera, country, grading, patient structure); metrics; checks (re-scoring matched saved scores; CV primary reproduced).
- 3.2 Results table: per dataset AUROC, sens/spec at the shipped cutoffs (0.85, 0.875), oracle specificity, label-free em/rate, prevalence estimate, score shift.
- 3.3 Reading: how much is ranking loss vs cutoff shift on each camera; does label-free re-thresholding recover the target?
- 3.4 Caveats: development evidence; DDR/APTOS photo-level; grading protocol differences; prevalence differences.

## 4. Diagnosis: where cross-camera accuracy goes
- Ranking (features) vs calibration (operating point) vs quality vs labels, with the evidence for each.

## 5. What to do next, ranked
For each: the evidence, the expected gain, cost (GPU-hours, data, author time), risk, and how it would be tested without spending the Messidor-2 look.
- 5.1 Per-camera operating point (label-free re-thresholding vs a small labelled calibration set).
- 5.2 Training-camera diversity (add Nikon / multi-camera public sets; GDRNet's FundusAug as augmentation).
- 5.3 Edema in the referral rule (REPORT 10.20 rule B).
- 5.4 A per-camera quality gate (AutoMorph rejected 51 % of phone photos; the device has no quality model of its own).
- 5.5 Cutoff stability (more referable validation patients; seed/fold ensembles).
- 5.6 What not to do again (negative results from REPORT).

## 6. How this feeds the Messidor-2 once-only test (REPORT 10.20)
- What the atlas predicts for a tabletop camera the models never saw; whether the draft's "no recalibration" choice is right; what to add as reported-not-judged rows.

## 7. Limitations

## Appendix
- Commands and files (camera_atlas.py, exp_atlas/), job ids, assumptions pointer.
