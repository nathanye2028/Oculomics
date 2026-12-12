# Morning summary (11 December 2026)

**Final file: `overnight/CROSS_CAMERA_REPORT.md`** in `~/Documents/GitHub/Oculomics-retinareach-results`
(branch `retinareach`, pushed). Its summary section stands on its own. Drafts v1-v8 are in
`overnight/drafts/`, the self-reviews in `overnight/REVIEW.md`, all assumptions in `overnight/ASSUMPTIONS.md`.

## The answer in five lines

1. The frozen models **rank** every camera they never saw well enough to pass IDx-DR's targets at a correctly
   placed cutoff (BRSET Nikon, APTOS from India, DDR from China).
2. The cutoff they **ship** with does not travel. Sensitivity lands at 0.96 on Nikon, 0.99 on APTOS and **0.71 on DDR**.
3. Label-free re-setting does not fix that reliably. Model-side changes (seed ensembles, a third training
   camera, test-time augmentation) nudge the ranking by 0.001-0.008 and leave the cutoff where it was.
4. What works is **setting the cutoff at each site from a small graded sample**. Tonight's certification rule
   (version 2) has a provable cap on false certification (20 %; at most 11 % in simulation). It certified
   most APTOS and Nikon sites after 200-800 graded patients, and about 90 % of the certified sites met both
   targets.
5. The Messidor-2 plan's 0.875 target helps on the phone but may spend the specificity margin on a tabletop
   camera. Read report §7 before registering §10.20.

## What I completed

**Experiments** (lab box; development evidence only, no one-look data; Messidor-2 never touched):
- **Camera atlas:** the 25 frozen cross-validation models on BRSET Nikon (2,800 patients), DDR (12,522 photos) and
  APTOS (3,662 photos). Jobs 5214139-41. Checks passed: re-scoring matched saved scores to 2.7e-8, and §10.19's
  primary result was reproduced exactly.
- **Follow-ups:**
  - referral by ICDR grade
  - Nikon false positives against BRSET's other-findings columns
  - local-label recalibration, the grading-budget comparison, and the order-statistic sensitivity guarantee
  - the site-certification protocol, versions 1 and 2
  - `rate` with true and misstated prevalence
  - seed ensembles
  - a look at DDR's missed PDR photos (thumbnails)
- **§10.20 Step 1** (rule A vs B on the CV scores). Reproduced §10.19 to 0.00003. **Rule A was kept, on a knife
  edge:** rule B lost 0.0101 of specificity against 0.010 allowed. Each run's frozen cutoff is in
  `exp_external/step1/` on the box.
- **Training experiment `mixed+Nikon`:** fold 0, 5 seeds, array 5214144, evaluation job 5214227. It gave a small,
  consistent ranking gain on DDR and APTOS, nothing on the phone, and slightly more referrals everywhere.
- **Test-time augmentation** (four flips, 25 runs; job 5214251). Small, very consistent ranking gains (DDR in
  25/25 runs); operating point unchanged.

**Code** (all with tests; 47 tests pass across the new and related files):
- `camera_atlas.py`: subcommands score, score-phone, collect, analyze, extras, budget, guarantee, protocol,
  compare. It refuses Messidor-2. Tests in `tests/test_camera_atlas.py` (22).
- `external_cutoffs.py`: §10.20 Step 1. Tests in `tests/test_external_cutoffs.py` (8).
- Job scripts: `overnight/atlas.sbatch`, `mixnikon.sbatch`, `mixnikon_eval.sbatch`, `tta.sbatch`.
- Figure script: `overnight/figures/make_atlas_figure.py`, producing `overnight/figures/atlas_operating_point.png`.

**Writing:**
- the report: outline, then drafts v1-v8 and the final version, with four review passes
- a 301-fact, line-referenced fact sheet (`overnight/factsheet_sources.md`)
- REPORT.md §10.20 Step 1 result and a new §10.21
- a CHANGELOG entry

All of it is pushed to `retinareach` (about 40 commits since yesterday evening).

**Results files:**
- On the Mac (git-ignored): `overnight/results/`, plus thumbnails in `overnight/results/peek/`.
- On the box: `~/Oculomics/exp_atlas/`, `exp_atlas_tta/`, `exp_atlas_mixnikon/`, `exp_cv_mixnikon/`,
  `ck_cv_mixnikon/`, `exp_external/step1/`.

## Every assumption I made

All are in `overnight/ASSUMPTIONS.md` with reasons. In short:

1. "Optimise across cameras" meant measuring where accuracy is lost, testing fixes and writing a ranked plan.
   The deliverable is the report.
2. No one-look test was spent. Messidor-2 is refused by every script.
3. The models are the 25 frozen CV checkpoints, unchanged. No new models, except the one training experiment.
4. I committed the §10.20 draft as a draft (18b0ef7) so its Step 1 criterion was dated before Step 1 ran.
5. The datasets were chosen as follows:
   - BRSET Nikon is the main new camera. Its 10 patients who also have Canon photos were dropped.
   - DDR and APTOS are scored per photo, with no patient ids and no edema labels.
   - Zenodo-DR7 was skipped because its class mapping couldn't be verified.
   - DeepEyeNet, MM-Retinal and GRAM are not DR-graded sets.
6. Gradability comes from the dataset's own label. Every photo counts as gradable in DDR and APTOS.
7. Referable DR means ICDR 2 or worse everywhere.
8. Operating points come from each run's phone validation patients, except where a row is labelled "oracle".
9. Label-free re-setting uses the project's existing `em` and `rate` methods. No new method was invented for that.
10. I ran §10.20 Step 1 and applied its committed criterion as written.
11. The training experiment is a single fold (0) with five seeds, chosen for time.
12. Not run tonight, on purpose: FundusAug, training on DDR or APTOS, AdaBN, anything on Messidor-2.
13. The site protocol's parameters were fixed before its simulation:
    - delta = 0.10
    - at least 15 referable patients
    - certification at specificity 0.85 for version 1, or a 90 % lower bound at 0.825 for version 2.
14. The site simulations treat each dataset as one site, with no drift and graders who agree with the labels.
15. The Nikon false-positive analysis uses BRSET's own finding columns. I did not look at those photos.
16. Test-time augmentation uses the four training flips, with cutoffs re-placed on augmented validation scores.
17. Protocol version 2 was written after version 1's results. Its error levels (0.10 / 0.10) are my choice.
18. The "overstate the referable rate by 20 %" rule was chosen after seeing its table. It is labelled as a suggestion.
19. The final report lives in `overnight/`. REPORT.md §10.21 and the CHANGELOG entry point to it.
20. The figure uses the validated dataviz palette.
21. I left the vessel study running untouched.

## [VERIFY] and [TODO] left

- **[VERIFY]** DDR's "42 camera types, 147 hospitals": this came from a secondary review. DDR's own README does
  not say. The paper is Li T et al., Inf Sci 2019;501:511-22. (Report §3.1.)
- **[VERIFY]** DDR's 17 % missed PDR photos at full resolution. In thumbnails I saw no laser scars, two or three
  isolated preretinal haemorrhages, and the rest without visible lesions. (Report §3.4.)
- **[VERIFY]** whether DDR's and APTOS's 0-4 grades follow ICDR closely enough for "grade 2 or worse = referable"
  (ASSUMPTIONS 9). This affects their absolute numbers, not the conclusions.
- **[VERIFY]** that this recipe's trainer uses no 90-degree rotations (ASSUMPTIONS 18). The flips are certain.
- **[TODO]** none left in the report.
- Outside the report:
  - **Messidor-2 needs you:** the ADCIS release (for the pairing sheet), plus your confirmation of the §10.20
    "already seen" line.
  - **The vessel study** (Goal 2) is still running:
    - The AutoMorph jobs are 5213737 (mBRSET) and 5213823 (BRSET); segmentation is slow, so expect several more
      hours.
    - The vessel and age-gap test job, 5213824, starts automatically when both succeed.
    - The tmux window `reach2:automorph` watches them.

## The three things to check first

1. **Report §7 (Messidor-2), before you register §10.20.** The atlas says the 0.875 target helps only on the phone.
   On tabletop-like cameras it costs specificity: on Nikon, runs meeting both targets drop from 20 to 16 of 25. I
   suggest 0.85 as the primary, with 0.875 reported, but it's your call. Step 1 also kept rule A by 0.0001. Look
   at that table in §10.20.
2. **Report §4.4, the site-certification protocol.** It's the main recommendation and the most novel piece. Check
   three things:
   - that you are comfortable with version 2 having been written after version 1 failed (it's disclosed);
   - the union-bound argument;
   - that the phone rows are honestly reported as inconclusive (each simulated phone site was too small).
3. **What I pushed to `retinareach`.** Check REPORT.md §10.20 (Step 1 result), the new §10.21, and the CHANGELOG
   entry, to see if they're worded the way you want them on record. Then skim the Nikon finding (§3.4): almost
   all of BRSET's DR-free Nikon photos come from people without diabetes. That changes what "Nikon specificity"
   means.

## Update, 11 December afternoon (after you woke)

The open items were settled as follows.

- **DDR counts:** partly verified. The paper's abstract (Li, Gao, Wang, Guo, Liu, Kang; Inf Sci 2019;501:511-22)
  gives 13,673 photos of 9,598 patients, graded in six classes by seven graders. The 147 hospitals, 23 provinces
  and 42 camera types appear only in papers citing it. The report now says so.
- **DDR's missed PDR photos:** viewed at about 900 px. They are mostly isolated large haemorrhages or disc changes
  without background DR, with three showing no lesion (report §3.4, rewritten).
- **DDR/APTOS grading:** consistent with ICDR per their descriptions; not fully documented in a primary source
  (ASSUMPTIONS 9).
- **No 90-degree rotations:** verified in the code (ASSUMPTIONS 18).
- **Your decisions, recorded in REPORT §10.20:** the target is 0.85, and the "already seen" line is confirmed.
  Step 1 rerun at 0.85 still picks rule A.
- **`external_once.py`** is written, tested, and rehearsed on DDR (§10.20). Messidor-2 now needs only the ADCIS
  release, the counts and the addendum.
