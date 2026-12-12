# History rewrite, 12 December 2026

The git history of `retinareach` and `disease/systemic-oculomics` was rewritten on 12 December 2026 to
remove files that must not be public:

- `fundus_samples/`: 32 BRSET and mBRSET photographs (PhysioNet credentialed data) and their manifest.
- `exp_retinal_age_v5/explain/explain_grid.png` and `explain_stats.csv`: a Grad-CAM grid of BRSET photographs
  and its per-image table (image IDs and ages).
- `Claude outputs/`: personal paperwork PDFs.

Nothing else changed. Every rewritten commit keeps its author, committer, dates and message (one message had an
abbreviated commit ID updated to the new one), and its files differ from the original only by the removals above.
Commits up to 6d0cda33ac9da5ad736c9fe15b789e38147ce5f8 (the `disease/systemic` tip, 5 September 2026) and every other branch keep their IDs.
The files are now ignored by git (`.gitignore`).

Commit IDs cited before this date (REPORT.md, CHANGELOG.md, job logs, result files, ledgers) refer to the old
history. Each old ID maps to its new one below; the file and data SHA-256 fingerprints in the pre-registrations
are unaffected.

| old commit | new commit | date | subject |
|---|---|---|---|
| 03ecc2b19940 | f9e53897c084 | 2026-12-10 | camera_atlas.py guarantee: a site cutoff with a finite-sample sensitivity guarantee |
| 03fdbd192197 | 0ed7dd4da062 | 2026-09-23 | metadata model |
| 04ee4988282c | c0c2c7c80d42 | 2026-12-10 | external_cutoffs.py: REPORT 10.20 Step 1 (rule A vs B on the CV scores) and the frozen cutoffs |
| 055befa39385 | 04735b8c7a5e | 2026-12-10 | camera_atlas.py extras: referral by worst ICDR grade at the shipped cutoff |
| 093423f0d254 | a79b5cbabdd2 | 2026-10-20 | test + classification |
| 0a3905c2b360 | 33a4b7c1c58d | 2026-11-28 | slurm code |
| 0a44132c04b7 | d5b0adb2ce1f | 2026-11-24 | Reach 2 (across the body): RETFound probe, vessel tests, AI-READI labels |
| 0d063036d844 | 88ee7778aed3 | 2026-12-11 | external_once.py: the once-only Messidor-2 look (REPORT 10.20), with tests |
| 12490ea1ce10 | de40057ea01d | 2026-10-25 | results |
| 130fa169d1cb | 32d81f3a9446 | 2026-10-31 | Phone simulator |
| 146df0893e90 | 8a8994c46b7e | 2026-12-10 | camera_atlas.py budget: --target |
| 15a0989f5174 | 19e439a4e3c1 | 2026-12-11 | Author's decisions: site_calibrate default plan 400/800; the Messidor-2 look is run by the author |
| 1709f2bb2b5e | 67026ebd2fe5 | 2026-12-11 | REPORT 10.20: external_once.py done, dress rehearsal, registration commands |
| 18b0ef752b93 | 8aba6df1a9c4 | 2026-12-10 | REPORT 10.20: draft pre-registration for the once-only Messidor-2 test (not registered) |
| 18c1e38e3978 | 6af02cc487b2 | 2026-12-11 | overnight: final report, section 3.6 precision fixes |
| 1a3765b6e149 | f4d40ba6282e | 2026-11-21 | nm |
| 20bac10ef02b | a4ddb2e58ec2 | 2026-12-09 | CV pre-registration addendum: fold fingerprints, code and job hashes |
| 267ff7250d9a | 2786110e0b79 | 2026-12-01 | phone sim |
| 29e8b7e8ce9c | a9ac7cfd651c | 2026-10-25 | Create list_errors.py |
| 2ac4f7ae048b | b2828f2b2704 | 2026-12-11 | site_calibrate: planned looks (--plan/--look, budget split over the looks); atlas 'sequential' simulation, design fixed before it runs |
| 2ffb44c2c2ec | e07088bed188 | 2026-12-09 | PREREG |
| 316a126e42c4 | 1433e78fcae2 | 2026-12-10 | overnight: draft v1 sections 3.5-7 |
| 325eb399bc9b | 56f9d3e2b704 | 2026-10-03 | n |
| 32d78b90ea73 | 12e38cf4a606 | 2026-12-10 | overnight: draft v4 (protocol v1/v2 results) |
| 335af287e3e6 | 3d23b7ff4267 | 2026-10-19 | Update RUNBOOK.md |
| 3aded4f31dab | 3b63fd8855f9 | 2026-10-16 | BRSET comorbidities |
| 3eed39cc12ae | 6d0f27e73ec6 | 2026-12-10 | camera_atlas.py budget: how a new site should spend a fixed grading budget (Weibull vs rate) |
| 45d8b37ddcb8 | 51b1448cb917 | 2026-11-17 | test sim effect |
| 4b6623fb3580 | 5b58e8975219 | 2026-12-10 | overnight: preliminary morning summary (safety copy) |
| 4b800ecafca7 | 675dd86fc4bb | 2026-12-10 | overnight: review of draft v3 |
| 4c05af560683 | 3eb100adf987 | 2026-12-10 | camera_atlas.py collect: rebuild an arm's phone predictions from its saved scores |
| 4c990b1aadcb | b86a15c57af7 | 2026-12-11 | REPORT 10.21: the default plan's reduction in false certifications, stated exactly (39-56 %) |
| 4f29719c334e | 1d61d6694b7b | 2026-12-11 | overnight: v7 rounding fixes; review of v4-v7 |
| 4f4730451fde | 868ea46782ae | 2026-10-18 | Create RUNBOOK.md |
| 504d1d207b2b | 41f6028f603b | 2026-12-10 | overnight/mixnikon.sbatch: the frozen recipe with BRSET Nikon added to the tabletop pool (fold 0, development) |
| 50f7efc32feb | a1257315d4a6 | 2026-12-11 | simulate_plan --with-replacement: judge certified cutoffs on the site's whole population (post-hoc check, fixed before it runs) |
| 538b37a0a80e | 012a162e5fd2 | 2026-10-25 | fixes to self-calibration |
| 54dc665ad735 | a850a515811e | 2026-09-30 |  j |
| 55913821d4b0 | 53a57d81697b | 2026-12-11 | site_calibrate.py: a new site's cutoff from its own graded sample (certification rule v2) |
| 57e5ee4d68f4 | e3916a9ce6cb | 2026-12-10 | camera_atlas.py protocol: the site-calibration protocol as one fixed decision rule |
| 6065843ff4ac | 766c26d88ada | 2026-12-11 | overnight: assumptions 18-24 |
| 634f2b95e118 | 7487b503f99e | 2026-12-10 | AutoMorph staging: skip photos that cannot be decoded, list them in unreadable.csv |
| 6611265f6664 | 41e08f45a9a8 | 2026-12-11 | REPORT 12: age gap (null), AutoMorph and amendment 1's checks; vessel tests to follow |
| 6fd2d5a54d44 | 41469ad772f9 | 2026-11-03 | full change log update |
| 78d47462e59a | 776f334bb004 | 2026-12-11 | overnight: draft v7 (mixed+Nikon and test-time augmentation results) |
| 79b284552448 | 335e80d25ce8 | 2026-12-11 | AutoMorph M3 feature step on many CPUs (automorph_m3_parallel.py) |
| 7f51ded92835 | b7fd07262996 | 2026-12-11 | REPORT 10.21: planned looks and the whole-cohort phone site (results); does the device need a quality gate |
| 88082f617480 | 65edd3a5b118 | 2026-12-10 | camera_atlas.py: --skip-check for other arms; compare (paired by fold and seed) |
| 8aa5a09c468d | a35d14dd1080 | 2026-12-11 | overnight: final morning summary |
| 8dcdedbd58f3 | 3f17cbf49ea3 | 2026-12-10 | camera_atlas.py extras: local-label recalibration curve and seed-ensemble devices; draft v1 sections 1-2; fact sheet |
| 8e55dfcefcc1 | 6787174d32a3 | 2026-10-31 | gitignore update |
| 8f07368c6be3 | 846327bed445 | 2026-12-10 | overnight: draft v5 (edit pass: glossary, camera-type argument, DDR PDR look) |
| 901a768df66c | 39a892b86b82 | 2026-12-07 | n |
| 906ca7381d6e | dae2823301e3 | 2026-12-11 | REPORT 10.21 and CHANGELOG: the camera atlas and site calibration (development, overnight) |
| 90ef393a7c11 | d0467db26117 | 2026-10-29 | mbrset runs |
| 91338d9771b7 | 02c61497d4bc | 2026-12-11 | camera_atlas gating: does the device need its own quality gate? |
| 949fac013aa4 | 08eb9c86a45f | 2026-12-11 | external_cutoffs.py: --target, default 0.85 (the author's choice for the Messidor-2 plan) |
| 9c29dda29a52 | 1d33a6249e71 | 2026-10-16 | Canon-only cm_* image runs: train_mbrset --camera, "does the photo add to age+sex?", run_brset_cm.sh |
| 9d0ab029359f | d48a316045dc | 2026-12-01 | b |
| 9e6b727c354e | 5b1bebff3a74 | 2026-12-10 | REPORT 10.20: Step 1 result (development): rule A kept on a knife edge |
| 9f03acac3351 | 401c460ea7b3 | 2026-12-11 | Amendment 1 to vessel_prereg.json: erase rim blobs from AutoMorph's disc mask |
| 9f7e7ad3dcef | 015bcb911c86 | 2026-12-11 | camera_atlas devices: does a better ranking buy certifications under the default plan? (design fixed before it runs) |
| a121575ce79a | 1b940f1c091b | 2026-10-31 | Domain shift |
| a2531fdb3398 | 0700884bb548 | 2026-10-04 | dr |
| a476112a9a85 | 1a623f922be8 | 2026-12-10 | camera_atlas.py protocol --version 2: certification with a bounded false-certification rate |
| a61c21df49ff | 7c0bfb59ddae | 2026-12-10 | camera_atlas.py: rate with the clinic's true prevalence, to separate EM's error from the rule's |
| a8c92d27ca47 | 5db0592075af | 2026-12-10 | overnight/mixnikon_eval.sbatch: evaluate and compare arm mixed+Nikon after training |
| ab2033699e5e | 0bc0cfa69234 | 2026-12-09 | Register vessel_prereg.json (status final, dated 2026-12-09) |
| ab37c9af0d58 | efcbab91f044 | 2026-12-10 | overnight: draft v2 (full rewrite after review 1) |
| abd26b63eb07 | 5d3495cdb6fd | 2026-12-11 | REPORT 10.21, CHANGELOG: wording |
| ae430187dd87 | 3475b830a0fd | 2026-12-10 | camera_atlas.py: the frozen cross-validation models on unseen cameras (development) |
| aed5f051fac1 | b138f85ff42c | 2026-12-11 | REPORT 10.20: target 0.85 (author's choice), 'already seen' confirmed; Step 1 rerun at 0.85 |
| b08042d64367 | 3fcfd45848d2 | 2026-12-04 | a |
| b1b53342cb78 | 34f76618ebbf | 2026-12-11 | automorph_disc_rimfix.py: amendment 1 (erase rim blobs, rerun AutoMorph's disc/zone step) |
| b2e86b002250 | 6bdcf3914820 | 2026-12-11 | overnight: settle the open [VERIFY] items |
| b30b58c29bbd | aef3ede64a9a | 2026-10-15 | Add BRSET comorbidity parser + missingness/camera audit (brset_comorbidities.py) |
| b498f6811da1 | 69f876c6c06b | 2026-12-10 | overnight: review of draft v2 |
| b8f08ee8fa40 | 0e156295ed72 | 2026-12-10 | overnight: drafts of the REPORT 10.21 and CHANGELOG entries |
| b964b5466b09 | c07b5fd1d210 | 2026-11-28 | s |
| bd18b24b5332 | 8febe13d3417 | 2026-12-11 | overnight: CROSS_CAMERA_REPORT.md, the final cross-camera report (draft v8) |
| c0ce63f44234 | a4ac7c7d6946 | 2026-10-16 | Metadata baselines for the BRSET comorbidity targets (cm_*), one-camera filter |
| c123fc0910af | e474813f6abf | 2026-10-17 | week 1 code |
| c644b39ab856 | 31a04c0e1e2a | 2026-09-28 | retinareach |
| c6ebe65ee289 | d766a46ba886 | 2026-12-10 | overnight: atlas figure (shipped-cutoff sensitivity and specificity vs oracle, per camera) |
| c769e106ad2b | d5206c0aabaf | 2026-12-11 | camera_novelty.py: can the device tell it is on an unfamiliar camera? (design fixed before it runs) |
| c7705c5d5c65 | 94cba74fd912 | 2026-12-11 | REPORT 10.21: under the site protocol, ensembles and test-time flips buy certifications |
| d27ad9c50390 | e753689238cc | 2026-12-10 | camera_atlas.py: --tta (the four training flips) and score-phone; overnight/tta.sbatch |
| d7246f10cf99 | 9391b628e09f | 2026-10-16 | brset_comorbidities: vocabulary from the first lab-box audit, brain_any group, report fixes |
| d74ea62353c9 | d1abcab9a01e | 2026-10-12 | Add four-way DR / macular edema classifier (train_dr_edema.py, run_dr_edema.sh) |
| d77ae07647a1 | 708fc6670f03 | 2026-12-10 | overnight: assumptions 15-17 |
| d7fae03f4ace | ce13df9d7669 | 2026-12-10 | overnight: assumptions 12-14 |
| da48178f60a0 | daf61e2b80ef | 2026-10-03 | retina reach on thershold |
| dc4f18e234d6 | 704de5d9291d | 2026-11-20 | phone_sim improvements and reach 2 work |
| e250c9c28628 | bb2d3125ac85 | 2026-10-13 | synthesize datstes comparison |
| e604e54fb996 | 98610aa35a4e | 2026-09-26 | retinareach making |
| e6dffcea01db | 11cb43bb1e06 | 2026-12-10 | overnight: draft v6 (figure, prevalence-error result, DDR citation) |
| e86370df82ce | bd6da07144c4 | 2026-12-11 | camera_atlas sequential --phone-pooled: a 1,291-patient phone site (pooled out-of-fold), design fixed before it runs |
| e917e98fab76 | 87559e5c7e9c | 2026-10-17 | build the per-1,000 outcome and matched-pair summaries, and point vessel ablation at the hypertension checkpoints. |
| ed2cea4eb8ec | 74e403b8eafa | 2026-12-01 | v |
| f01fc2877fb5 | 86e6e8a8b136 | 2026-12-10 | overnight: draft v1 section 3 (camera atlas) |
| f41073336d10 | d5415f66994d | 2026-12-10 | overnight: draft v3 |
| f51afb405fb7 | 5989eb1a8ca6 | 2026-12-09 | Amend the CV pre-registration (REPORT 10.19): point-estimate bar |
| f6b2cdfbc4af | a09fe749304b | 2026-12-11 | REPORT 10.21: camera novelty fails its reading (the trunk hardly sees the camera) |
| f77721832c7e | 7ef07dddd987 | 2026-12-10 | CV result (REPORT 10.19): referable DR passes, IDx-DR's definition fails |
| f82d60f36df9 | 8faa65890765 | 2026-12-11 | overnight: review of the final version |
| fe6e1d58cc7d | fa73ba40fccb | 2026-10-03 | Update REPORT.md |
