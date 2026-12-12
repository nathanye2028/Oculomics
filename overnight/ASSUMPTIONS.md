# Assumptions made overnight (10-11 December 2026)

Each is a decision I made without asking, with the reason. Change any of them in the morning.

## Scope

1. **"Optimize for DR screening across cameras" means:** find where performance is lost when the camera changes, measure it on every labelled DR dataset available, test the fixes the project already has (label-free re-thresholding), and write a ranked plan. The written deliverable is `overnight/CROSS_CAMERA_REPORT.md`, with numbered drafts in `overnight/drafts/`.
2. **No one-look test is spent tonight.** Messidor-2 is the reserved once-only external test (REPORT §10.20), so it is refused by every script I wrote and never scored. Everything measured tonight is development evidence, labelled as such.
3. **The models are the 25 frozen cross-validation checkpoints** (`ck_cv_mixed/fold<k>/seed<s>.pt`, REPORT §10.19), unchanged. They are the models in the Messidor-2 draft, so the atlas tells us what to expect there without touching it. I did not train new models tonight; see the report's plan for what to train next and why.
4. **I committed the §10.20 draft pre-registration as a draft** (commit 18b0ef7), so its Step 1 criterion is dated before Step 1 runs. It says "not registered" in its heading. You can still change any part of it.

## Data

5. **BRSET Nikon NF5050** is the main new camera: 5,675 photos, 3,007 patients, Brazil, a tabletop camera the frozen recipe never trained on (arm `mixed` trains on BRSET Canon CR plus mBRSET). The 10 Nikon patients who also have Canon photos are excluded, because some Canon photos are training photos.
6. **DDR** (Kaggle mirror, 12,522 graded photos, China, many cameras) and **APTOS 2019** (`train.csv`, 3,662 photos, India) are scored photo by photo: they have no patient ids or eye sides, so each photo is treated as a one-photo patient. Neither has edema labels. Their test splits and APTOS's unlabelled test set are not used.
7. **Zenodo-DR7 is skipped.** Its folders name seven classes ("Advanced PDR", ...) whose mapping to ICDR grades I could not verify. DeepEyeNet, MM-Retinal and GRAM are not DR-graded sets.
8. **Gradability:** BRSET's own `quality` column decides it, as in every earlier run (`patient_rule.photo_frame`: a photo is gradable unless its quality is "no"). DDR's mirror has no ungradable grade, and APTOS has no quality label, so every photo there counts as gradable.
9. **Referable DR = ICDR 2 or worse** on every dataset. DDR and APTOS publish 0-4 grades that their papers call ICDR-style. *Checked 11 December, partly:*
   - DDR's abstract says seven graders divided the photos "into six classes ... according to image quality
     and DR level", and papers citing it call the DR levels ICDR.
   - APTOS was graded 0-4 by a clinician (the competition's description); one paper says the graders followed
     the international clinical scale.
   - Both are consistent with ICDR, but neither protocol is fully documented in a primary source I could read.

## Analysis

10. **Operating points** come from each run's own mBRSET phone validation patients (the device's shipped cutoff), never from the camera it is applied to, except where a row is labelled "oracle".
11. **Label-free re-thresholding** uses the project's existing `retinareach.label_free_threshold` methods `em` and `rate`, with a Platt reference fit on each run's phone validation patients. No new adaptation method was invented tonight.
12. **Step 1 of the §10.20 plan was run tonight** (development data only; the criterion was committed first, in 18b0ef7). It chose rule A on a knife edge (specificity cost 0.0101 against 0.010 allowed). I applied the criterion as written and did not adjust it after seeing the numbers. The §10.20 heading still says "not registered": registration still needs your confirmation, the ADCIS pairing sheet and the hash addendum.

## Experiments

13. **One training experiment, arm `mixed+Nikon`** (`overnight/mixnikon.sbatch`): the frozen recipe with every BRSET Nikon patient (5,663 photos, 2,997 patients; none of them Canon patients) added to the tabletop training pool, on fold 0 of the cross-validation with seeds 0-4. Everything else is byte-identical to the CV runs (same trainer file, hash-checked; same fold-0 phone split; same Canon split per seed). It is compared seed by seed with the five existing fold-0 CV runs. I chose fold 0 only (5 GPU runs, about an hour) rather than all 25 runs, because it is a direction-finding experiment; DDR and APTOS (12,522 and 3,662 photos) make its external comparison precise even with one fold. Nikon can no longer serve as an unseen camera for this arm.
14. **Not run tonight, on purpose:** GDRNet-style FundusAug training (needs trainer changes I could not test well overnight), retraining on DDR/APTOS (it would remove the only unseen cameras left besides Messidor-2), any test-time AdaBN (the project already showed it hurts the operating point, REPORT §10.10), and anything on Messidor-2.

## Site-calibration protocol (the report's main recommendation)

15. **The protocol's parameters were fixed before its simulation ran** (commit 57e5ee4) and not tuned afterwards: a sensitivity guarantee at 90 % confidence (delta = 0.10) for sensitivity 0.85; the guarantee is used only when the graded sample holds at least 15 referable patients (the minimum for which the bound exists: 0.85^15 = 0.087 < 0.10), otherwise `rate` with the sample's referable rate; a camera is "certified" only if the sample's non-referable patients show specificity of at least 0.85, a 0.025 margin over the 0.825 bar. These are my choices; other margins are equally defensible.
16. **The simulations treat each dataset as one site** and draw the graded sample at random from it, so they assume no drift over time and that graders agree with the dataset's labels.
17. **The Nikon false-positive analysis uses BRSET's own finding columns** (vascular occlusion, haemorrhage, drusen, etc.) as recorded by BRSET's graders; I did not look at the photos.

## Later decisions

18. **Test-time augmentation = the four flips used in training** (none, horizontal, vertical, both; `dataset.py:307-308`), with each run's cutoff re-placed on augmented phone validation scores, as a device using it would ship. Rotations were not added because training did not use 90-degree rotations for this recipe. *Verified 11 December:* the recipe's training augmentation (`dataset.build_transforms` and its on-GPU twin `DeviceAug`) is a random resized crop, both flips and at most 15 degrees of rotation. The 90-degree rotations in `fundus_utils.dihedral_jitter` belong to the segmentation trainers, and `train_retinareach.py` does not import them.
19. **Protocol version 2's error levels (0.10 for sensitivity, 0.10 for specificity) are my choice;** v2 was written after v1's results were seen, and the report says so.
20. **The "overstate the referable rate by 20 %" rule (report §4.2) was chosen after seeing its table** and is labelled as a suggestion to test, not a result.
21. **The final report lives at `overnight/CROSS_CAMERA_REPORT.md`,** not at the repo root, to keep tonight's work in one folder; REPORT.md got a short §10.21 pointing to it, and CHANGELOG.md an entry, both pushed to `retinareach`.
22. **I recorded §10.20 Step 1's result in REPORT.md** (development data; rule A kept) and pushed it; §10.20 still says "not registered".
23. **The figure uses the dataviz skill's validated palette** (blue `#257de0`, orange `#f47230`; the orange's low contrast on white is relieved by direct labels, a different marker shape and the report's tables).
24. **The vessel study (Goal 2) was left running untouched;** it is outside tonight's task.
