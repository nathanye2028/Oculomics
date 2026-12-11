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
9. **Referable DR = ICDR 2 or worse** on every dataset. DDR and APTOS publish 0-4 grades that their papers call ICDR-style. [VERIFY: DDR's and APTOS's grading protocols against their papers before quoting the numbers externally.]

## Analysis

10. **Operating points** come from each run's own mBRSET phone validation patients (the device's shipped cutoff), never from the camera it is applied to, except where a row is labelled "oracle".
11. **Label-free re-thresholding** uses the project's existing `retinareach.label_free_threshold` methods `em` and `rate`, with a Platt reference fit on each run's phone validation patients. No new adaptation method was invented tonight.
