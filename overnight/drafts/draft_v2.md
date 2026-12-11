# RetinaReach across cameras: where accuracy goes when the camera changes, and how to keep it

Draft v2 (overnight, 11 December 2026). Sources: REPORT.md (branch `retinareach`), CHANGELOG.md, the
line-referenced fact sheet `overnight/factsheet_sources.md`, and tonight's runs (`camera_atlas.py`,
`external_cutoffs.py`; result files under `overnight/results/` on the Mac and `exp_atlas/`,
`exp_external/` on the lab box). All of tonight's numbers are development evidence: no pre-registered
bar is judged, and Messidor-2, the reserved one-look test, was not touched.

## Summary

- **The ranking travels; the cutoff does not.** The 25 frozen cross-validation models (REPORT §10.19)
  rank three datasets they never saw well enough to pass IDx-DR's targets if each camera's cutoff were
  placed right: oracle specificity at sensitivity 0.85 is 0.990 on BRSET's Nikon camera, 0.924 on APTOS
  (India) and 0.894 on DDR (China), against 0.918 on the phone itself. But the cutoff the device ships
  with, placed on phone patients, lands at sensitivity 0.955 on Nikon, 0.988 on APTOS and **0.707 on
  DDR**, where no run meets the targets.
- **Unlabelled data does not fix it reliably.** The project's label-free re-thresholding (EM) helped
  where the shift was mild (APTOS: 18 to 25 of 25 runs meeting both targets) and made DDR worse (0.707 to
  0.607), because it misreads the disease rate when referable scores are compressed. Given the true
  referable rate, the same `rate` rule gives 0.83-0.95 sensitivity and 0.91-0.93 specificity on every
  camera: the rule works; the estimate of the rate fails.
- **A little local grading does fix it.** A site that grades some of its own patients recentres
  sensitivity on target on every camera, DDR included. The cheapest protocol depends on the site's
  disease rate: at a low-prevalence site, estimating the referable rate from 100 randomly graded
  patients and flagging the matching share (`rate`) met both targets in 82 % of simulated sites
  (Nikon); at high prevalence, placing the cutoff on the graded referable patients works better.
  [TODO: the sensitivity-guaranteed variant.]
- **Each camera fails in its own way.** Nikon over-refers healthy eyes (13 % of grade 0); APTOS refers
  mild DR (88 % of grade 1), a grading-boundary effect; DDR misses a third of moderate NPDR and 17 % of
  PDR.
- **Recommendations, in order:** ship a site-calibration protocol rather than one cutoff; re-check the
  Messidor-2 plan's 0.875 target, which helps the phone but may cost specificity on a tabletop camera;
  judge any multi-camera training by the spread of the operating point across cameras, not by AUROC;
  give the device its own quality gate. [TODO: mixed + Nikon result.]

## 1. The problem

A screening model is useful only on the camera the clinic owns. RetinaReach targets a handheld phone
camera (mBRSET: 5,164 photos of 1,291 people with diabetes in Itabuna, Bahia, Brazil
[mBRSET/README.md:19]), but a deployed device will meet other phones, tabletop cameras, populations and
graders. The bar throughout is IDx-DR's: in its pivotal trial the pre-specified superiority endpoints
were sensitivity 85.0 % and specificity 82.5 % for "more than mild DR" (ETDRS level 35 or higher and/or
diabetic macular edema, worse of two eyes); the device reached 87.2 % (95 % CI 81.8-91.2) and 90.7 %
(88.3-92.7) on 819 analysable participants (Abràmoff et al., npj Digit Med 2018;1:39,
doi:10.1038/s41746-018-0040-6).

A camera change can hurt in four separate ways, and each needs a different fix:

1. **Ranking:** the model orders patients worse (AUROC and oracle specificity fall). Fixed by better
   features: more training cameras, local labels, augmentation.
2. **Operating point:** the ranking holds but the scores move, so a fixed cutoff lands at the wrong
   sensitivity. Fixed by re-setting the cutoff, with or without labels.
3. **Quality:** more photos are ungradable, or gradable photos are worse. Fixed by a quality gate.
4. **Labels and case mix:** the new site grades differently or sees different disease. Not a model
   error, but it moves every number and must be separated from the other three.

## 2. What the project had already established

Each bullet names the model it describes; the recipes changed over the project.

- **Canon-trained models on the phone (MobileNetV4-Small, 384 px).** At a threshold set on BRSET,
  AUROC fell only from 0.988 to 0.895 but sensitivity halved, 0.880 to 0.535 [REPORT.md:364-365]: "A
  screening tool ships a threshold, not an AUROC" [REPORT.md:329-331]. The flags that fired were mostly
  right; "the threshold is too strict for this population, not the ranking too weak"
  [REPORT.md:679-681]. The cause was score compression: the phone's referable eyes scored lower and its
  healthy eyes higher than the tabletop's [REPORT.md:800-802].
- **Test-time adaptation (same models, five seeds).** AdaBN raised AUROC 0.913 to 0.926 while
  sensitivity at the shipped threshold fell 0.776 to 0.580 [REPORT.md:2154-2156]; the mechanism was the
  calibration pool's disease rate, not the camera [REPORT.md:741-745]. EM re-thresholding worked on
  unadapted scores (phone 0.72 / 0.83 for two seeds) and failed after AdaBN [REPORT.md:774-777]; the
  anchor method failed on real cameras [REPORT.md:798-799]; `em2` / `rate` were tested in simulation
  [REPORT.md:843-848] but never on real cameras [REPORT.md:822].
- **Phone labels close the gap (phone-ceiling arms, five seeds).** At sensitivity 0.85, oracle
  specificity was 0.889 for `mixed` (Canon + phone), 0.868 for phone-only, 0.801 for Canon-only and
  0.819 for Canon + AdaBN [CHANGELOG.md:236]. A phone simulator closed 58-70 % of the image-statistics
  gap [REPORT.md:987-988] but did not move the phone result beyond seed noise [REPORT.md:1408].
- **A per-patient cutoff and the frozen recipe (`mixed`, MobileNetV4-Medium, 512 px).** Placing the
  cutoff on validation patients instead of photos returned 0.10-0.12 of per-patient specificity
  [REPORT.md:1657]. The frozen recipe passed the lockbox (0.891 / 0.920, 55 referable patients)
  [REPORT.md:1849] and the cross-validation on every mBRSET patient for referable DR (0.854 / 0.900),
  and failed IDx-DR's definition by about two patients (0.844 / 0.904) [REPORT.md:2750-2765].
- **Cutoff placement is itself noisy.** With 30 referable validation patients per fold, every fold's
  cutoff hit validation sensitivity 0.867, yet the fold-mean cutoffs ranged 0.115-0.523 and test
  sensitivity 0.810-0.888 [REPORT.md:2771-2781]. Simulated: SD 0.057 at this size, 0.021 at 300
  [REPORT.md:1745-1747].
- **Other cameras.** With an earlier Canon-trained model, the held-out Nikon camera passed per patient
  (0.954 / 0.933) [REPORT.md:825-826]. ODIR-5K showed the phone's threshold drift [REPORT.md:647-649].
  APTOS, DDR, EyePACS, IDRiD and FGADR had never been used as DR test sets.
- **The field.** In the deployment simulation no label-free updating improved the model; random graded
  labels helped specificity in 4 of 5 runs but did not protect sensitivity [REPORT.md:2494-2505,
  2547-2549].

## 3. Tonight's camera atlas

### 3.1 Method

The 25 frozen cross-validation models scored every photo of three unseen datasets (`camera_atlas.py
score`; jobs 5214139-5214141). Two checks came first: re-scoring 64 of fold 0's own mBRSET test photos
matched the runs' saved scores to 2.7e-8, and the analysis recomputed REPORT §10.19's primary result
exactly (0.8542 / 0.9002).

| dataset | camera, place | scored | referable | unit |
|---|---|---|---|---|
| mBRSET phone (reference) | handheld phone, Brazil | 257 per fold, out of fold | 23 % | patient |
| BRSET Canon (reference) | Canon CR tabletop, Brazil; trained camera, held-out patients | 1,061 per run | 6.7 % | patient |
| BRSET Nikon | Nikon NF5050 tabletop, Brazil; never trained on | 2,800 patients | 6.5 % | patient |
| DDR | 42 camera types, 147 hospitals, China [VERIFY: camera and hospital counts, from a review of the dataset] | 12,522 photos | 45 % | photo |
| APTOS 2019 | Aravind Eye Hospital, India [DGDR/GDRBench/README.md:65] | 3,662 photos | 41 % | photo |

DDR and APTOS have no patient ids, so each photo is scored as a one-photo patient, and every photo
counts as gradable. Each run keeps the cutoff it shipped with (Weibull position for validation
sensitivity 0.85 on its own 130 mBRSET phone validation patients). "Oracle" rows read the best cutoff
off the dataset's own labels; "EM" and "rate" re-set it from the dataset's unlabelled scores with the
project's `retinareach.label_free_threshold`.

### 3.2 Results (mean over 25 runs; range over runs in brackets)

| | phone | Canon | Nikon | DDR | APTOS |
|---|---|---|---|---|---|
| AUROC (per patient; per photo for DDR, APTOS) | 0.947 | 0.990 | 0.978 (0.974-0.983) | 0.938 (0.924-0.947) | 0.963 (0.960-0.966) |
| oracle specificity at sensitivity 0.85 | 0.918 | 0.989 | 0.990 | 0.894 (0.865-0.912) | 0.924 |
| shipped cutoff: sensitivity / specificity | 0.854 / 0.900 | 0.959 / 0.950 | 0.955 / 0.862 | **0.707** / 0.967 | 0.988 / 0.836 |
| ... range of sensitivity; of specificity | | | 0.912-0.983; 0.659-0.964 | 0.631-0.814; 0.914-0.987 | 0.980-0.997; 0.796-0.857 |
| ... runs meeting both targets (of 25) | see note | 25 | 20 | 0 | 18 |
| EM re-set: sensitivity / specificity | 0.841 / 0.920 | 0.899 / 0.982 | 0.943 / 0.905 | 0.607 / 0.987 | 0.914 / 0.902 |
| ... runs meeting both | | 24 | 21 | 0 | 25 |
| rate re-set (EM's rate) | 0.846 / 0.915 | 0.964 / 0.917 | 0.953 / 0.877 | 0.675 / 0.972 | 0.954 / 0.868 |
| rate with the true referable rate | 0.842 / 0.921 | 0.947 / 0.931 | 0.924 / 0.929 | 0.831 / 0.909 | 0.847 / 0.922 |
| EM's referable rate (truth) | 0.239 (0.233) | 0.085 (0.067) | 0.132 (0.065) | 0.314 (0.449) | 0.504 (0.406) |
| median logit, referable / not | 3.7 / -3.7 | 7.0 / -6.6 | 7.0 / -4.3 | 2.1 / -6.3 | 8.1 / -5.9 |

Note: the phone column is each run on its own fold's 257 patients; pooled over folds it is the
cross-validation verdict (0.854 / 0.900, 4 of 5 seeds), which it reproduces on average.

### 3.3 Reading

1. **The ranking travels.** On every unseen dataset a correctly placed cutoff would pass (oracle
   specificity 0.894-0.990 at sensitivity 0.85). The phone, in-domain, is among the hardest.
2. **The cutoff does not.** The same phone-placed cutoff gives sensitivity 0.707 on DDR and 0.955-0.988
   on Nikon and APTOS. The direction of the error is not predictable from the camera type: Nikon and
   DDR's cameras are both tabletop, yet Nikon over-refers and DDR under-refers. The median logits show
   the mechanism: DDR's referable photos score far lower (2.1) than the phone's (3.7), the compression
   the project first met on the phone; Nikon's and APTOS's score far higher (7-8).
3. **Label-free re-setting is a coin flip across cameras.** EM corrected the over-referring cameras
   (APTOS specificity 0.836 to 0.902, Nikon 0.862 to 0.905) and worsened the under-referring one (DDR
   sensitivity 0.707 to 0.607), because it estimated DDR's referable rate at 0.31 against a true 0.45.
   With the true rate, `rate` is close to uniform across all five datasets. The weak link is estimating
   the rate without labels.
4. **Ensembles buy ranking, not transfer.** One device per fold that averages its five seeds raised
   AUROC slightly everywhere (phone 0.947 to 0.954, DDR 0.938 to 0.945) and left the operating point
   where it was (DDR sensitivity 0.713), at five times the compute.

### 3.4 Who is referred, by grade

Share referred at the shipped cutoff, by the patient's worst ICDR grade (mean over runs):

| | grade 0 | 1 (mild) | 2 (moderate) | 3 (severe) | 4 (PDR) |
|---|---|---|---|---|---|
| Nikon | 0.133 | 0.754 | 0.924 | 1.000 | 0.979 |
| APTOS | 0.017 | 0.879 | 0.989 | 0.994 | 0.983 |
| DDR | 0.021 | 0.147 | 0.669 | 0.946 | 0.833 |

Nikon's specificity loss is in healthy eyes (13 % of grade-0 patients referred, against about 2 % on
DDR and APTOS); why is not known [TODO: inspect the highest-scoring grade-0 Nikon photos]. APTOS's is
mild DR: the model reads APTOS's grade 1 as referable, a grading-boundary effect. DDR's loss is mostly
moderate NPDR (a third missed), plausibly a boundary in the other direction, but 17 % of its PDR photos
are missed too, which a boundary does not explain [VERIFY: whether DDR's grade-4 photos include
laser-treated eyes].

### 3.5 Caveats

DDR and APTOS are photo-level (the per-patient rule raises specificity, REPORT §10.15, so theirs is
probably understated), enriched (41-45 % referable), graded by other protocols and uncontrolled for
quality. Nothing here is a one-look test.

## 4. Re-setting the cutoff at a new site

The atlas says the remaining problem is the operating point, so the question becomes how a new site
should set its cutoff, and how much grading that costs. Three protocols were simulated on each dataset
(200 draws per run, mean over the 25 runs; `camera_atlas.py extras`, `budget`).

### 4.1 Grade some referable patients, place the cutoff on them

The rule's own Weibull placement on n of the site's referable patients, judged on its other patients
(target 0.85):

| | n = 10 | n = 30 | n = 100 |
|---|---|---|---|
| Nikon: sensitivity (SD) / specificity | 0.881 (0.088) / 0.950 | 0.856 (0.066) / 0.982 | 0.851 (0.052) / 0.989 |
| DDR | 0.837 (0.097) / 0.838 | 0.847 (0.063) / 0.869 | 0.849 (0.035) / 0.886 |
| APTOS | 0.881 (0.091) / 0.905 | 0.855 (0.060) / 0.920 | 0.850 (0.037) / 0.923 |

Local labels remove each camera's bias (DDR: 0.707 shipped, 0.849 with 100 local referable patients).
They do not remove sampling noise: aimed at 0.85, about half of sites land below it.

### 4.2 Grade a random sample, then choose the method by what it holds

A site cannot grade only its referable patients; it grades a random sample and learns which are
referable. With n random graded patients (target 0.85):

| site (referable rate) | method | n = 100 | n = 400 |
|---|---|---|---|
| Nikon (6.5 %) | Weibull on the sample's referable patients | 0.849 (SD 0.134) / 0.930; both 52 % | 0.854 (0.072) / 0.980; 57 % |
| | rate, with the sample's referable rate | 0.912 (0.038) / 0.928; both 82 % | 0.922 (0.018) / 0.929; 84 % |
| APTOS (41 %) | Weibull | 0.852 (0.055) / 0.922; 54 % | 0.850 (0.029) / 0.924; 52 % |
| | rate | 0.844 (0.062) / 0.919; 47 % | 0.846 (0.031) / 0.921; 44 % |
| DDR (45 %) | Weibull | 0.849 (0.051) / 0.877; 36 % | 0.850 (0.027) / 0.890; 48 % |
| | rate | 0.825 (0.043) / 0.905; 29 % | 0.829 (0.021) / 0.908; 27 % |

("both" = share of simulated sites meeting both targets.) At a low-prevalence site a random sample holds
few referable patients (about 6 in 100 on Nikon), so a cutoff placed on them is erratic, while the
sample's referable rate is enough for `rate`. At a high-prevalence site the sample holds dozens of
referable patients and the Weibull placement is better centred. Aiming higher with Weibull helps where
the ranking has room: with 400 graded patients and target 0.90, APTOS met both targets in 97 % of sites
and Nikon in 78 %, but DDR only 40 % (its specificity falls to 0.808).

### 4.3 A cutoff with a sensitivity guarantee

[TODO: `guarantee` results. The order-statistic bound: with the cutoff at the j-th lowest of n graded
referable scores, the true sensitivity is Beta(n - j + 1, j), so j can be chosen to give P(sensitivity
>= 0.85) >= 0.90. It needs at least 15 referable patients (0.85^15 = 0.087).]

## 5. Diagnosis

1. **Not mainly the ranking.** Every unseen dataset passes at its own best cutoff.
2. **Mainly the operating point,** in both directions, unpredictable from the camera type.
3. **Partly the graders' boundary** between mild and moderate NPDR (APTOS, DDR).
4. **Partly camera-specific false positives** (Nikon healthy eyes).
5. **Not fixable from unlabelled data alone,** because the disease rate is the unknown that matters,
   and EM misjudges it when scores are compressed.
6. **Quality is camera-specific too.** AutoMorph's EyePACS-trained quality model rejected 51 % of
   mBRSET phone photos tonight (vessel run), while mBRSET's own grading left 6 of 1,291 patients
   without a gradable photo [REPORT.md:2747-2748]. The device has no quality model of its own; the
   dataset's label stands in for it [CHANGELOG.md:278].

## 6. What to do next, ranked

1. **Ship a site-calibration protocol, not one cutoff.** Start with the shipped cutoff; have a grader
   over-read a random sample of the site's first patients; if the sample holds enough referable patients
   (about 30 or more), place the cutoff on them, aiming above 0.85 [TODO: guaranteed variant]; if it
   holds few, use `rate` with the sample's referable rate. Cost: a few hundred over-reads per new site, no
   retraining. Evidence: section 4. Test without Messidor-2: already simulated on four cameras; a
   prospective check needs a partner site.
2. **Re-check the Messidor-2 target before registering §10.20** (section 8).
3. **Judge multi-camera training by the spread of the operating point.** The shipped cutoff's
   sensitivity ranges 0.71-0.99 across cameras; a training change that narrows that range is worth more
   than one that adds AUROC. [TODO: mixed + Nikon result.]
4. **Give the device its own quality gate:** train the existing `quality` target on BRSET and mBRSET
   quality labels and check it per camera.
5. **Place the final device's cutoff on more referable patients** than 30 (for example the pooled
   out-of-fold scores of a model trained on everything): SD 0.057 at 30, 0.021 at 300
   [REPORT.md:1745-1747].
6. **Edema in the rule:** Step 1 kept rule A on a knife edge (section 7); rule B at 0.85 met both
   targets on IDx-DR's definition on mBRSET. A phone-side gain of about 0.02 sensitivity, smaller than
   any camera effect above.
7. **Do not repeat:** AdaBN for the operating point, the anchor threshold, the phone simulator as a
   substitute for phone labels, label-free updating in the field (REPORT §10.8, §10.14, §10.18).

## 7. Step 1 of the Messidor-2 plan (development)

`external_cutoffs.py` reproduced §10.19 to 0.00003, then compared rule A (DR only) with rule B (refer if
the DR or the edema score is high) on the cross-validation's out-of-fold scores:

| rule | target | referable DR | IDx-DR's definition |
|---|---|---|---|
| A | 0.85 | 0.854 / 0.900 (4/5) | 0.844 / 0.904 (0/5) |
| A | 0.875 | 0.882 / 0.852 (4/5) | 0.873 / 0.856 (4/5) |
| B | 0.85 | 0.870 / 0.881 (5/5) | 0.861 / 0.885 (3/5) |
| B | 0.875 | 0.888 / 0.841 (4/5) | 0.881 / 0.846 (4/5) |

The criterion committed before the run kept rule A: at 0.875, B gained 0.0085 sensitivity and lost
0.0101 specificity, against 0.010 allowed.

## 8. What the atlas means for the Messidor-2 test

Messidor-2 is a tabletop camera (Topcon TRC NW6) with 26 % of photos referable, 76 % of those grade 2
(347 of 457; REPORT §10.20). Tonight's datasets bracket it from both sides. If it behaves like Nikon or
APTOS, the shipped cutoff over-refers and the binding endpoint is specificity: there the 0.875 target
the draft chose bought almost no sensitivity (Nikon 0.955 to 0.961, APTOS 0.988 to 0.991) for about 0.03
of specificity (Nikon 0.862 to 0.831, APTOS 0.836 to 0.829). If it behaves like DDR, the shipped cutoff
under-refers moderate NPDR, the grade that makes up three quarters of Messidor-2's referable photos, and
the binding endpoint is sensitivity. The atlas cannot say which; camera type does not predict it. Two
suggestions for the author before registration:

- State in the plan that both directions are possible, so neither outcome is read as a surprise.
- Add label-free and local-calibration rows as reported, not judged: EM's re-set (helps over-referring
  cameras, hurts compressed ones) and the site protocol of section 6.1, simulated on Messidor-2's own
  labels after the primary is computed. These cost nothing and tell the reader which world Messidor-2
  is in.

Whether to keep 0.875 is the author's call: it is right if Messidor-2 compresses scores like DDR and
wrong if it stretches them like Nikon.

## 9. Ideas not tested tonight

1. **Detect a new camera automatically.** The trunk already tells phone from tabletop photos: a camera probe on
   it calls 0.997 of real phone photos handheld [REPORT.md:1023-1025]. An open-set camera detector on the embedding
   could tell the device when it is on an unfamiliar camera and must run the site protocol. Test: train
   on phone and Canon embeddings, check that Nikon, DDR and APTOS are flagged.
2. **Feasibility check before certification.** With n graded patients, order statistics of both the
   referable and the non-referable scores bound sensitivity and specificity at once, so a site could be
   told "with these 200 graded patients, both targets are reachable with 90 % confidence" or "grade
   more". Extends section 4.3 to specificity.
3. **Train on the public multi-camera sets** (DDR, APTOS, and EyePACS if obtained), the GDRBench
   "domain generalisation" protocol (DGDR README), with Messidor-2 as the external test. This is the
   largest lever for ranking on unfamiliar cameras, at the price of losing DDR and APTOS as test sets.
4. **GDRNet's FundusAug and domain-class re-balancing** (DGDR, MICCAI 2023) on the current trainer, judged
   by operating-point spread across the atlas cameras.
5. **Look at the Nikon false positives.** 13 % of healthy Nikon eyes are referred; if it is dust, glare
   or a lens artefact, a targeted augmentation or a quality check fixes it cheaply.
6. **A grade-aware output.** The mild/moderate boundary moves between datasets; an ordinal head (expected
   ICDR grade) would let a site move the boundary with a few graded mild and moderate cases.
7. **Edema-aware rule on tabletop cameras.** BRSET Nikon has edema labels; rule B can be checked there
   from tonight's scores without new GPU time.
8. **Test-time augmentation** (flips) as a cheap ranking gain on unfamiliar cameras; one GPU re-score of
   the atlas.

## 10. Limitations

- Development evidence only; no one-look data.
- DDR and APTOS: photo-level, enriched, other graders, no quality control.
- The site simulations draw from the datasets' own patients, so they assume a site's first graded
  patients look like its later ones (no drift).
- One fold for the training experiment.
- No second handheld camera exists in the data, so nothing tonight measures a new phone.

## Appendix: reproduction

On the lab box, from `~/Oculomics` (commit 03ecc2b or later):

    sbatch ... overnight/atlas.sbatch <brset_nikon|ddr|aptos> <dataset root>   # GPU, 3-6 min each
    PYTHONPATH=$PWD .venv/bin/python camera_atlas.py analyze --brset-root <BRSET> --out exp_atlas/atlas
    PYTHONPATH=$PWD .venv/bin/python camera_atlas.py extras --out exp_atlas/extras
    PYTHONPATH=$PWD .venv/bin/python camera_atlas.py budget [--target 0.875] --out exp_atlas/budget
    PYTHONPATH=$PWD .venv/bin/python camera_atlas.py guarantee --out exp_atlas/guarantee
    PYTHONPATH=$PWD .venv/bin/python external_cutoffs.py --root <mBRSET> --out exp_external/step1

Tests: `tests/test_camera_atlas.py` (17), `tests/test_external_cutoffs.py` (8).
