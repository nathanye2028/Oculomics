# RetinaReach across cameras: where accuracy is lost when the camera changes, and what to do about it

Draft v1 (overnight, 11 December 2026). Sources: REPORT.md (branch `retinareach`), CHANGELOG.md, the
fact sheet `overnight/factsheet_sources.md` (every number there checked against its cited line), and
tonight's runs (`overnight/results/`).

## 0. Summary

[TODO: write after section 3.]

## 1. The problem: one model, many cameras

A screening model earns its keep only on the camera the clinic actually owns. RetinaReach's case is a
handheld phone camera (mBRSET: 5,164 photos of 1,291 people with diabetes, Itabuna, Bahia, Brazil
[mBRSET/README.md:19]), but a deployed device will meet tabletop cameras, other phones, other
populations and other graders. The targets throughout are IDx-DR's pre-specified endpoints:
per-patient sensitivity at least 0.85 and specificity at least 0.825 (Abràmoff et al., npj Digit Med
2018) [VERIFY: the citation details; the numbers are the ones the project has used throughout, REPORT
§10.16].

A camera change can hurt in four separate ways, and the fixes differ:

1. **Ranking.** The model orders patients worse (AUROC falls; specificity at a fixed sensitivity
   falls even with a perfectly placed cutoff). Fixed by better features: more varied training
   cameras, labels from the new camera, augmentation.
2. **Operating point.** The ranking holds, but the scores move, so a cutoff set on one camera lands
   at the wrong sensitivity on another. Fixed by re-setting the cutoff: with labels, or label-free.
3. **Quality.** More photos are ungradable, or gradable photos are worse. Fixed by a quality gate and
   retakes.
4. **Labels and population.** The new dataset grades differently, or has a different case mix
   (prevalence, severity). Not a model problem, but it moves every number and has to be separated
   from the others.

The project's own history (section 2) shows that the camera change it studied most, tabletop to
phone, was mostly problem 2, and tonight's atlas (section 3) measures 1 and 2 separately on three
cameras the models never saw.

## 2. What the project has already established

### 2.1 Tabletop to phone: the ranking travelled, the cutoff did not

- A model trained on BRSET tabletop photos ranked phone photos reasonably (AUROC 0.8945 on 4,884
  phone photos against 0.9882 on BRSET), but at its tabletop-set threshold sensitivity fell from
  0.880 to 0.535 [REPORT.md:364-365]. In the report's words: "A screening tool ships a threshold, not
  an AUROC" [REPORT.md:329-331].
- The cause was score compression, not a uniform shift: under tabletop statistics the phone's
  healthy eyes scored higher and its referable eyes lower than the tabletop's [REPORT.md:800-802].
  The flags that did fire were mostly right (85-95 % referable): "the threshold is too strict for
  this population, not the ranking too weak" [REPORT.md:679-681].
- Test-time batch-norm adaptation (AdaBN) improved ranking but made the operating point worse: AUROC
  0.913 to 0.926 while sensitivity at the shipped threshold fell 0.776 to 0.580 (five seeds)
  [REPORT.md:2154-2156]. The mechanism was prevalence, not camera: on the tabletop camera alone,
  raising the calibration pool's referable rate from 0 to 0.35 dropped sensitivity 0.91 to 0.46
  with AUROC flat [REPORT.md:741-743]. "AdaBN cannot tell a new camera from a clinic with more
  disease" [REPORT.md:743-745].
- Label-free thresholds: EM prevalence estimation worked on unadapted scores (phone sensitivity
  0.72 / 0.83 for two seeds) and failed after full AdaBN [REPORT.md:774-777]. The anchor method
  failed on real cameras [REPORT.md:798-799]. The newer `em2` / `rate` methods held 0.85 in
  simulation [REPORT.md:843-848] but were never run on real camera data outside the
  deployment-stream simulation [REPORT.md:822; CHANGELOG.md:257].

### 2.2 What fixed it: phone labels and a per-patient cutoff

- Training with real phone photos closed most of the gap at the operating point: at sensitivity
  0.85, oracle specificity was 0.889 for `mixed` (Canon + phone) and 0.868 for phone-only, against
  0.801 for the Canon-only model and 0.819 for Canon + AdaBN (five seeds) [CHANGELOG.md:236]. Mixing
  cost the Canon test nothing measurable (0.972 vs 0.977) [CHANGELOG.md:236].
- A phone simulator that re-renders Canon photos to look like phone photos closed 58-70 % of the
  image-statistics gap [REPORT.md:987-988] but did not move the phone result beyond seed noise and
  was not kept [REPORT.md:1408, 1536-1537].
- Per-photo cutoffs cost phone-trained models 0.10-0.12 of per-patient specificity
  [REPORT.md:1657]; a cutoff placed on validation patients (Weibull position) fixed it
  [REPORT.md:1569-1571, 1625-1627].
- The adopted recipe (arm `mixed`, MobileNetV4-Medium at 512 px, `patient_eye_mean` rule) passed the
  pre-registered lockbox (0.891 / 0.920 on 55 referable patients) [REPORT.md:1849] and the
  five-fold cross-validation on all 1,291 mBRSET patients for referable DR (0.854 / 0.900), failing
  IDx-DR's own definition (DR or edema) by about two patients (0.844 / 0.904) [REPORT.md:2750-2765].

### 2.3 Where the remaining phone error lives

- Cutoff placement: with 30-36 referable validation patients, where the cutoff lands is itself a
  large error source. In the cross-validation every fold's cutoff gave validation sensitivity 0.867,
  yet the fold-mean cutoffs ranged 0.115-0.523 and the folds' test sensitivity 0.810-0.888
  [REPORT.md:2771-2781]. Simulated: cutoff position alone moves new-patient sensitivity with SD
  0.057 at this validation size, 0.021 at 300 [REPORT.md:1745-1747].
- The misses are mild: all missed referable patients on the development split had moderate NPDR
  (ICDR 2) without edema, 61 % visible in one photo only [REPORT.md:1753-1755]; 21.5 % of referable
  eyes with two photos have one photo graded not referable [REPORT.md:1761-1763].

### 2.4 Other cameras the project has touched

- The held-out BRSET Nikon camera passed as trained with an earlier Canon-trained model (per
  patient 0.954 / 0.933 against Canon 0.932 / 0.949, five seeds) [REPORT.md:825-826]: a second
  tabletop camera in the same clinic system was not a problem. No AUROC was reported.
- ODIR-5K served as an "unfamiliar camera" for the earlier recipe and showed the same
  threshold drift as the phone [REPORT.md:647-649, 661].
- APTOS, DDR, EyePACS, IDRiD and FGADR were never used as DR test sets (IDRiD and FGADR only for
  lesion segmentation) [factsheet §12]. Messidor-2 is reserved as the once-only external test
  (REPORT §10.20, draft).
- In the field simulation (§10.18), no label-free updating improved the model; labelled updating
  with random graded patients helped specificity in 4 of 5 runs but did not protect sensitivity
  [REPORT.md:2494-2505, 2547-2549].

## 3. Tonight's camera atlas

### 3.1 What was run

The 25 frozen cross-validation models (REPORT §10.19; arm `mixed`, MobileNetV4-Medium at 512 px) scored
every photo of three datasets no part of the project trained on, plus the two cameras the runs already
scored (`camera_atlas.py`, commits ae43018-055befa; jobs 5214139-5214141). Two checks came first: the
scorer re-scored 64 of fold 0's own mBRSET test photos and matched the runs' saved scores to 2.7e-8,
and the analysis recomputed REPORT §10.19's primary result exactly (0.8542 / 0.9002).

| dataset | camera, place | patients scored | referable | per patient? |
|---|---|---|---|---|
| mBRSET phone (reference) | handheld phone, Brazil | 257 per fold, out of fold | 23 % | yes |
| BRSET Canon (reference) | Canon CR tabletop, Brazil; the trained tabletop camera, held-out patients | 1,061 per run | 6.7 % | yes |
| BRSET Nikon | Nikon NF5050 tabletop, Brazil; never trained on | 2,800 | 6.5 % | yes |
| DDR | many cameras, China | 12,522 photos | 45 % | no: one photo = one "patient" |
| APTOS 2019 | many cameras, India | 3,662 photos | 41 % | no: one photo = one "patient" |

Each run's cutoff is the one it shipped with: placed on its own 130 mBRSET phone validation patients
(Weibull position for validation sensitivity 0.85, and 0.875 as a second row). Nothing was re-set on the
new cameras except in the rows marked "oracle" (the best possible cutoff, read off the dataset's own
labels) and "EM" / "rate" (re-set label-free from the dataset's own unlabelled scores, by the project's
existing `retinareach.label_free_threshold`).

### 3.2 Results (mean over 25 runs; range over runs in brackets)

| | phone | Canon | Nikon | DDR | APTOS |
|---|---|---|---|---|---|
| AUROC | 0.947 | 0.990 | 0.978 (0.974-0.983) | 0.938 (0.924-0.947) | 0.963 (0.960-0.966) |
| oracle specificity at sensitivity 0.85 | 0.918 | 0.989 | 0.990 | 0.894 (0.865-0.912) | 0.924 |
| shipped cutoff: sensitivity | 0.854 | 0.959 | 0.955 (0.912-0.983) | **0.707** (0.631-0.814) | 0.988 |
| shipped cutoff: specificity | 0.900 | 0.950 | 0.862 (0.659-0.964) | 0.967 | 0.836 (0.796-0.857) |
| runs meeting both targets (of 25) | 10* | 25 | 20 | 0 | 18 |
| EM re-set: sensitivity / specificity | 0.841 / 0.920 | 0.899 / 0.982 | 0.943 / 0.905 | 0.607 / 0.987 | 0.914 / 0.902 |
| EM: runs meeting both | 12* | 24 | 21 | 0 | 25 |
| rate re-set: sensitivity / specificity | 0.846 / 0.915 | 0.964 / 0.917 | 0.953 / 0.877 | 0.675 / 0.972 | 0.954 / 0.868 |
| EM's prevalence estimate (truth) | 0.239 (0.233) | 0.085 (0.067) | 0.132 (0.065) | 0.314 (0.449) | 0.504 (0.406) |
| median logit, referable / not | 3.7 / -3.7 | 7.0 / -6.6 | 7.0 / -4.3 | 2.1 / -6.3 | 8.1 / -5.9 |

\* Phone rows are per run on its own fold's 257 patients, so they scatter more than the pooled
cross-validation verdict (0.854 / 0.900, 4 of 5 seeds), which they reproduce on average.

### 3.3 Reading

1. **The ranking travels.** On every camera the models never saw, AUROC is 0.938-0.978 and the
   specificity a perfectly placed cutoff would give at sensitivity 0.85 is 0.894-0.990, above the
   0.825 bar everywhere. If each camera's cutoff were right, every camera would pass.
2. **The cutoff does not travel.** The same phone-placed cutoff gives sensitivity 0.707 on DDR, 0.955
   on Nikon and 0.988 on APTOS. On Nikon and APTOS it errs safe (over-referral: Nikon specificity down
   to 0.66 in the worst run); on DDR it errs dangerous (sensitivity 0.63-0.81, no run passes). The
   median logits show why: DDR's referable photos score far lower (2.1) than the phone's (3.7), the
   score compression the project first met on the phone (REPORT §10.8), while APTOS's and the
   tabletop cameras' referable photos score far higher (7-8).
3. **Label-free re-setting helps only where the shift is mild.** EM moved APTOS from 18 to 25 runs
   meeting both targets and Nikon from 20 to 21, but made DDR worse (0.707 to 0.607 sensitivity):
   with compressed referable scores, EM under-estimates the disease rate (0.31 against 0.45) and
   raises the cutoff, as REPORT §10.8 predicted for compressed scores. `rate` behaves the same way.
   No label-free method tonight rescued the camera that needed it most.
4. **Tabletop cameras are the easy direction.** A phone-trained model with a phone-placed cutoff is
   conservative on tabletop photos (sensitivity 0.955-0.959 on Canon and Nikon): tabletop photos are
   clearer and the referable ones score higher. The hard direction is a camera or population whose
   referable photos look milder to the model than the phone's.

### 3.4 Caveats

- DDR and APTOS are scored photo by photo, without the per-patient rule (no patient ids); the rule
  gains specificity on real patients (REPORT §10.15), so their specificity is likely understated.
- Their case mix is enriched (41-45 % referable against 6-23 %), their grading protocols differ from
  BRSET's, and their quality is uncontrolled (every photo counted as gradable). Part of DDR's low
  sensitivity is a grading boundary at moderate NPDR (section 3.5), but not all of it.
- Development evidence only: no bar is judged, and nothing here is a one-look test.

### 3.5 Three follow-up readings

**Who is referred, by grade** (share referred at the shipped cutoff, by the patient's worst ICDR grade;
mean over runs):

| | grade 0 | 1 (mild) | 2 (moderate) | 3 (severe) | 4 (PDR) |
|---|---|---|---|---|---|
| Nikon | 0.133 | 0.754 | 0.924 | 1.000 | 0.979 |
| APTOS | 0.017 | 0.879 | 0.989 | 0.994 | 0.983 |
| DDR | 0.021 | 0.147 | 0.669 | 0.946 | 0.833 |

Each camera fails differently. Nikon's specificity loss is healthy eyes (13 % of grade-0 patients
referred, against 2 % on DDR and APTOS): a camera-specific false-positive pattern [TODO: look at the
highest-scoring grade-0 Nikon photos]. APTOS's is mild DR (88 % of grade-1 photos referred): the
model treats APTOS's mild as referable, a grading-boundary effect. DDR's sensitivity loss is mostly
moderate NPDR (a third of grade-2 photos missed), again plausibly a boundary, but 17 % of its PDR
photos are missed too, which no boundary explains. [VERIFY: whether DDR's grade-4 photos include
laser-treated eyes, which look different from untreated PDR.]

**When the site grades its own referable patients** (the rule's own Weibull placement on n of the
site's referable patients, judged on the rest; 200 draws per run, mean over runs; target 0.85):

| | n = 10 | n = 30 | n = 100 |
|---|---|---|---|
| Nikon sensitivity (SD) / specificity | 0.881 (0.088) / 0.950 | 0.856 (0.066) / 0.982 | 0.851 (0.052) / 0.989 |
| DDR | 0.837 (0.097) / 0.838 | 0.847 (0.063) / 0.869 | 0.849 (0.035) / 0.886 |
| APTOS | 0.881 (0.091) / 0.905 | 0.855 (0.060) / 0.920 | 0.850 (0.037) / 0.923 |

Local labels remove the camera's bias completely: sensitivity lands on target on every camera,
including DDR (0.707 shipped). What they cannot remove is the noise of a small sample: with 30
referable patients the SD of sensitivity is about 0.06, so about half of sites aiming at 0.85 land
below it. Aiming at 0.875 with 30-100 local referable patients met both targets in 70-79 % of draws on
Nikon and APTOS and 29-51 % on DDR (`extras/local_recalibration.csv`).

**Seed ensembles** (one device per fold = the mean of its five seeds' scores, cutoff on the fold's
validation patients): AUROC rises slightly everywhere (phone 0.947 to 0.954, Nikon 0.978 to 0.980, DDR
0.938 to 0.945, APTOS 0.963 to 0.964), but the operating point moves exactly as before (DDR sensitivity
0.713). Ensembling buys ranking, not transfer, at five times the compute.

**`rate` with the clinic's true referable rate** (as if known): sensitivity / specificity phone 0.842 /
0.921, Canon 0.947 / 0.931, Nikon 0.924 / 0.929, DDR 0.831 / 0.909, APTOS 0.847 / 0.922. The rule
itself is close to uniform across cameras; what failed on DDR was EM's estimate of the rate.
[TODO: grading-budget comparison, `budget` job: random graded sample -> Weibull vs rate.]

### 3.6 Training on a third camera (mixed + Nikon)

[TODO: fold 0, seeds 0-4, job 5214144; compare with the fold-0 CV runs on phone, Canon, DDR, APTOS.]

## 4. Diagnosis: where cross-camera accuracy goes

1. **Not mainly in the ranking.** The frozen models rank every unseen camera well enough to pass with
   a correctly placed cutoff (oracle specificity 0.894-0.990 at sensitivity 0.85). The phone itself,
   in-domain, is among the hardest (0.918).
2. **Mainly in the operating point.** A cutoff placed on phone validation patients lands anywhere
   from sensitivity 0.71 (DDR) to 0.99 (APTOS). This repeats, on three new cameras, what the project
   found going from tabletop to phone (REPORT §10.8): cameras compress or stretch the score scale.
3. **Partly in where graders draw the line.** On APTOS and DDR the errors sit at the mild/moderate
   boundary (section 3.5), which a model trained on BRSET/mBRSET grades cannot know.
4. **Partly in camera-specific false positives** (Nikon healthy eyes, 13 % referred).
5. **Not fixable by unlabelled data alone.** EM-based re-setting depends on the Platt map holding;
   under compression it under-reads the disease rate and makes things worse (DDR). Knowing the rate
   fixes it (`rate` with the true rate).
6. **Quality is camera-specific too.** AutoMorph's EyePACS-trained quality model rejected 51 % of
   mBRSET phone photos (tonight's vessel run), while mBRSET's own grading left only 6 of 1,291
   patients without a gradable photo (REPORT §10.19). The device has no quality model of its own; the
   dataset's quality label stands in for it [CHANGELOG.md:278].

## 5. What to do next, ranked

Each item: evidence, expected gain, cost, and how to test it without spending the Messidor-2 look.

1. **Ship a site-calibration protocol, not a single cutoff.** Evidence: section 3 (oracle passes
   everywhere; shipped cutoff fails on DDR; local labels recentre sensitivity on every camera; `rate`
   with a known referable rate is near-uniform). Protocol to test: the device starts with the shipped
   cutoff, a grader over-reads a random sample of the first n patients, and the cutoff is re-set from
   them [TODO: Weibull or rate, and n, from the budget job]. Cost: grader time at each new site; no
   retraining. Test: the atlas already supports it; register it as a reported-not-judged row in the
   Messidor-2 plan.
2. **Treat the Messidor-2 target as a tabletop question.** On tabletop-like cameras (Canon, Nikon,
   APTOS) the shipped cutoff errs toward over-referral, so the binding risk there is specificity, not
   sensitivity (section 6). Decide before registering §10.20.
3. **Train on more cameras, then measure the operating-point spread, not just AUROC.** [TODO: result
   of mixed + Nikon.] The success measure for any multi-camera training is how far sensitivity at the
   shipped cutoff moves across cameras (here 0.71-0.99), because ranking is already adequate.
   GDRNet's FundusAug and domain-class re-balancing (DGDR) target the same shift and are the natural
   next step if more cameras help.
4. **Give the device its own quality gate.** Train the existing `quality` target (LABEL_REGISTRY) on
   BRSET and mBRSET quality labels and check it on each camera, so retakes do not depend on a dataset's
   grading. AutoMorph's 51 % phone rejection shows a borrowed quality model will not do.
5. **Cut the cutoff noise at home.** The final device should place its cutoff on more referable
   validation patients than 30 (simulated SD 0.057 at this size, 0.021 at 300; REPORT.md:1745-1747),
   for example by pooling the cross-validation folds' out-of-fold scores for a final model trained on
   everything. Seed ensembles add a little ranking but nothing to transfer.
6. **Edema in the referral rule.** Step 1 kept rule A on a knife edge; rule B at target 0.85 meets
   both targets on IDx-DR's definition on mBRSET (0.861 / 0.885). Worth a dedicated test, but it is a
   phone-specific gain of about 0.02 sensitivity, smaller than any camera effect above.
7. **Do not repeat:** test-time AdaBN for the operating point (cuts sensitivity, REPORT §10.8,
   §10.18), the anchor threshold (fails under compression), the phone simulator as a substitute for
   phone labels (REPORT §10.14), label-free updating in the field (REPORT §10.18).

## 6. What the atlas means for the Messidor-2 test (REPORT §10.20)

Messidor-2 is a tabletop camera (Topcon TRC NW6) with an enriched case mix (26 % of photos referable,
REPORT §10.20). On every tabletop-like camera tonight the phone-placed cutoff gave high sensitivity
(0.955-0.988) and lower specificity (Nikon 0.862, worst run 0.659; APTOS 0.836), and raising the
validation target from 0.85 to 0.875 bought almost no sensitivity there (Nikon 0.955 to 0.961, APTOS
0.988 to 0.991) for about 0.03 of specificity (Nikon 0.862 to 0.831, APTOS 0.836 to 0.829). The draft
chose 0.875 for the phone, where sensitivity was the binding endpoint. On a tabletop camera the binding
endpoint is likely specificity, and 0.875 moves the wrong way. Options for the author before
registration: keep 0.85 as the primary (the rule the lockbox and cross-validation judged), or keep 0.875
and accept the risk; in either case add the label-free EM re-set as a reported-not-judged row, since it
raised specificity on Nikon (0.862 to 0.905) and APTOS (0.836 to 0.902) while keeping sensitivity above
0.91, but report that it failed on DDR. If Messidor-2 behaves like DDR instead (compressed referable
scores), sensitivity is the risk and no label-free method tonight would have helped.

## 7. Limitations

- Everything tonight is development evidence: no pre-registered bar, no one-look data.
- DDR and APTOS are photo-level, enriched, and graded by other protocols; their specificity is
  probably understated and their grade boundaries differ.
- The Nikon result uses every Nikon patient; the earlier §10.8 Nikon numbers used a different model.
- The training experiment (section 3.6) is one fold and five seeds.
- No new handheld camera was available: every unseen camera tonight is tabletop or mixed, so the
  atlas says little about a second phone.

## 0. Summary (to move to the top)

[TODO]
