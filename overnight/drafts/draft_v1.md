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

[TODO: section 3 when the atlas finishes]
