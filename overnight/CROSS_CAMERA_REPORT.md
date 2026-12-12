# RetinaReach across cameras: where accuracy goes when the camera changes, and how to keep it

Final version (overnight, 11 December 2026; drafts v1-v7 in `overnight/drafts/`, reviews in
`overnight/REVIEW.md`, assumptions in `overnight/ASSUMPTIONS.md`). Sources: REPORT.md (branch `retinareach`), CHANGELOG.md, the
line-referenced fact sheet `overnight/factsheet_sources.md`, and tonight's runs (`camera_atlas.py`,
`external_cutoffs.py`). Every number from tonight is development evidence: no pre-registered bar is
judged, and Messidor-2, the reserved one-look test, was not touched.

## Summary

- **The ranking travels; the cutoff does not.** The 25 frozen cross-validation models rank three
  datasets they never saw well enough to pass IDx-DR's targets at a correctly placed cutoff (oracle
  specificity at sensitivity 0.85: Nikon 0.990, APTOS 0.924, DDR 0.894; the phone itself 0.918). But
  the cutoff they ship with lands at sensitivity 0.955 on Nikon, 0.988 on APTOS and **0.707 on DDR**.
- **Unlabelled data cannot be trusted to fix it.** Label-free re-thresholding (EM) helped the cameras
  that over-referred and hurt the one that under-referred (DDR 0.707 to 0.607). Given each site's true
  referable rate, the `rate` rule is nearly uniform across cameras (sensitivity 0.83-0.95, specificity
  0.91-0.93): what fails is estimating that rate without labels.
- **A small, structured amount of local grading does fix it, where the camera has headroom.** A cutoff
  placed on a site's own graded referable patients recentres sensitivity on every camera. Placed at an
  order statistic it carries a finite-sample guarantee (sensitivity at least 0.85 with 90 % confidence),
  and a certification rule built on it (section 4.4) certified most simulated APTOS and Nikon sites
  after a few hundred graded patients, with about 90 % of certified sites meeting both targets and at
  most 11 % of all sites certified while failing (bound: 20 %). On DDR it was rightly cautious; on the
  phone the simulated sites were too small to judge.
- **Each camera fails differently, and not always because of the camera.** Almost all of Nikon's
  DR-free photos come from people without diabetes, and about half of its false positives are other eye
  disease (vascular occlusion, haemorrhage, scars); APTOS's false positives are mild DR read as
  referable; DDR misses a third of moderate NPDR and 17 % of PDR.
- **Three model-side levers each buy a little ranking and none fixes the cutoff.** Averaging five seeds,
  adding a third training camera (BRSET Nikon) and test-time augmentation (four flips) raised AUROC or
  oracle specificity by 0.001-0.008 on the unseen cameras, often in every paired run, and under every one
  of them the shipped cutoff's sensitivity on DDR ended at 0.71.
- **Recommendations:** ship a site-calibration protocol rather than one cutoff; reconsider the Messidor-2
  plan's 0.875 target (it costs specificity on tabletop-like cameras and helped only on the phone);
  judge any model change by how narrowly it holds the operating point across cameras, not by AUROC;
  give the device its own quality gate.

*Reading guide:* the summary stands alone; §3.2-3.3 (with Figure 1) are the atlas, §3.6 the model-side
changes, §4.4 the site protocol, §6 the ranked plan, §7 what this means for the Messidor-2 test. §2 and
§4.1-4.3 are supporting detail.

## 1. The problem

A screening model is useful only on the camera the clinic owns. RetinaReach targets a handheld phone
camera (mBRSET: 5,164 photos of 1,291 people with diabetes in Itabuna, Bahia, Brazil
[mBRSET/README.md:19]), but a deployed device will meet other phones, tabletop cameras, populations and
graders. The bar is IDx-DR's: in its pivotal trial the pre-specified superiority endpoints were
sensitivity 85.0 % and specificity 82.5 % for "more than mild DR" (ETDRS level 35 or higher and/or
macular edema, worse eye), and the device reached 87.2 % (95 % CI 81.8-91.2) and 90.7 % (88.3-92.7) on
819 participants (Abràmoff et al., npj Digit Med 2018;1:39, doi:10.1038/s41746-018-0040-6).

A camera change hurts in four distinct ways, each with its own fix:

| failure | what it looks like | fix |
|---|---|---|
| ranking | AUROC and oracle specificity fall | better features: more cameras, local labels, augmentation |
| operating point | ranking holds, but a fixed cutoff lands at the wrong sensitivity | re-set the cutoff, with or without labels |
| quality | more ungradable or degraded photos | a quality gate and retakes |
| labels and case mix | other graders, other disease, other people | not a model error; must be separated from the rest |

## 2. What the project had already established

Each bullet names the model it describes.

- **Canon-trained MobileNetV4-Small (384 px) on the phone.** At a threshold set on BRSET, AUROC fell
  from 0.988 to 0.895 but sensitivity halved, 0.880 to 0.535 [REPORT.md:364-365]. The flags that fired
  were mostly right; "the threshold is too strict for this population, not the ranking too weak"
  [REPORT.md:679-681]. Cause: score compression, the phone's referable eyes scoring lower and its
  healthy eyes higher than the tabletop's [REPORT.md:800-802].
- **Test-time adaptation on the same models.** AdaBN raised AUROC 0.913 to 0.926 while sensitivity at
  the shipped threshold fell 0.776 to 0.580 [REPORT.md:2154-2156], because it normalises away the
  calibration pool's disease rate [REPORT.md:741-745]. EM re-thresholding worked on unadapted scores
  and failed after AdaBN [REPORT.md:774-777]; the anchor method failed on real cameras
  [REPORT.md:798-799]; `em2` and `rate` were only simulated [REPORT.md:822, 843-848].
- **Phone labels close the gap (phone-ceiling arms).** Oracle specificity at sensitivity 0.85: `mixed`
  (Canon + phone) 0.889, phone-only 0.868, Canon-only 0.801, Canon + AdaBN 0.819 [CHANGELOG.md:236]. A
  phone simulator closed 58-70 % of the image-statistics gap [REPORT.md:987-988] but did not move the
  phone result [REPORT.md:1408].
- **The frozen recipe (`mixed`, MobileNetV4-Medium, 512 px, per-patient cutoff).** Placing the cutoff on
  validation patients returned 0.10-0.12 of per-patient specificity [REPORT.md:1657]. It passed the
  lockbox (0.891 / 0.920) [REPORT.md:1849] and the cross-validation on every mBRSET patient for
  referable DR (0.854 / 0.900), and failed IDx-DR's definition by about two patients (0.844 / 0.904)
  [REPORT.md:2750-2765].
- **Cutoff placement is noisy at home too.** With 30 referable validation patients per fold, fold-mean
  cutoffs ranged 0.115-0.523 and test sensitivity 0.810-0.888 [REPORT.md:2771-2781]; simulated SD 0.057
  at this size, 0.021 at 300 [REPORT.md:1745-1747].
- **Other cameras.** With an earlier Canon-trained model the held-out Nikon passed per patient (0.954 /
  0.933) [REPORT.md:825-826]; ODIR-5K showed the phone's drift [REPORT.md:647-649]. APTOS, DDR, EyePACS,
  IDRiD and FGADR had never been DR test sets.
- **The field.** In the deployment simulation no label-free updating improved the model
  [REPORT.md:2547-2549].

## 3. Tonight's camera atlas

### 3.1 Method

The 25 frozen cross-validation models scored every photo of three unseen datasets (`camera_atlas.py`;
jobs 5214139-5214141, 3-6 minutes each on one GPU). Checks first: re-scoring 64 of fold 0's own mBRSET
test photos matched the saved scores to 2.7e-8, and the analysis recomputed REPORT §10.19's primary
result exactly (0.8542 / 0.9002).

| dataset | camera, place | scored | referable | unit |
|---|---|---|---|---|
| mBRSET phone (reference) | handheld phone, Brazil | 257 per fold, out of fold | 23 % | patient |
| BRSET Canon (reference) | Canon CR tabletop, Brazil; trained camera, held-out patients | 1,061 per run | 6.7 % | patient |
| BRSET Nikon | Nikon NF5050 tabletop, Brazil; never trained on | 2,800 patients | 6.5 % | patient |
| DDR | many camera types, China (Li T et al., Inf Sci 2019;501:511-22: 13,673 photos of 9,598 patients, graded in six classes by seven graders; 147 hospitals in 23 provinces and 42 camera types according to papers citing it, not its abstract) | 12,522 photos | 45 % | photo |
| APTOS 2019 | Aravind Eye Hospital, India [GDRBench README:65] | 3,662 photos | 41 % | photo |

DDR and APTOS have no patient ids, so each photo is a one-photo patient and counts as gradable.

Terms used below:

- **shipped cutoff:** the cutoff each run was frozen with, the Weibull position for validation
  sensitivity 0.85 on its own 130 mBRSET phone validation patients (REPORT §10.19);
- **oracle specificity:** specificity at the cutoff that gives sensitivity 0.85 on the dataset itself,
  read off its labels; it measures the ranking at the operating point, not a deployable rule;
- **EM:** re-sets the cutoff from the dataset's unlabelled scores by estimating its referable rate
  (Saerens et al. 2002, as implemented in `retinareach.label_free_threshold`);
- **`rate`:** flags the top share of patients implied by a referable rate (estimated by EM, or given).

### 3.2 Results (mean over 25 runs; range in brackets)

| | phone | Canon | Nikon | DDR | APTOS |
|---|---|---|---|---|---|
| AUROC (per patient; per photo for DDR, APTOS) | 0.947 | 0.990 | 0.978 (0.974-0.983) | 0.938 (0.924-0.947) | 0.963 (0.960-0.966) |
| oracle specificity at sensitivity 0.85 | 0.918 | 0.989 | 0.990 | 0.894 (0.865-0.912) | 0.924 |
| shipped cutoff: sensitivity | 0.854 | 0.959 | 0.955 (0.912-0.983) | **0.707** (0.631-0.814) | 0.988 (0.980-0.997) |
| shipped cutoff: specificity | 0.900 | 0.950 | 0.862 (0.659-0.964) | 0.967 (0.914-0.987) | 0.836 (0.796-0.857) |
| runs meeting both targets (of 25) | see note | 25 | 20 | 0 | 18 |
| EM re-set: sensitivity / specificity | 0.841 / 0.920 | 0.899 / 0.982 | 0.943 / 0.905 | 0.607 / 0.987 | 0.914 / 0.902 |
| EM: runs meeting both | | 24 | 21 | 0 | 25 |
| `rate` re-set (EM's referable rate) | 0.846 / 0.915 | 0.964 / 0.917 | 0.953 / 0.877 | 0.675 / 0.972 | 0.954 / 0.868 |
| `rate` with the true referable rate | 0.842 / 0.921 | 0.947 / 0.931 | 0.924 / 0.929 | 0.831 / 0.909 | 0.847 / 0.922 |
| EM's referable rate (truth) | 0.239 (0.233) | 0.085 (0.067) | 0.132 (0.065) | 0.314 (0.449) | 0.504 (0.406) |
| median logit, referable / not | 3.7 / -3.7 | 7.0 / -6.6 | 7.0 / -4.3 | 2.1 / -6.3 | 8.1 / -5.9 |

Note: the phone column is each run on its own fold's 257 patients; pooled over folds it is the
cross-validation verdict (0.854 / 0.900), which it reproduces on average.

![Shipped-cutoff sensitivity and specificity, and the oracle specificity, per camera](figures/atlas_operating_point.png)

*Figure 1. Left: sensitivity at the cutoff each run shipped with, placed on phone patients. Right:
specificity at that cutoff (blue) and at a cutoff placed on the camera's own labels for sensitivity 0.85
(orange). Dots are means over the 25 runs, lines their range. The orange diamonds clear 0.825 on every
camera; the blue dots on the left scatter from 0.71 to 0.99.*

### 3.3 Reading

1. **The ranking travels.** Every unseen dataset would pass at its own best cutoff (oracle specificity
   0.894-0.990). The phone, in-domain, is among the hardest.
2. **The cutoff does not, and its error has no fixed direction.** Sensitivity at the shipped cutoff is
   0.707 on DDR and 0.955-0.988 on Nikon and APTOS. All three are non-phone cameras, yet two over-refer
   and one under-refers, so "tabletop or phone" does not predict the direction. The median
   logits show the mechanism: DDR's referable photos score lower (2.1) than the phone's (3.7), the
   compression the project first met on the phone, while Nikon's and APTOS's score far higher (7-8).
3. **Label-free re-setting is a coin flip across cameras.** EM fixed the over-referring cameras (APTOS
   specificity 0.836 to 0.902, Nikon 0.862 to 0.905) and broke the under-referring one (DDR sensitivity
   0.707 to 0.607), because it put DDR's referable rate at 0.31 against a true 0.45. With the true rate,
   `rate` is close to uniform everywhere.
4. **Ensembles buy ranking, not transfer.** A device averaging a fold's five seeds raised AUROC a little
   (phone 0.947 to 0.954, DDR 0.938 to 0.945, Nikon and APTOS by 0.001-0.002) and left the operating
   point in place (DDR sensitivity 0.713), for five times the compute.

### 3.4 Who is referred, and why

Share referred at the shipped cutoff, by the patient's worst ICDR grade (mean over runs):

| | grade 0 | 1 (mild) | 2 (moderate) | 3 (severe) | 4 (PDR) |
|---|---|---|---|---|---|
| Nikon | 0.133 | 0.754 | 0.924 | 1.000 | 0.979 |
| APTOS | 0.017 | 0.879 | 0.989 | 0.994 | 0.983 |
| DDR | 0.021 | 0.147 | 0.669 | 0.946 | 0.833 |

- **Nikon: other eye disease in people without diabetes.** Of the 5,287 Nikon photos graded ICDR 0,
  5,266 are from people BRSET records as not diabetic: the Nikon camera served a general clinic, not a
  diabetic screening programme. By BRSET's own finding columns, grade-0 photos with vascular occlusion
  were referred by 56 % of runs, with haemorrhage 50 %, scars 21 % and "other" 21 %, against 7.7 % for
  grade-0 photos with no recorded finding. Photos with another finding account for about half of all
  grade-0 referrals (1,954 photos at 12.8 % against 3,333 at 7.7 %), and 57 % of the 150 most-referred. Poor focus doubles the rate (20 % against 9 %). Much of Nikon's specificity loss is therefore
  an off-label population and referral of eyes that need referral anyway; the residual 7.7 % in clean
  eyes is still above DDR's and APTOS's 2 %.
- **APTOS: a grading boundary.** 88 % of grade-1 (mild) photos are referred; grade 0 only 1.7 %. The
  model reads APTOS's mild as referable.
- **DDR: a boundary, and more.** A third of grade-2 (moderate) photos are missed, plausibly a boundary
  in the other direction, but so are 17 % of PDR photos, which no boundary explains. A look at the nine
  lowest-scoring grade-4 photos found no laser scars. The thumbnails suggested an isolated haemorrhage in
  front of the retina in two or three and no DR lesion in the rest. At about 900 px (11 December; a
  description, not a grader's reading) the nine are six or seven eyes, with repeat photos of the same eye:
  - four show a large isolated haemorrhage or lesion: a boat-shaped haemorrhage like a preretinal one, a
    large dark crescent of haemorrhage over the posterior pole, a round rimmed lesion at the fovea, and a
    yellowish band below the disc (two photos);
  - one shows a swollen, hyperaemic disc (new vessels on the disc, or disc swelling);
  - three show no lesion at all.
  None shows the background lesions (microaneurysms, dot-blot haemorrhages, exudates) that the caught PDR
  photos are full of. So the misses are PDR presenting as an isolated haemorrhage or disc change, plus
  some possible label noise, not a camera artefact.

### 3.5 Caveats

DDR and APTOS are photo-level (the per-patient rule raises specificity, REPORT §10.15, so theirs is
probably understated), enriched (41-45 % referable), graded by other protocols and uncontrolled for
quality. Nothing here is a one-look test.

### 3.6 Three model-side changes, paired against the frozen runs

Each change is compared run by run with the frozen model it modifies (same fold, seed, phone split and
cutoff rule); "higher" counts the paired runs where the change gave the larger value.

**A third training camera (`mixed+Nikon`).** The frozen recipe retrained on fold 0, seeds 0-4, with every
BRSET Nikon patient (5,663 photos, 2,997 patients) added to the tabletop pool; everything else
byte-identical, trainer hash-checked (`overnight/mixnikon.sbatch`, array 5214144, 39-67 minutes per run;
evaluation job 5214227). Nikon is no longer an unseen camera for this arm, so it is compared on the phone,
DDR and APTOS:

| | AUROC | oracle specificity | shipped cutoff, sensitivity | shipped cutoff, specificity |
|---|---|---|---|---|
| phone (fold 0) | 0.981 to 0.981 (1/5 higher) | 0.981 to 0.973 (2/5) | 0.860 to 0.870 | 0.969 to 0.964 |
| DDR | 0.939 to 0.939 (4/5) | 0.894 to 0.896 (4/5) | 0.673 to 0.713 (5/5) | 0.981 to 0.971 (0/5) |
| APTOS | 0.961 to 0.965 (5/5) | 0.923 to 0.927 (5/5) | 0.986 to 0.990 | 0.846 to 0.834 (0/5) |

A third tabletop camera bought a small, consistent ranking gain on the unseen cameras (APTOS in 5 of 5
runs, DDR in 4 of 5), nothing on the phone, and shifted every camera's scores slightly upward: more
referrals everywhere, DDR's sensitivity up 0.04 (still 0.71), specificity down about 0.01. The spread of
shipped-cutoff sensitivity across datasets narrowed only at the bottom (fold 0: 0.673-0.986 to
0.713-0.990).

**Test-time augmentation** (each photo scored as the mean over the four training flips, with each run's
cutoff re-placed on augmented validation scores; `overnight/tta.sbatch`, job 5214251, all 25 runs):

| | AUROC | oracle specificity | shipped cutoff, sensitivity / specificity |
|---|---|---|---|
| phone | 0.947 to 0.951 (20/25 higher) | 0.918 to 0.917 (11/25) | 0.854 / 0.900 to 0.854 / 0.906 |
| Nikon | 0.978 to 0.979 (18/25) | 0.990 to 0.992 (20/25) | 0.955 / 0.862 to 0.958 / 0.861 |
| DDR | 0.938 to 0.941 (25/25) | 0.894 to 0.902 (25/25) | 0.707 / 0.967 to 0.712 / 0.967 |
| APTOS | 0.963 to 0.963 (25/25) | 0.924 to 0.926 (18/25) | 0.988 / 0.836 to 0.989 / 0.836 |

Augmentation gave the most consistent gains of the three (DDR's ranking improved in all 25 runs) for four
times the inference cost, and again left the operating point where it was.

**Seed ensembles** (section 3.3): AUROC up by 0.001-0.007, operating point unchanged, five times the compute.

The three changes agree: the frozen models' ranking can be nudged up by 0.001-0.008, and none of them
brings the shipped cutoff close to the right place on a new camera (the third camera moved DDR's
sensitivity 0.04 the right way and APTOS's the wrong way). Model-side work alone will not solve the
cross-camera problem; the cutoff has to be set at the site.

## 4. Re-setting the cutoff at a new site

If the problem is the operating point, the question is how a new site should set its cutoff and what
that costs in grading. Each protocol below was simulated 200 times per run on each dataset (mean over
the 25 runs), judging the cutoff on the site's patients it did not grade.

### 4.1 Grade some referable patients, place the cutoff on them

The rule's own Weibull placement on n of the site's referable patients (target 0.85):

| | n = 10 | n = 30 | n = 100 |
|---|---|---|---|
| Nikon: sensitivity (SD) / specificity | 0.881 (0.088) / 0.950 | 0.856 (0.066) / 0.982 | 0.851 (0.052) / 0.989 |
| DDR | 0.837 (0.097) / 0.838 | 0.847 (0.063) / 0.869 | 0.849 (0.035) / 0.886 |
| APTOS | 0.881 (0.091) / 0.905 | 0.855 (0.060) / 0.920 | 0.850 (0.037) / 0.923 |

Local labels remove each camera's bias (DDR 0.707 shipped, 0.849 with 100 local referable patients) but
not sampling noise: aimed at 0.85, about half of sites land below it.

### 4.2 Grade a random sample

A site cannot pick out its referable patients; it grades a random sample. With n random graded
patients (target 0.85; "both" = share of simulated sites meeting both targets):

| site (referable rate) | method | n = 100 | n = 400 |
|---|---|---|---|
| Nikon (6.5 %) | Weibull on the sample's referable patients | 0.849 (SD 0.134) / 0.930; both 52 % | 0.854 (0.072) / 0.980; 57 % |
| | `rate` with the sample's referable rate | 0.912 (0.038) / 0.928; both 82 % | 0.922 (0.018) / 0.929; 84 % |
| APTOS (41 %) | Weibull | 0.852 (0.055) / 0.922; 54 % | 0.850 (0.029) / 0.924; 52 % |
| | `rate` | 0.844 (0.062) / 0.919; 47 % | 0.846 (0.031) / 0.921; 44 % |
| DDR (45 %) | Weibull | 0.849 (0.051) / 0.877; 36 % | 0.850 (0.027) / 0.890; 48 % |
| | `rate` | 0.825 (0.043) / 0.905; 29 % | 0.829 (0.021) / 0.908; 27 % |

At a low-prevalence site a random sample holds few referable patients (about 6 in 100 on Nikon), so a
cutoff placed on them is erratic, while the sample's referable rate is enough for `rate`. At a
high-prevalence site the Weibull placement centres better. Aiming higher helps where the ranking has
room: with 400 graded patients and target 0.90, APTOS met both targets in 97 % of sites and Nikon in
78 %, but DDR in 40 % (its specificity falls to 0.808).

How well must a site know its referable rate for `rate`? With the rate given exactly and then 10-20 %
too low or too high (whole dataset, 25 runs):

| | 20 % too low | exact | 20 % too high |
|---|---|---|---|
| APTOS: sensitivity / specificity; runs meeting both | 0.729 / 0.947; 2 of 25 | 0.847 / 0.922; 9 | 0.941 / 0.880; 23 |
| DDR | 0.736 / 0.958; 1 | 0.831 / 0.909; 6 | 0.891 / 0.831; 17 |
| Nikon | 0.905 / 0.939; 18 | 0.924 / 0.929; 22 | 0.937 / 0.920; 23 |
| phone (per fold) | 0.788 / 0.950; 3 | 0.842 / 0.921; 14 | 0.881 / 0.884; 17 |

At low prevalence `rate` barely cares; at high prevalence an underestimate costs about 0.10-0.12 of
sensitivity. When in doubt, a site should overstate its referable rate: 20 % too high met both targets
in 17-23 of 25 runs on every dataset (this margin was chosen after seeing these numbers, so it is a
suggestion to test, not a result).

### 4.3 A cutoff with a sensitivity guarantee

If a site places its cutoff at the j-th lowest score of n graded referable patients, the share of its
future referable patients at or above that cutoff follows a Beta(n - j + 1, j) distribution (for
continuous scores, whatever the camera). Choosing the largest j with P(Beta >= 0.85) >= 0.90 gives a
cutoff whose sensitivity is at least 0.85 with 90 % confidence. It exists from 15 referable patients
(0.85^15 = 0.087). Simulated (`camera_atlas.py guarantee`):

| | n referable | Weibull: P(sens >= 0.85) / specificity / both | guaranteed: P(sens >= 0.85) / specificity / both |
|---|---|---|---|
| APTOS | 30 | 0.59 / 0.920 / 0.59 | 0.95 / 0.884 / 0.93 |
| APTOS | 50 | 0.53 / 0.923 / 0.53 | 0.95 / 0.896 / 0.95 |
| Nikon | 30 | 0.57 / 0.982 / 0.57 | 0.945 / 0.866 / 0.71 |
| Nikon | 50 | 0.54 / 0.987 / 0.54 | 0.93 / 0.937 / 0.88 |
| DDR | 50 | 0.52 / 0.878 / 0.35 | 0.95 / 0.714 / 0.17 |
| DDR | 100 | 0.51 / 0.886 / 0.42 | 0.89 / 0.821 / 0.44 |
| phone | 30 | 0.55 / 0.889 / 0.36 | 0.90 / 0.650 / 0.22 |

The guarantee keeps its promise in these cells (0.89-0.95 against 0.90). Two cells not shown fell to
0.82-0.84 (the phone at 50, Nikon at 100 referable patients); there the sensitivity is measured on the
site's few remaining referable patients (about 10 and 81), which adds noise of its own. What the
guarantee costs depends on the camera's ranking headroom: little on APTOS and Nikon, where it lifts the
share of sites meeting both targets from about 55 % to 88-95 % once 50 referable patients are graded
(Nikon at 30: 71 %), and too much on DDR and the phone itself, whose specificity cannot absorb a cutoff low enough to guarantee
sensitivity. That is itself useful: it tells a site, from its own graded patients, whether the camera
can be certified at all.

### 4.4 The protocol, end to end

A site grades n patients drawn at random from its own stream; the protocol sets a cutoff and decides
whether to certify the camera; the cutoff is judged on the site's other patients. Two versions were
simulated (200 draws per run, mean over the 25 runs).

**Version 1** (fixed before it ran, commit 57e5ee4): with at least 15 referable patients in the sample,
the guaranteed cutoff, otherwise `rate`; certify if the sample's specificity at that cutoff is at least
0.85.

| site | graded | certified | certified sites meeting both targets |
|---|---|---|---|
| APTOS | 200 / 400 | 96 % / 100 % | 0.916 / 0.907 |
| Nikon | 200 / 400 / 800 | 80 % / 65 % / 95 % | 0.842 / 0.894 / 0.905 |
| DDR | 200 / 400 / 800 | 32 % / 47 % / 65 % | 0.673 / 0.776 / 0.853 |
| phone | 100 / 200 | 19 % / 34 % | 0.264 / 0.284 |

Version 1 has no control over how often a failing site is certified: its specificity check is a point
estimate, and on DDR a third of certified sites at 200 graded patients failed a target.

**Version 2** (written after version 1, to add that control; commit a476112): certify only if the
sample holds at least 15 referable patients, using the guaranteed cutoff, and the one-sided 90 %
Clopper-Pearson lower bound of the sample's specificity at that cutoff is at least 0.825. The cutoff is
set from the referable patients alone, so given the cutoff the bound on the non-referable ones is
valid, and by the union bound the chance that a site is certified while failing a target is at most
0.10 + 0.10 = 0.20, on any camera. Otherwise the site is told to grade more.

| site | graded | certified | certified and failing | certified sites meeting both |
|---|---|---|---|---|
| APTOS | 200 / 400 | 86 % / 100 % | 0.080 / 0.093 | 0.907 / 0.907 |
| Nikon | 400 / 800 | 64 % / 95 % | 0.067 / 0.091 | 0.895 / 0.904 |
| DDR | 400 / 800 | 39 % / 65 % | 0.090 / 0.087 | 0.755 / 0.855 |
| phone | 100 / 200 | 12 % / 29 % | 0.053 / 0.101 | 0.253 / 0.284 |

Reading:

- **The bound held:** the share of sites certified while failing stayed at or below 0.112 on every
  dataset and budget, against 0.20 promised.
- **Where the camera has headroom, it works:** APTOS is certified from about 200 graded patients and
  Nikon from 400-800 (only 6.5 % of Nikon patients are referable, so finding 15 takes about 230), and
  about 90 % of certified sites meet both targets.
- **On DDR it is cautious, rightly:** DDR's ranking leaves little room (oracle specificity 0.894), so
  it certifies under two thirds of sites even at 800 graded patients.
- **On the phone the simulation cannot judge it.** A simulated phone site is one fold of 257 patients;
  after grading 100-200 of them, the cutoff is judged on the 13-36 referable patients left, which is
  too few to measure sensitivity (the low "meeting both" rates are mostly that measurement noise).
  The phone's narrow margin (oracle specificity 0.918) also makes certification rare. Whether the
  protocol works for a real phone clinic needs a larger phone site.
  *Update, 11 December evening (REPORT §10.21, "Planned looks"):* a phone site of the whole cohort
  (1,285 patients, each scored by the run that held it out) answers this. Judged on the whole pool, a
  fixed 800 graded certifies 75-85 % of sites, 89 % of them meet both targets, and 0.085 are certified
  while failing.
- **What a certificate means.** The bound limits how often any site is certified while failing; when
  certification is rare for a camera, a single certificate is weaker evidence, and the certification
  rate itself should be reported with it.

## 5. Diagnosis

1. **Not mainly the ranking:** every unseen dataset passes at its own best cutoff.
2. **Mainly the operating point,** in both directions, and not predictable from camera type.
3. **Partly the graders' mild/moderate boundary** (APTOS, DDR).
4. **Partly the population:** Nikon's DR-free photos come almost entirely from people without diabetes,
   and about half of its false positives are other eye disease.
5. **Not fixable from unlabelled data alone,** because the disease rate is the unknown that matters and
   EM misjudges it under compression.
6. **Quality is camera-specific.** AutoMorph's EyePACS-trained quality model, run tonight for the vessel
   study, passed 10,077 of 10,586 Canon photos (95 %) and 2,512 of 5,163 phone photos (49 %); mBRSET's
   own grading left 6 of 1,291 patients without a gradable photo [REPORT.md:2747-2748]. The device has no
   quality model; the dataset's label stands in for it [CHANGELOG.md:278].

## 6. What to do next, ranked

1. **Ship a site-calibration protocol, not one cutoff** (section 4.4, version 2): grade a random sample
   of the site's patients until at least 15 (better 30) are referable, place the guaranteed cutoff,
   certify only if the specificity bound passes, and report the certification rate. Cost: a few hundred
   over-reads per new site, no retraining. It needs no Messidor-2 data to develop; a prospective check
   needs a partner site, and a larger phone site is needed to judge it on the phone.
2. **Reconsider the Messidor-2 target before registering §10.20** (section 7).
3. **Judge any model change by the spread of the operating point, not by AUROC.** Shipped-cutoff
   sensitivity ranges 0.71-0.99 across tonight's cameras. A third training camera and test-time
   augmentation each added a little ranking and did not narrow that range (section 3.6); a change that
   does narrow it (for example training on many cameras at once, idea 3 below) is worth more than one
   that adds AUROC. Test-time augmentation is the cheapest consistent ranking gain found tonight, if the
   phone can afford four forward passes (the Medium model has not been timed on a phone, REPORT.md:2121).
   *Update, 11 December late evening (REPORT §10.21, "Does a better ranking buy certifications?"):* under
   the site protocol these changes matter a lot. With the default plan, the ensemble plus flips certified
   88 % of whole-cohort phone sites against 63 % for one model, and DDR 82 % against 50 %.
4. **Give the device its own quality gate:** train the existing `quality` target on BRSET and mBRSET
   quality labels and check it per camera. *Update, 11 December evening (REPORT §10.21):* without any gate, specificity falls only
   0.008 on the phone and 0.021 on Nikon, so a gate is worth at most about 0.02 specificity here; its
   real job is to ask for retakes.
5. **Place the final device's cutoff on more referable patients** than 30, for example the pooled
   out-of-fold scores of a model trained on everything (SD 0.057 at 30, 0.021 at 300
   [REPORT.md:1745-1747]).
6. **Do not repeat** AdaBN for the operating point, the anchor threshold, the phone simulator as a
   substitute for phone labels, or label-free updating in the field (REPORT §10.8, §10.14, §10.18).

## 7. The Messidor-2 test (REPORT §10.20)

**Step 1 (development, run tonight).** `external_cutoffs.py` reproduced §10.19 to 0.00003, then compared
rule A (DR only) with rule B (refer if the DR or the edema score is high) on the cross-validation's
out-of-fold scores:

| rule | target | referable DR | IDx-DR's definition |
|---|---|---|---|
| A | 0.85 | 0.854 / 0.900 (4/5 seeds) | 0.844 / 0.904 (0/5) |
| A | 0.875 | 0.882 / 0.852 (4/5) | 0.873 / 0.856 (4/5) |
| B | 0.85 | 0.870 / 0.881 (5/5) | 0.861 / 0.885 (3/5) |
| B | 0.875 | 0.888 / 0.841 (4/5) | 0.881 / 0.846 (4/5) |

The criterion committed before the run kept rule A: at 0.875, B gained 0.0085 sensitivity and lost
0.0101 specificity, against 0.010 allowed.

**The same rules on Nikon** (IDx-DR's definition, 2,800 patients, 185 positive; 25 runs):

| rule | target | sensitivity / specificity | runs meeting both |
|---|---|---|---|
| A | 0.85 | 0.956 / 0.863 | 20 |
| A | 0.875 | 0.962 / 0.832 | 16 |
| B | 0.85 | 0.959 / 0.849 | 17 |
| B | 0.875 | 0.963 / 0.825 | 13 |

On a tabletop camera that over-refers, both the edema rule and the higher target buy almost no
sensitivity and spend the specificity margin.

**What this means for Messidor-2.** Messidor-2 is a tabletop camera (Topcon TRC NW6) with 26 % of photos
referable, 76 % of those grade 2 (347 of 457; REPORT §10.20). If it behaves like Nikon or APTOS, the
binding endpoint is specificity, and the 0.875 target (chosen for the phone, where sensitivity binds)
moves the wrong way. If it behaves like DDR, the binding endpoint is sensitivity on moderate NPDR, the
grade that makes up three quarters of Messidor-2's referable photos. The atlas cannot say which.
Suggestions before registration: state in the plan that both directions are possible; consider 0.85 as
the primary (the rule the lockbox and cross-validation judged) with 0.875 reported; and add, as reported
rather than judged, the EM re-set and the site protocol of section 4.4 simulated on Messidor-2's own
labels after the primary is computed. The choice of target is the author's.

## 8. Ideas not tested tonight

1. **Detect a new camera automatically.** A camera probe on the trunk calls 0.997 of real phone photos
   handheld [REPORT.md:1023-1025]; an open-set detector on the embedding could tell the device it is on
   an unfamiliar camera and must run the site protocol. *Update, 11 December evening (REPORT §10.21):* tested as an
   unsupervised distance on the trunk embedding, it does not work (AUROC 0.66-0.73 per photo; 28-72 % of
   unfamiliar sites flagged at 25 photos); the trunk hardly sees the camera.
2. **Sequential grading.** Grade until the version-2 bounds pass or a budget runs out, instead of a
   fixed n; with an alpha-spending rule the error control survives the repeated looks.
3. **Train on public multi-camera sets** (DDR, APTOS, EyePACS) under the GDRBench domain-generalisation
   protocol (DGDR README), with Messidor-2 as the external test: the largest lever for ranking on
   unfamiliar cameras, at the price of losing DDR and APTOS as test sets.
4. **GDRNet's FundusAug and domain-class re-balancing** (DGDR, MICCAI 2023), judged by operating-point
   spread across the atlas cameras.
5. **An "other disease" output.** Half of Nikon's false positives are vascular occlusions, haemorrhages
   and scars; a second head trained on BRSET's finding columns could route them as "refer, not DR".
6. **A grade-aware output.** An ordinal head (expected ICDR grade) would let a site move the
   mild/moderate boundary with a few graded examples.

## 9. Limitations

- Development evidence only; no one-look data.
- DDR and APTOS: photo-level, enriched, other graders, no quality control.
- The site simulations treat each dataset as one site, with no drift and graders who agree with the
  dataset's labels.
- One fold (five seeds) for the training experiment.
- No second handheld camera exists in the data, so nothing tonight measures a new phone.

## Appendix: what ran tonight and how to reproduce it

On the lab box, from `~/Oculomics`:

    sbatch ... overnight/atlas.sbatch <brset_nikon|ddr|aptos> <root>   # GPU, 3-6 min each
    PY="env PYTHONPATH=$PWD .venv/bin/python"
    $PY camera_atlas.py analyze --brset-root <BRSET> --out exp_atlas/atlas
    $PY camera_atlas.py extras --out exp_atlas/extras          # grade breakdown, local labels, ensembles
    $PY camera_atlas.py budget [--target 0.875] --out exp_atlas/budget
    $PY camera_atlas.py guarantee --out exp_atlas/guarantee
    $PY camera_atlas.py protocol [--version 2] --out exp_atlas/protocol
    $PY external_cutoffs.py --root <mBRSET> --out exp_external/step1
    sbatch ... --array=0-4 overnight/mixnikon.sbatch                  # training, about 1-2.5 h per seed
    sbatch ... --dependency=afterok:<array> overnight/mixnikon_eval.sbatch   # collect, score, analyze, compare
    sbatch ... overnight/tta.sbatch                                  # test-time augmentation, score-phone + atlas

Tests: `tests/test_camera_atlas.py` (22), `tests/test_external_cutoffs.py` (8).
Figure: `python3 overnight/figures/make_atlas_figure.py <atlas_runs.csv> <out.png>`.
