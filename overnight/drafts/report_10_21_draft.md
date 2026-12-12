### 10.21 The frozen models on cameras they never saw, and how a new site should set its cutoff (11 December 2026; development, no bar judged)

**Why.** Every mBRSET patient has now been a test patient (§10.19), and Messidor-2 is reserved for one
look (§10.20). Before spending that look, this asks what the frozen models do on every other labelled DR
dataset on the box, and what a new site would need to do about it. Nothing here is a one-look test;
Messidor-2 was not touched (`camera_atlas.py` refuses it). The full write-up, with every number's
source, is `overnight/CROSS_CAMERA_REPORT.md`.

**What ran.** `camera_atlas.py` (tests: `tests/test_camera_atlas.py`, 22) scored every photo of BRSET's
Nikon NF5050 camera (2,800 patients, the 10 also photographed on the Canon dropped), DDR (12,522 graded
photos, China) and APTOS 2019 (3,662 photos, India) with the 25 cross-validation checkpoints (jobs
5214139-5214141). Checks first: re-scoring 64 of fold 0's own mBRSET test photos matched the saved scores
to 2.7e-8, and the analysis recomputed this section's predecessor's primary result exactly (0.8542 /
0.9002). DDR and APTOS have no patient ids and are scored photo by photo. Each run keeps its shipped
cutoff (Weibull position, validation sensitivity 0.85, on its own phone validation patients).

**Results** (mean over 25 runs; sensitivity / specificity at the shipped cutoff; oracle = specificity at
the dataset's own sensitivity-0.85 cutoff):

| | phone (out of fold) | Canon (held-out patients) | Nikon | DDR | APTOS |
|---|---|---|---|---|---|
| AUROC | 0.947 | 0.990 | 0.978 | 0.938 | 0.963 |
| oracle specificity | 0.918 | 0.989 | 0.990 | 0.894 | 0.924 |
| shipped cutoff | 0.854 / 0.900 | 0.959 / 0.950 | 0.955 / 0.862 | 0.707 / 0.967 | 0.988 / 0.836 |
| runs meeting both | | 25 | 20 | 0 | 18 |
| EM re-set | 0.841 / 0.920 | 0.899 / 0.982 | 0.943 / 0.905 | 0.607 / 0.987 | 0.914 / 0.902 |
| `rate`, true referable rate | 0.842 / 0.921 | 0.947 / 0.931 | 0.924 / 0.929 | 0.831 / 0.909 | 0.847 / 0.922 |

- The ranking travels (every dataset would pass at its own cutoff); the shipped cutoff does not, in either
  direction. EM, the label-free re-set, fixed the over-referring datasets and made DDR worse (it read DDR's
  referable rate as 0.31 against 0.45). Given the true rate, `rate` is close to uniform.
- By grade: Nikon refers 13 % of grade-0 patients, mostly other eye disease in people without diabetes
  (5,266 of the 5,287 grade-0 Nikon photos; vascular occlusion 56 %, haemorrhage 50 % referred, clean
  eyes 7.7 %); APTOS refers 88 % of grade-1 photos (a grading boundary); DDR misses 33 % of grade 2 and
  17 % of grade 4.
- A seed ensemble per fold raised AUROC by about 0.007 and left the operating point in place.

**A new site's cutoff** (simulated, 200 draws per run; `extras`, `budget`, `guarantee`, `protocol`):

- A cutoff placed on a site's own graded referable patients recentres sensitivity on every camera (DDR
  0.707 to 0.849 with 100), with SD about 0.06 at 30 patients.
- From a random graded sample, `rate` with the sample's referable rate suits a low-prevalence site
  (Nikon, 100 graded: 0.912 / 0.928, both targets in 82 % of sites); the Weibull placement suits a
  high-prevalence one.
- An order-statistic cutoff guarantees sensitivity >= 0.85 with 90 % confidence from 15 referable
  patients; it is cheap where the ranking has headroom (APTOS, Nikon) and costly where it does not (DDR,
  the phone).
- A certification rule (version 2, written after version 1 failed to control false certification):
  certify only with >= 15 referable graded patients, the guaranteed cutoff, and a 90 % lower bound of the
  sample's specificity >= 0.825. By the union bound P(certified and failing) <= 0.20; simulated it stayed
  <= 0.112 everywhere. It certified APTOS from about 200 graded patients and Nikon from 400-800, with
  about 90 % of certified sites meeting both targets, and was cautious on DDR. Simulated phone sites (one
  fold, 257 patients) were too small to judge it.

**Messidor-2 plan (§10.20).** Step 1's rules on Nikon (IDx-DR's definition): rule A 0.956 / 0.863 at 0.85
and 0.962 / 0.832 at 0.875 (20 and 16 runs meeting both); rule B adds no sensitivity. On a tabletop camera
that over-refers, the 0.875 target spends the specificity margin; on one that compresses scores like DDR,
sensitivity binds. The atlas cannot tell which Messidor-2 will be; see the write-up's section 7 before
registering.

**Three model-side changes, paired with the frozen runs.** (1) `mixed+Nikon`: the frozen recipe retrained
on fold 0, seeds 0-4, with every BRSET Nikon patient added to the tabletop pool, everything else
identical (array 5214144; evaluation 5214227). On DDR and APTOS, AUROC +0.001 / +0.004 and oracle
specificity +0.003 / +0.004 (4/5 and 5/5 runs higher); the shipped cutoff referred more everywhere (DDR
sensitivity 0.673 to 0.713, all 5 runs; specificity down about 0.01); nothing on the phone. (2)
Test-time augmentation, the mean over the four training flips with cutoffs re-placed on augmented
validation scores (job 5214251, 25 runs): AUROC +0.004 on the phone (20/25), DDR oracle specificity
+0.008 (25/25), operating points unchanged (DDR sensitivity 0.707 to 0.712). (3) Seed ensembles: AUROC
about +0.007, operating point unchanged. Each nudges the ranking and none moves the shipped cutoff toward
the right place on a new camera; the cutoff has to be set at the site.
