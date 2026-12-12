# Fact sheet: DR screening across cameras (verified against local sources)

Sources and citation keys:
- `REPORT.md` / `CHANGELOG.md` / `README.md` = files in `Oculomics-retinareach-results/` (working tree, branch `retinareach`).
- `DR-branch REPORT.md` / `DR-branch README.md` = `git show origin/disease/diabetic-retinopathy:<file>` (an earlier report, "20–31 August 2026").
- `DGDR/README.md`, `DGDR/GDRBench/README.md` = GDRNet (MICCAI 2023) repo.
- `mBRSET/README.md` = the mBRSET dataset authors' repo.

Rules followed: numbers copied verbatim; the line cited is where the number appears (a range where the sentence wraps); nothing computed; nothing added from memory. Items with no number in any source are listed under "Open questions" at the end.

## Table of contents of REPORT.md (heading -> line)

| Section | Line |
|---|---|
| (title) Oculomics — Project Report, 20 August – 5 September 2026 | 1 |
| 1. Where things stood on 20 August | 25 |
| 2. Codebase audit (20 August) | 51 |
| 3. The architecture decision (22 August) | 92 |
| 4. What was built | 117 |
| 5. Results | 151 |
| 5.1 Three seeds, 384 px (23 August) | 159 |
| 5.2 Seven seeds, V4-Small at 384 px (31 August, first sweep) | 172 |
| 5.3 Replication under the final code (3–5 September) | 223 |
| 5.4 The ladder | 296 |
| 5.5 What is claimable | 312 |
| 6. Deployment | 340 |
| 7. Open items | 392 |
| 8. Since 1 September: hardening, deployment tooling, and beyond DR | 416 |
| 9. Reproduction | 464 |
| 10. RetinaReach: self-calibration + capability gate (24 September; branch `retinareach`) | 494 |
| 10.1 The bar each target must clear on the handheld device (real mBRSET labels) | 504 |
| 10.2 On-device self-calibration: fidelity and cost (Core ML, this Mac) | 534 |
| 10.3 The phone-side code (Swift reference) | 579 |
| 10.4 Choices made in the build (review before the proposal) | 593 |
| 10.5 Mechanism checks and the unfamiliar camera's bar (28 September) | 628 |
| 10.6 First lab-box results: seeds 0 and 3 of 5 (30 September; preliminary) | 644 |
| 10.7 Label-free threshold (2 October; simulated, not yet on real data) | 693 |
| 10.8 Redesign round 1 on real data (3 October; seeds 0 and 3, referable DR) | 735 |
| 10.10 Round 3 of the redesign, built 25 October (not yet run on the Canon checkpoints) | 822 |
| 10.9 Next run (lab box) (note: appears after 10.10 in the file) | 865 |
| 10.11 Simulated phone photos for training (built 30 October ... first box results 2 November, one seed scored) | 884 |
| 10.12 Per-patient referral rule and the whole-field arm (built 2 November; not yet run on the box) | 1041 |
| 10.13 Simulator render /3 and the handheld-trained referees (built 17 November; run on the box 24-27 November, §10.14) | 1083 |
| 10.14 Render /3 on the box: the referees, the /3 arm and mixed_sim (24-27 November; five seeds) | 1406 |
| 10.15 The per-patient cutoff (built and run on the box 28 November; five seeds) | 1542 |
| 10.16 Where the remaining accuracy goes, and the pre-registered next test (29 November; lockbox run 30 November: pass) | 1721 |
| 10.17 Development run: fixes 1-3 together (... not adopted) | 1905 |
| 10.17.1 The larger model alone (... adopted by the rule) | 2027 |
| 10.18 Does the model improve with use? A simulated deployment (... test split run 1 December) | 2128 |
| 10.19 Pre-registration: the frozen recipe on every mBRSET patient (... run 9 December: referable DR pass, IDx-DR's definition fail) | 2593 |
| 10.20 DRAFT pre-registration: the frozen models on Messidor-2, the once-only external test (drafted 10 December 2026; not registered, nothing run) | 2816 |

---

## 1. Datasets, cameras and sample sizes

- Training source BRSET: "train on BRSET (11,405 tabletop images)"; target mBRSET: "4,884 smartphone images, patient-disjoint, never used for training or selection" [REPORT.md:34-36]
- In-domain test "BRSET's held-out split (n = 3,239), zero-shot on all gradable mBRSET images (n = 4,884)"; "patient-grouped 70/10/20 split" [REPORT.md:153-155]
- Public mBRSET v0.1 table: "5,164 images, 1,291 patients"; RetinaReach split "split seed 42, test = 1,032 images" [REPORT.md:506-508]
- mBRSET authors: "Comprising 5164 images from 1291 patients diagnosed with diabetes", captured "via portable cameras" in "Itabuna, Bahia, Brazil" [mBRSET/README.md:19]
- Base rates: mBRSET accuracy must clear "the 82.4 % all-negative base rate"; "BRSET in-domain: 5.5 % prevalence" [REPORT.md:335-336]
- "Referable DR is 5.5 % of tabletop test images and 15.6 % of phone test images (2.8×)" [REPORT.md:675]
- Style-transfer rationale: "mBRSET has ~2.8x BRSET's referable-DR rate"; "mBRSET is all diabetic, so the phone camera has no non-diabetic eyes" [CHANGELOG.md:338]
- Handheld referable-DR target: prevalence "0.176", "55" test positive patients, metadata (intake-form) test AUROC "0.756", image "must reach" "0.794" [REPORT.md:515]
- All mBRSET patients (§10.19): "1,291 mBRSET patients (5,164 photos); 1,287 graded for DR, 299 with referable DR"; "156 have macular edema"; "9 of them have no referable DR", giving "308 referable patients" under IDx-DR's definition [REPORT.md:2602-2605]
- Phone validation split: "486 graded handheld photos, 101 referable, from 129 patients, 36 referable; 1,070 Canon photos, 73 referable" [REPORT.md:1456-1457]
- Phone test split: "972 graded photos, 152 referable, from 258 patients, 55 referable" [REPORT.md:1481]
- Cameras: training on one BRSET camera with the other held out, `--source-camera 'Canon CR' --holdout-camera 'NIKON NF5050'`; "Patients photographed on both cameras are dropped from the held-out camera" [CHANGELOG.md:283]
- Phone-only training set size: "the 3,612 handheld training photos" [REPORT.md:1334]

## 2. Tabletop (BRSET) -> handheld phone (mBRSET) transfer gap: ranking (AUROC)

- Headline: zero-shot AUROC on 4,884 smartphone images "rose from **0.813 → 0.882–0.886** (control, two independent 7-seed sweeps)" [REPORT.md:15-16]
- "**0.904–0.907** with label-free test-time adaptation (transductive AdaBN ...)" [REPORT.md:17-18]
- "the tabletop→smartphone domain gap shrank from **−0.144 → −0.090**" [REPORT.md:20]
- Old recipe (224 px, 5 seeds) control: in-domain "0.957", mBRSET "0.8129 ± 0.0087", gap "−0.144" [REPORT.md:38, 43]; GCG "0.959" / "0.8167 ± 0.0074" / "−0.142" [REPORT.md:44]
- "the paired seed-to-seed noise floor on mBRSET AUROC was **0.0119**" [REPORT.md:48]
- Architecture rationale: "The 14-point domain gap is a *distribution* problem; attention re-weighting operates at the half-point scale." [REPORT.md:108-109]
- 3 seeds, 384 px [REPORT.md:159]: V3-Small ctrl "0.9757 ± 0.0078 | 0.8633 ± 0.0100 | −0.112" [REPORT.md:163]; V4-Small ctrl "0.9769 ± 0.0044 | 0.8871 ± 0.0120 | −0.090" [REPORT.md:165]; V4-Small kd "0.9831 ± 0.0036 | **0.9026 ± 0.0108** | −0.081" [REPORT.md:166]
- 7 seeds (sweep 1): ctrl zero-shot "0.8855 ± 0.0115", BN-adapted "0.8959 ± 0.0073" [REPORT.md:180]; kd "0.8877 ± 0.0193" / "**0.9068 ± 0.0113**" [REPORT.md:181]
- Sweep 1 in-domain "ctrl 0.9756 ± 0.0067, kd 0.9780 ± 0.0071; gap −0.090 for both" [REPORT.md:185-186]
- v2 replication ("the number of record"): ctrl "0.8822 ± 0.0151" zero-shot, "0.8924 ± 0.0088" adapted [REPORT.md:269]; kd "0.8832 ± 0.0297" / "**0.9043 ± 0.0183**" [REPORT.md:270]; in-domain "ctrl 0.9741 ± 0.0077, kd 0.9772 ± 0.0079; gap −0.092 / −0.094" [REPORT.md:274-275]
- Ladder: old baseline "0.813"; V3-Small 384 px "0.863"; V4-Small control "0.886 / 0.882"; + AdaBN "0.896 / 0.892"; + distillation + AdaBN "0.907 / 0.904"; teacher "0.936"; mBRSET-trained ceiling "0.933" [REPORT.md:300-306]
- Ceiling: V4-Small trained on mBRSET, in-domain, "**0.9331 ± 0.0029** (0.9297 / 0.9368 / 0.9328)" [REPORT.md:197-198]; adapted student "(0.907) is within 0.026 of it — 97 % of the ceiling without ever training on a smartphone image" [REPORT.md:200-201]
- Teacher (ConvNeXt-Small, "49.7 M params" [REPORT.md:156]) zero-shot mBRSET "mean 0.936" [REPORT.md:187]
- "Fourteen of the fifteen V4 runs land 0.85–0.92 zero-shot (kd_seed3: 0.849) against an old baseline of 0.80–0.82" [REPORT.md:314-316]
- kd_seed3 zero-shot "0.8489 (the worst), and AdaBN restores it to 0.9084"; re-run "scored 0.8861 zero-shot" [REPORT.md:214-217]
- "The run-to-run SD at a *fixed* seed (≈0.02) is as large as the seed-to-seed SD (0.012)" [REPORT.md:247-248]
- "in-domain val is saturated (0.97–0.99) and cannot rank checkpoints by how well they transfer" [REPORT.md:220]
- README variant of the ladder: "V4-Small, new recipe, 384 px (control, 5 seeds) | 0.882"; "+ distillation + AdaBN | 0.909" [README.md:30-32] (differs from REPORT's 7-seed 0.907 / 0.904 [REPORT.md:304])

## 3. The transfer gap at a threshold: sensitivity, specificity, and where it comes from

- Deployment threshold chosen on BRSET validation for sensitivity >= 0.90: "0.9182 (val sens 0.905, spec 0.996)" [REPORT.md:360]
- BRSET test at that threshold: AUROC "0.9882", sensitivity "0.880", specificity "0.991", PPV "0.867", n "3,230" [REPORT.md:364]
- mBRSET, same threshold: AUROC "0.8945", sensitivity "**0.535**", specificity "0.984", PPV "0.876", NPV "0.908", n "4,884" [REPORT.md:365]
- "sensitivity on smartphone images halves (0.88 → 0.54) while AUROC drops only 0.09. A screening tool ships a threshold, not an AUROC." [REPORT.md:329-331]
- Stated cause (early reading): "its output probabilities are systematically lower on phone captures (the same BatchNorm-statistics mismatch AdaBN corrects)" [REPORT.md:371-372]
- The threshold also fails to carry across quantisation: "0.9182 → 0.7848" [REPORT.md:380]
- RetinaReach gate (seeds 0 and 3): DR on the tabletop camera SUPPORTED, "DR AUROC 0.978 / 0.988, sensitivity at the shipped threshold 0.87 / 0.85"; phone and ODIR "THRESHOLD_DRIFT ... (they rank well; the shipped threshold misses too many)" [REPORT.md:647-649]
- "On the phone the shipped threshold flags 11.3 % as trained (both seeds) and 10.5 % / 8.0 % after AdaBN" [REPORT.md:676-677]
- "sensitivity could not exceed 0.113 / 0.156 ≈ 0.72, below the 0.75 floor" [REPORT.md:678]
- "The flags themselves are mostly right (85–95 % are referable DR; specificity ~98–99 %): the threshold is too strict for this population, not the ranking too weak" [REPORT.md:679-681]
- 5-seed Canon sweep, per patient, shipped threshold: phone "0.815 / 0.762 as trained and 0.655 / 0.958 after full AdaBN (AUROC 0.913 → 0.926), meeting them on no seed" [REPORT.md:827-828]
- Phone-ceiling seed 0: Canon model "AUROC 0.920 vs 0.923" against a phone-trained one, but "at 0.85 sensitivity its test-oracle specificity is 0.79, against 0.86-0.89 for models that saw phone photos. The shift lives at the high-sensitivity end" [REPORT.md:888-890]
- Phone ceiling, five seeds (AUROC / oracle specificity at 0.85 sensitivity, seeds reaching 0.825): "phone-only 0.923 / 0.868 (4/5), mixed 0.935 / 0.889 (5/5), Canon as trained 0.913 / 0.801 (0/5), Canon + AdaBN 0.926 / 0.819 (2/5)" [CHANGELOG.md:236]
- Same entry: "Read: the shift lives at the high-sensitivity end of the ROC, not in overall ranking, so the bar for a label-free fix is about 0.85 (clearly above AdaBN's 0.819), not 0.825." [CHANGELOG.md:236]
- "oracle specificity at sensitivity 0.85 is 0.889 for `mixed`, about 0.80 for the Canon-only model (five seeds, §10.14)" [REPORT.md:2157-2158]
- Score compression (not a uniform shift): under tabletop statistics the phone's healthy eyes score higher than the tabletop's "(mean logit +0.2 / +2.9)" and referable eyes lower "(−2.8 / −1.9)"; "ODIR the same (+2.0 / +2.5, −3.6 / −4.3)" [REPORT.md:800-802]
- Training-time BN running statistics also compress logits: "tabletop mean logit of positives 2.1 / 5.2 as trained vs 10.1 / 12.1 re-estimated" [REPORT.md:757-758]
- Simulation of the phone pattern used "ranks kept and logits compressed to 0.6×" [REPORT.md:845]

## 4. Calibration and test-time adaptation (AdaBN, shallow BN, label-free thresholds)

### 4a. AdaBN in the 7-seed sweeps (ranking)
- AdaBN effect on the control: "**+0.0104 [+0.0024, +0.0185] — significant**" (sweep 1) [REPORT.md:180]; "**+0.0102 [+0.0007, +0.0197] — significant**" (v2) [REPORT.md:269]
- "This is the project's one lever that is significant in two independent sweeps." [REPORT.md:280-281]
- AdaBN on kd: "+0.0191 [+0.0013, +0.0369]" (sweep 1) [REPORT.md:181]; "+0.0210 [−0.0024, +0.0445] n.s." (v2) [REPORT.md:270]
- Distillation x adaptation: "+0.0109 [+0.0020, +0.0198], 6/7, in sweep 1; +0.0119 [−0.0094, +0.0332], 5/7, in v2"; "demoted from "significant" to "suggestive and replicated in direction."" [REPORT.md:283-290]
- "AdaBN results are immune" to training nondeterminism because they are "paired *within* a run" [REPORT.md:258-259]
- The shipped checkpoint `kd_seed1`: zero-shot "0.8945"; "the 0.9189 AdaBN figure needs `--bn-stats adapted`" [REPORT.md:386-388]

### 4b. AdaBN in RetinaReach: ranking up, threshold down (seeds 0 and 3)
- Phone, AUROC trained -> AdaBN "0.894 → 0.935 · 0.906 → 0.923"; sensitivity at shipped threshold "0.638 → 0.572 · 0.645 → 0.487" [REPORT.md:660]
- ODIR, AUROC "0.794 → 0.830 · 0.831 → 0.851"; sensitivity "0.603 → 0.411 · 0.500 → 0.350" [REPORT.md:661]
- Edema the same: "phone sensitivity 0.65 → 0.46 · 0.94 → 0.49" [REPORT.md:663]
- "16 captures already give the full AUROC gain and the same sensitivity as 4,132" [REPORT.md:664-665]
- Hypothesis: "the phone and ODIR populations have ~2.5× BRSET's referable-DR prevalence, so part of the disease signal is normalised away" [REPORT.md:667-668]
- Defect: the post-hoc source prior blend made "sensitivity fell to 0.16 at N = 16, below both endpoints"; fixed by applying the prior in the forward pass (Schneider et al. 2020) [REPORT.md:686-688]

### 4c. Mechanism: prevalence, not camera (redesign round 1)
- Tabletop camera, only pool prevalence changing: "sensitivity at the shipped threshold falls 0.91 → 0.85 → 0.46 as pool prevalence goes 0 → 0.057 → 0.35, with AUROC flat (0.980–0.986)" [REPORT.md:741-743]
- "The phone (0.72 → 0.66 → 0.53 → 0.38, pool prevalence 0 → 0.35) and ODIR (0.51 → 0.31) do the same. AdaBN cannot tell a new camera from a clinic with more disease." [REPORT.md:743-745]
- AUROC with BN stats re-estimated on clean tabletop images: phone "0.894 · 0.906 | 0.906 · 0.923 | 0.935 · 0.923" (as trained | tabletop statistics | AdaBN on the camera) [REPORT.md:753]
- ODIR "0.794 · 0.831 | 0.830 · 0.849 | 0.830 · 0.851" [REPORT.md:754]
- "Camera-specific gain: +0.029 / 0.000 on the phone, 0.000 / +0.002 on ODIR"; "the fair comparison for camera calibration is tabletop statistics" [REPORT.md:758-761]

### 4d. Shallow BN re-estimation and the in-forward prior
- "Recalibrating the first 23–34 of 46 BN layers gives AUROC at or above full AdaBN (phone 0.925–0.933 vs 0.929; ODIR 0.854–0.858 vs 0.841)" [REPORT.md:764-765]
- Sensitivity "back near the unadapted level (phone 0.68–0.69 vs 0.53 full AdaBN, 0.68 unadapted; ODIR 0.51–0.55 vs 0.38). It does not reach the floor on its own (seed 3: 0.62–0.63)." [REPORT.md:766-767]
- Shallow depth fixed: "half the BN layers, `--shallow-frac 0.5`" [REPORT.md:781]
- In-forward prior: "phone sensitivity 0.55 / 0.59 / 0.64 at alpha 0.25 / 0.5 / 0.75, between 0.53 and 0.68) but adds no AUROC: shallow-only dominates it" [REPORT.md:769-771]
- Five-seed camera ladder: "full AdaBN raised AUROC from 0.913 to 0.926 while sensitivity at the shipped threshold fell from 0.776 to 0.580. Shallow recalibration with the EM threshold was the best label-free setting: 0.766 at specificity 0.925" [REPORT.md:2154-2156]
- Same ladder in the changelog: "on the phone the best label-free column is shallow recalibration + EM threshold, sensitivity 0.766 (as trained 0.776)" [CHANGELOG.md:257]

### 4e. Label-free thresholds: em, anchor, em2, rate
- Simulation (source prevalence 0.055, target 0.85 [REPORT.md:707]), shipped / em / anchor: "prevalence 0.156, no score shift | 0.83 | 0.85 | 0.81" [REPORT.md:711]; "scores shifted down 1 logit | 0.51 | 0.37 | 0.83" [REPORT.md:712]; "positives lose a further 0.5 | 0.31 | 0.19 | 0.66" [REPORT.md:713]; "prevalence 0.35, no score shift | 0.85 | 0.86 | 0.75" [REPORT.md:714]
- EM under a score shift reads "almost no disease here" (estimated prevalence 0.002–0.03) [REPORT.md:717]
- Simulated capture count: "from N = 16 captures, 66–80 % of simulated clinics reach the floor (two simulation seeds); from N = 128, 95–99 %" [REPORT.md:722-723]
- EM on real data, unadapted (tabletop statistics) scores: "phone sensitivity 0.72 / 0.83 (estimated prevalence 0.12 / 0.17 vs 0.18 in the pool), ODIR 0.71 / 0.62. After full AdaBN, EM reads the shifted scores as low prevalence (0.07) and sensitivity stays at 0.55 / 0.53." [REPORT.md:774-777]
- Round 2, sensitivity seed 0 · 3 (phone tabletop stats | phone AdaBN | ODIR tabletop stats): shipped "0.66 · 0.70 | 0.57 · 0.49 | 0.59 · 0.45" [REPORT.md:794]; anchor "0.63 · 0.52 | 0.65 · 0.49 | 0.41 · 0.34" [REPORT.md:795]; EM "**0.72 · 0.83** | 0.55 · 0.53 | **0.71 · 0.62**" [REPORT.md:796]
- "*The anchor fails on real data.* It assumed a new camera moves every score together. Real cameras compress the scores instead" [REPORT.md:798-799]
- EM cost: "phone flags 15–23 % vs 13.5 % shipped; specificity 0.95 / 0.88" [REPORT.md:807-808]
- EM convergence: seed 0 at full-pool value "from 8 captures, seed 3's climbs to it by 32–64 (0.70 → 0.82)" [REPORT.md:809-810]
- Share of draws reaching the floor: phone "0.55–0.85 across N = 8 … 512"; ODIR "falls from 0.30 at N = 8 to 0 at N ≥ 64" [REPORT.md:812-814]
- "After full AdaBN no threshold method reaches the floor on either camera." [REPORT.md:815]
- em2 / rate design: `rate` flags the top fraction "`π·0.85 + (1 − π)·(1 − source specificity)`"; in simulation with logits compressed to 0.6×, "`em` on the compressed scores over-flags, `anchor` collapses, and `em2` / `rate` hold 0.85" [REPORT.md:843-848]
- §10.10 heading: round 3 "(not yet run on the Canon checkpoints)" [REPORT.md:822]; changelog: "Round 3's `em2` / `rate` thresholds and matched pool have not been run on these checkpoints yet." [CHANGELOG.md:257]

### 4f. On-device cost of calibration
- "Calibration costs +0.3 ms per screen at the deployed V4-Small/384 (+2.7 ms for V4-Medium/512)" [REPORT.md:556-557]
- "An **fp16 calibrator fails on the ANE**"; calibrator ships fp32: "~0.04–0.2 s per 16 captures on the GPU" [REPORT.md:559-561]
- "The whole self-calibrating payload for the deployed V4-Small is 5.4 MB at int8." [REPORT.md:574]
- Swift vs Python: "camera distance 6e-11", "probabilities within 5e-6"; JPEG decoder difference "moves the calibrated statistics by ~1.5 % of the calibration shift" [REPORT.md:585-589]

## 5. Training arms, backbones, image sizes; what was adopted

- Arms (all `train_phone_ceiling.py` stage-1 recipe): `phone` (mBRSET only); `mixed` = "the Canon train split plus the phone train split, `dr_referable` balanced within each camera", `--phone-share 0.5` [CHANGELOG.md:233]
- mixed_sim = "real phone photos trained with every Canon CR photo re-rendered by phone_sim/3, phone share of draws 0.5" [REPORT.md:1478-1480]
- Phone-only vs Canon + phone: "oracle specificity at 0.85 sensitivity 0.868 against 0.889, AUROC 0.923 against 0.935, five seeds" [REPORT.md:1333-1334]
- Table 2 (phone test, five seeds): AUROC phone-only "0.923 (0.915-0.928)", mixed "0.935 (0.916-0.944)", mixed_sim "0.942 (0.937-0.945)" [REPORT.md:1487]
- Per-patient AUROC "0.913 (0.903-0.929)" / "0.922 (0.906-0.935)" / "0.931 (0.923-0.938)" [REPORT.md:1488]
- Oracle specificity "0.868 (0.823-0.889)" / "0.889 (0.840-0.933)" / "0.899 (0.887-0.905)" [REPORT.md:1489]
- Patients at shipped threshold, sensitivity "0.898" / "0.887" / "0.895" [REPORT.md:1492]; specificity "0.722" / "0.772" / "0.751" [REPORT.md:1493]; seeds meeting both IDx-DR targets "0/5 | 0/5 | 1/5 (seed 0)" [REPORT.md:1494]
- Home camera: "Mixing costs the Canon test nothing measurable (0.972 vs 0.977)" [CHANGELOG.md:236]; mixed_sim on Canon test "0.971 against the Canon-only model's 0.977 (-0.006, 95 % CI -0.018 to +0.006" [REPORT.md:1496-1497]
- Edema: "AdaBN 0.890 vs 0.927 as trained, mixed 0.963" [CHANGELOG.md:236]
- Backbones/sizes in the transfer sweeps: V3-Small 224 px (old) -> V3-Small 384 px -> V4-Small 384 px [REPORT.md:300-302]; deployed "V4-Small, 384 px, 2.82 M params, fp16" [REPORT.md:343], "**0.7 ms**" on the Mac ANE [REPORT.md:347]
- Distillation recipe: "loss = (1−α)·CE + α·T²·KL(teacher ‖ student) ... α = 0.7, T = 4" [REPORT.md:123-124]
- Adopted for the lockbox: "MobileNetV4-Medium (`timm:mobilenetv4_conv_medium.e500_r256_in1k`) at 512 px" [REPORT.md:1826-1827]
- Size/cost: MobileNetV4-Medium "(8.4 M parameters with these two heads, against 2.5 M for Small) at 512 px"; "2.1 ms on the phone's neural engine in the retinal-age track" [REPORT.md:1912-1913]
- Adoption rule result (old test split, eye-mean, mean of five seeds), today's mixed | fixes 1-3 | larger model alone: patient AUROC "0.921 (0.901-0.934) | 0.922 (0.915-0.943) | 0.934 (0.928-0.939)" [REPORT.md:2079]
- Specificity at sensitivity 0.90: "0.722 (0.515-0.802) | 0.675 (0.609-0.797) | 0.732 (0.614-0.827)" [REPORT.md:2081]
- Rule at validation target 0.85: "0.851 / 0.880, 4/5 | 0.800 / 0.933, 0/5 | 0.855 / 0.902, 4/5" [REPORT.md:2082]
- Photo level AUROC / spec at 0.85: "0.935 / 0.889 | 0.954 / 0.954 | 0.959 / 0.957" [REPORT.md:2085]
- Verdict: "*adopt* (specificity at sensitivity 0.90 up 0.010, 0.722 to 0.732; patient AUROC up 0.013, 0.921 to 0.934)" [REPORT.md:2087-2088]; caveat: "the deciding number cannot tell the two recipes apart", the mean "rests on seed 4, where today's model was an outlier (0.515 to 0.797)" [REPORT.md:2098-2100]
- "This DR model has not been exported or timed." (MobileNetV4-Medium) [REPORT.md:2121-2122]
- Fixes 1-3 not adopted: "Verdict 1: do not adopt (specificity at sensitivity 0.90 fell by 0.047; patient AUROC +0.002)" [REPORT.md:1994]
- "Per photo the new recipe is clearly better; per patient it is not": photo AUROC "0.935 to 0.954" but specificity at patient sensitivity 0.85 "fell from 0.893 to 0.862" [REPORT.md:2001-2003]
- Seed ensembling: "lift per-patient AUROC by 0.001-0.007 (mixed eye-mean 0.921 -> 0.928), for five times the phone's compute" [REPORT.md:1771-1772]

## 6. The phone simulator (phone_sim) and the mixed_sim arm

### 6a. What differs between the cameras (16 vs 16 samples, model view at 384 px)
- FOV: tabletop "aspect 0.80, 88 % fill"; handheld "aspect 1.00, 79 % fill"; "the loader, not the optics, squashes Canon retinas ~20 %" [REPORT.md:900]
- Field of view "~1.10x narrower (disc-fovea distance 0.67 vs 0.61 FOV radii ...)" [REPORT.md:901]
- Illumination: handheld "tilted (0.62 vs 0.17 ...)", "blotchy (residual 0.16 vs 0.04)"; "AUROC 0.95 (tilt), 1.00 (blotch)" [REPORT.md:903]
- Sharpness "vessel edge 2.29 px" vs "2.34 px: not blurrier"; "the extra high-frequency power is grain" [REPORT.md:904]
- Grain "0.86 / 255 at 384" on the phone, "AUROC 0.87" [REPORT.md:905]
- Channel structure "R-G 0.61, B-G 0.56" (tabletop) vs "R-G 0.84, B-G 0.88 (the phone ISP)", "AUROC 1.0" [REPORT.md:906]
- Tabletop-only artefact: "fixed sensor-dust specks at microaneurysm size in two camera groups (14-88 per image" [REPORT.md:910-911]

### 6b. Label safety
- Planted-lesion contrast: chosen colour stage "x0.97 / x0.96"; 3x3 optimal-transport map "x1.72 / x1.44"; per-channel map "x1.97 / x1.96"; "real phones vs tabletop ~x1.1-1.2" [REPORT.md:929-930]
- Small dark spots' luminance / green contrast "reads 0.45 tabletop, 0.54 real phone, 0.62 simulated: the simulator goes ~15 % further than the phone" [REPORT.md:937-938]
- Field kept: "renders keep ~65 % of the Canon FOV's area"; "the phone's narrower field alone would keep ~86 %" [REPORT.md:953-954]
- /3 render: "At the box's 1.18 a render keeps ~79 % of the Canon FOV's area instead of ~65 %." [CHANGELOG.md:148]

### 6c. Realism metrics
- Samples (cross-fitted): "mean |AUROC - 0.5| x 2 over 21 statistics falls from 0.59 (tabletop vs real phone) to 0.18 (simulated vs real phone; 0.16 before the review's fixes)" [REPORT.md:979-980]
- Frozen ImageNet ResNet-18: "p(phone) 0.06 tabletop -> 0.61 simulated (real phone held out 0.84), embedding MMD^2 to the phone 0.114 -> 0.063 (phone-vs-phone floor 0.027) -- about 70 % and 58 % of the gap" [REPORT.md:987-988]
- "The fixed classifier still scores simulated below real (AUROC 0.19 against 0.5 for indistinguishable)" [REPORT.md:990-991]
- First box fit (2,000 mBRSET train photos): "mean gap 0.62 (tabletop vs real phone) -> 0.13 (simulated vs real phone)" [REPORT.md:1019-1020]
- Box `check`: trunk's camera probe "calls 0.85 of simulated ICDR-0 photos handheld (colour and FDA transfer <= 0.09, real phone 0.997)"; "BN-statistics camera distance falls 0.015 -> 0.0025 (floor 0.0002)" [REPORT.md:1023-1025]
- "the handheld-trained judge flags 0.32 of simulated ICDR-0 eyes against 0.33 of the originals, so no disease is invented" [REPORT.md:1026-1027]
- "but referable eyes lose signal -- the Canon model's sensitivity on simulated referable photos falls 0.87 -> 0.74 and the judge's AUROC 0.92 -> 0.86" [REPORT.md:1027-1028]
- /3 render on the box: "the renders zoom 1.184 at the median against the fitted angular scale 1.180, and the within-fold mean realism gap over the 26 statistics is 0.157 (tabletop photos 0.574)" [REPORT.md:1416-1418]
- Lockbox 512 px refit: "realism mean gap 0.613 for the tabletop photos and 0.163 after simulation, against 0.574 and 0.157 for the 384 px profile" [REPORT.md:1873-1874]

### 6d. Did it help? (decision rule and results)
- Decision rule: Canon + simulated photos "reaching oracle specificity >= 0.825 at 0.85 sensitivity (the IDx-DR line; Canon-only ~0.79, mixed with real phone photos 0.86)" [REPORT.md:1007-1008]
- Seed 0 first result (provisional): calibrated oracle specificity "0.788 -> 0.820 (AUROC 0.920 -> 0.912)"; as trained "0.787 -> 0.713"; shipped threshold "0.70 / 0.94 -> 0.82 / 0.79 (flagged 16 % -> 31 %)" [REPORT.md:1032-1034]
- Simulator cost: "932 ms per batch on the RTX A2000 ... about 7 h per seed" [REPORT.md:1038-1039]
- Why /3: renders zoomed "1.32" vs handheld "1.18"; Canon-only model on simulated photos "AUROC 0.896, sensitivity 0.66" vs real handheld "AUROC 0.920, sensitivity 0.76" [REPORT.md:1089-1091]
- Referee table (validation, five seeds), real handheld | tabletop | full (/3) | render_v2: phone-only referee "0.938 | 0.868 | 0.876 (+0.008; 4/5) | 0.839 (-0.029; 0/5)" [REPORT.md:1425]; mixed referee "0.941 | 0.972 | 0.953 (-0.019) | 0.923 (-0.049)" [REPORT.md:1426]; Canon-only "0.905 | 0.972 | 0.952 | 0.926" [REPORT.md:1427]
- Referee side readings: "the detail stage does nothing measurable on real data"; "the grain is the stage the referees object to most"; "`fill_0` costs the phone-only referee 0.024" [REPORT.md:1433-1436]
- /3 arm vs Canon-only, in short: "AUROC -0.004 trained, -0.002 calibrated" and "oracle specificity 0.764 trained and 0.767 calibrated, against >= 0.825" [REPORT.md:1410-1411]
- Table 1 phone AUROC trained "0.913 (0.905-0.931) | 0.909 (0.901-0.914) | -0.004 (-0.030 to +0.008) | 3/5" [REPORT.md:1464]; oracle spec trained "0.791 (0.730-0.857) | 0.764 (0.727-0.784) | -0.028 (-0.130 to +0.052) | 2/5" [REPORT.md:1466]; calibrated "0.740 (0.686-0.860) | 0.767 (0.683-0.842) | +0.027 (-0.125 to +0.156) | 3/5" [REPORT.md:1467]
- Table 1 shipped threshold, trained phone photos: "0.794 / 0.887 | 0.794 / 0.838 | 0.000 / -0.049" [REPORT.md:1469]; calibrated "0.550 / 0.986 | 0.590 / 0.978" [REPORT.md:1470]
- Table 1 phone patients, shipped rule, trained: "0.839 / 0.729 | 0.828 / 0.626 | -0.011 / -0.103" [REPORT.md:1471]
- Table 1 five-seed ensemble phone oracle specificity, trained / calibrated: "0.834 / 0.810 | 0.784 / 0.839" [REPORT.md:1474]
- Canon cost: "trained oracle specificity -0.013, lower on all five seeds, in-sample" [REPORT.md:1522]
- Verdict: "Neither use of the /3 simulator moves the phone result beyond seed-to-seed noise." [REPORT.md:1408]; "the arm learns the simulated shift without gaining on the real one" [REPORT.md:1523-1524]; "The /3 arm is not kept as a candidate." [REPORT.md:1536-1537]
- mixed_sim vs mixed: "(AUROC +0.007, oracle specificity +0.009; per patient, specificity 0.751 against 0.772)" [REPORT.md:1413]; "Re-rendering the Canon photos keeps what they teach a phone-trained model and adds nothing to it." [REPORT.md:1531-1532]
- mixed_sim spread narrower: "oracle specificity SD 0.007 against 0.040; AUROC SD 0.004 against 0.011" [REPORT.md:1533-1534]
- Lead if continued: dropping grain "is the best single change on both referees (AUROC +0.014 phone-only, +0.012 mixed)" [REPORT.md:1538-1539]
- Seed 0 had misled: "Seed 0 alone had read the arm as a large loss (oracle specificity -0.13) and `mixed_sim` as the first model to meet both targets per patient. Neither held over five seeds." [CHANGELOG.md:139]

## 7. Per-patient cutoff rules (photo, patient, patient_eye_mean, Weibull)

- Before any fix: "no model meets the targets per patient, phone-trained ones included (phone-only, seed 0: 0.891 / 0.767 at its shipped threshold; its five-seed image-level oracle specificity is 0.868)" [REPORT.md:1045-1047]
- Problem: phone-trained models "refer too many healthy patients (specificity 0.722-0.772) and catch more referable ones than the target asks for (sensitivity 0.887-0.898)" [REPORT.md:1546-1547]
- "Four photos that varied independently would turn a per-photo specificity of 0.89 into 0.89^4 = 0.63 per patient"; real loss "(0.72-0.77)" [REPORT.md:1560-1562]
- Fix: cutoff "set on the validation split's 130 patients (36 referable)" at "the Weibull plotting position, the (1 - 0.85)(n + 1)-th lowest referable patient score, interpolated" [REPORT.md:1569-1571]
- Results (phone test, 257 scored, 55 referable, five seeds [REPORT.md:1612-1613]), photo -> patient: phone-only "0.898 | 0.722" -> "0.836 | 0.819" (ceiling "0.832") [REPORT.md:1618-1619]
- mixed "0.887 | 0.772" -> "0.829 | 0.891" (ceiling "0.874") [REPORT.md:1620-1621]
- mixed_sim "0.895 | 0.751" -> "0.836 | 0.873" (ceiling "0.875") [REPORT.md:1622-1623]
- Paired specificity gain "+0.097 for phone-only (range +0.059 to +0.163), +0.119 for mixed (+0.050 to +0.153) and +0.122 for mixed_sim (+0.030 to +0.193), higher on 15 of 15 models. Sensitivity moved -0.062, -0.058 and -0.058." [REPORT.md:1625-1627]
- "Overall per-patient accuracy rose 6-8 points and unnecessary referrals fell by 76-95 per 1,000 patients screened"; seeds meeting both "from 0/5, 0/5 and 1/5 to 1/5, 2/5 and 3/5" [REPORT.md:1552-1555]; cost: "for 12-13 more missed referable patients per 1,000" [CHANGELOG.md:121]
- Secondary rows: `patient_eye_mean` "0.840 / 0.814, 0/5 | 0.851 / 0.880, 4/5 | 0.836 / 0.889, 3/5" [REPORT.md:1642]; `patient_crossfit` "0.845 / 0.816, 1/5 | 0.838 / 0.881, 1/5 | 0.846 / 0.866, 2/5" [REPORT.md:1643]; `patient_at_0.875` "0.873 / 0.750, 0/5 | 0.847 / 0.859, 3/5 | 0.869 / 0.836, 3/5" [REPORT.md:1644]; `patient_at_0.9` "0.898 / 0.704, 0/5 | 0.891 / 0.785, 1/5 | 0.902 / 0.765, 1/5" [REPORT.md:1645]
- Validation sensitivity at the patient cutoff "was 0.861 for every model (31 of 36)" [REPORT.md:1653]
- "The photo cutoff was costing the phone-trained models 0.10-0.12 of per-patient specificity." [REPORT.md:1657]
- Pre-run simulation, `photo` vs `patient`: "0.878 (0.064) | 0.756 (0.111) | 0.70" vs "0.850 (0.078) | 0.805 (0.106) | 0.54" (sensitivity (SD) | specificity (SD) | P(sensitivity >= 0.85)) [REPORT.md:1686-1687]
- Single-photo disease: "Of the 299 referable mBRSET patients, 49 show it in one photo only, which an average dilutes." [REPORT.md:1587-1588]

## 8. Where the remaining accuracy goes (§10.16 diagnostics, old test split = development data)

- "at sensitivity 0.85 its own test ROC gives specificity 0.842-0.926 (eye-averaged photos, ten models)" [REPORT.md:1724-1725]
- Cutoff placement: validation sensitivity "0.861 on every model; on the test split it gave 0.745-0.891" [REPORT.md:1742-1743]; position alone moves new-patient sensitivity "with SD 0.057 (simulated; 91 patients would give 0.037, 300 give 0.021)", test patients "add SD 0.048" [REPORT.md:1745-1747]
- ROC cliff, specificity at sensitivity 0.85 / 0.875 / 0.90 / 0.925: "phone-only 0.831 / 0.763 / 0.706 / 0.660, mixed 0.893 / 0.755 / 0.722 / 0.598, mixed_sim 0.877 / 0.831 / 0.752 / 0.715" [REPORT.md:1749-1751]
- Misses: "all 41 missed referable patients (11 distinct) have moderate NPDR (ICDR 2) without macular edema, and 61 % show it in one photo only, against 17 % of the patients caught" [REPORT.md:1753-1755]
- "Six are missed by four or five seeds of five, with scores of 0.07-0.28 against cutoffs near 0.34" [REPORT.md:1755-1756]
- "26 % of the referable photos of ICDR-2 patients score below the 90th percentile of healthy patients' photos; ICDR 3: 6 %, ICDR 4: none"; "mild NPDR (ICDR 1) is 26 % of the over-referred patients and 7 % of the correctly cleared ones" [REPORT.md:1757-1759]
- Label disagreement: "Of 144 referable eyes with two photos ... 31 (21.5 %) have one photo graded not referable; 90 of 775 two-photo eyes carry different ICDR grades" [REPORT.md:1761-1763]
- "Sensitivity 0.90 is out of reach on this split for either recipe. Six referable patients of 55 were missed in 59 of 60 tries" [REPORT.md:2015-2016]

## 9. Lockbox result (§10.16)

- Lockbox split: seed "20261129"; "New test split: 258 patients (55 referable, 1 ungraded; 1,032 photos) drawn from the old training patients"; training "(903 patients, 208 referable)"; validation "(130 patients, 36 referable)" [REPORT.md:1792-1797]
- Pre-registered bar: "Pass if mean sensitivity >= 0.85 and mean specificity >= 0.825" [REPORT.md:1815]
- Addendum: cutoff target stays 0.85 because "development specificity at sensitivity 0.90 is 0.732; the bar is 0.85" [REPORT.md:1832-1833]; sensitivity pass "close to a coin toss ... (old test split, mean of five seeds, 0.855 against the 0.85 pass mark)" [REPORT.md:1838-1839]
- Result: "*Primary, `patient_eye_mean` on `mixed`: mean sensitivity 0.891, mean specificity 0.920. Pass*" [REPORT.md:1849]
- Per seed TP / FN / FP / TN "50/5/28/174, 49/6/15/187, 48/7/14/188, 50/5/16/186, 48/7/8/194. Sensitivity 0.873-0.909, specificity 0.861-0.960; 5/5 seeds meet both targets" [REPORT.md:1855-1856]
- "sensitivity lower bounds 0.774-0.830, specificity lower bounds 0.816-0.929"; "a single run cannot show sensitivity above 0.85 with 95 % confidence" [REPORT.md:1857-1859]
- Other rules: "`photo` 0.902 / 0.868, 5/5; `patient` (highest photo) 0.895 / 0.900, 5/5; `oracle_spec` 0.969 (eye-mean)" [REPORT.md:1860-1861]
- Easier draw: "test sensitivity 0.891 against 0.855 at the same validation cutoff position, and oracle specificity 0.969 against 0.909" [REPORT.md:1863-1864]
- Secondary phone-only: "`patient_eye_mean` 0.902 / 0.920, 5/5 seeds"; "oracle specificity 0.970" [REPORT.md:1867-1868]
- Secondary mixed_sim: "`patient_eye_mean` 0.905 / 0.882, 5/5 seeds"; "oracle specificity 0.960" [REPORT.md:1877-1878]
- "All three arms pass on the lockbox: `mixed` 0.891 / 0.920, phone-only 0.902 / 0.920, mixed_sim 0.905 / 0.882." [REPORT.md:1880-1881]
- Leakage guard: 512 px refit on old training photos refused "because 561 of its bank photos are lockbox validation or test photos" [REPORT.md:1871-1872]

## 10. Cross-validation on every mBRSET patient (§10.19)

- Design: `make_cv_splits.py`, "seed 20261204", "5 test folds"; per fold "130 validation patients"; "about 903" train [REPORT.md:2607-2610]; seeds 0-4 per fold: "25 runs" [REPORT.md:2618-2619]
- Recipe frozen: arm `mixed` "(Canon BRSET train split + phone photos, phone share 0.5), MobileNetV4-Medium ... at 512 px", rule `patient_eye_mean` at "validation sensitivity 0.85" [REPORT.md:2615-2621]
- Design flaw found before running: "a perfectly ranking synthetic model scored 0.843"; at validation target 0.90 the recipe "gave specificity 0.822 (old test split) and 0.826 (lockbox, five-seed means)" [REPORT.md:2664-2670]
- Amended pass bar: five-seed mean of fold-pooled "sensitivity is at least 0.85 and of the specificity at least 0.825" [REPORT.md:2679-2681]
- Each fold "has 130 validation patients (30 referable)" [REPORT.md:2703]
- "1,285 patients were scored (257 per fold). The other 6 had no gradable photo and are retakes. All 299 referable patients are among those scored." [REPORT.md:2747-2748]
- "*Endpoint 1, primary (referable DR): mean sensitivity 0.854, mean specificity 0.900. Pass*" [REPORT.md:2750]
- "*Endpoint 2 (IDx-DR's definition, referable DR or edema): mean sensitivity 0.844, mean specificity 0.904. Fail, on sensitivity.*" [REPORT.md:2753-2754]
- Endpoint 1 per seed "Sensitivity 0.846-0.860, specificity 0.886-0.915. 4/5 seeds meet both targets; seed 2 misses at 0.846." [REPORT.md:2759-2760]
- Endpoint 2: "Sensitivity 0.831-0.847, 0/5 seeds meet both targets. A pass needed a mean of 262 referred out of 308; the runs referred 259.8, about two patients short." [REPORT.md:2764-2765]
- 95 % intervals: "sensitivity 0.759-0.898 and specificity 0.803-0.958 for endpoint 1, and 0.745-0.890 and 0.808-0.960 for endpoint 2" [REPORT.md:2768-2769]
- Cutoff spread: "Every fold's cutoff gave validation sensitivity 26/30 = 0.867, yet the fold-mean cutoffs ranged from 0.115 to 0.523" [REPORT.md:2771-2772]
- Per fold sensitivity / specificity / cutoff: fold 0 "0.860 | 0.969 | 0.460"; fold 1 "0.827 | 0.970 | 0.523"; fold 2 "0.888 | 0.820 | 0.115"; fold 3 "0.810 | 0.923 | 0.447"; fold 4 "0.887 | 0.820 | 0.221" [REPORT.md:2777-2781]
- "the operating point moved by about ±0.04 in sensitivity and ±0.08 in specificity" across folds [REPORT.md:2783]
- Lockbox patients scored by CV models: "0.895 / 0.905 (5/5 seeds)" [REPORT.md:2789]
- Higher validation targets: 0.875 "0.882 / 0.852 (4/5) | 0.873 / 0.856 (4/5)"; 0.90 "0.898 / 0.809 (1/5) | 0.890 / 0.813 (1/5)" [REPORT.md:2795-2796]; "0.875 is the target to register for any next test" [REPORT.md:2799]
- Without development patients (1,028): "endpoint 1 0.861 / 0.908 (5/5 seeds), endpoint 2 0.850 / 0.912 (3/5)" [REPORT.md:2800-2801]
- "The edema head's per-patient eye-mean AUROC on the pooled test predictions is 0.974" [REPORT.md:2802]
- What it does not show: "It does not show 95 % confidence that sensitivity exceeds 0.85" [REPORT.md:2806-2807]

## 11. Deployment-stream simulation (§10.18): does the model improve with use on the phone?

- Setup: "A Canon-trained checkpoint (`ck_rr_canon/seed<s>.pt`) is installed at a phone clinic"; seven arms [REPORT.md:2131-2134]
- Stream: "645 patients, about 2,580 photos, in 6 chunks of about 107" [REPORT.md:2165-2166]
- Drift guard: EM prevalence "more than 3 patient-bootstrap SEs apart, or PSI above 0.25 *and* beyond a patient-permutation null (p <= 0.01" [REPORT.md:2185-2187]; simulated "false alarm in 2 of 40 stationary streams; the step flagged at its own chunk in 14 of 20 streams" [REPORT.md:2189-2190]
- First rehearsal (seed 0, validation): `adabn` "0.583 / 0.978 / 0.710" vs `frozen` "0.806 / 0.871 / 0.796" (sens / spec / oracle spec) [REPORT.md:2258-2259]
- On real phone scores "EM sees the step at about half its size: the true referable rate went from 0.10-0.13 to 0.30-0.42, the EM estimate from 0.04-0.07 to 0.15-0.21. The largest z was 2.4" [REPORT.md:2272-2274]
- Self-training's own labels "were 71-78 % precise on positives and 94 % on negatives, and caught 66 % of referable photos" [REPORT.md:2269-2270]
- Cutoff study (5 seeds x 60 streams), `rate` (deployed) "0.84 ± 0.03 / 0.88 ± 0.02" at chunk 2 vs `calibrated` "0.87 ± 0.09 / 0.77 ± 0.17" and `audit` "0.86 ± 0.11 / 0.77 ± 0.18 (18 % of streams)" [REPORT.md:2321-2323]
- Second rehearsal (3 seeds): `frozen` "0.806 / 0.763 / 0.731"; `adabn` "0.611 / 0.957 / 0.627"; `shallow_em2` "0.898 / 0.527 / 0.663" (stationary) [REPORT.md:2350-2352]
- "The audit gate carries no information at this size": "(correlation 0.02; -0.11 with oracle specificity). 8 of 26 releases ranked worse" [REPORT.md:2380-2382]
- Audit power (0.04-worse model accepted by chunk 6 [REPORT.md:2424]): "0.333" at 10, "0.260" at 20, "0.203" at 30, "0.162" at 40 [REPORT.md:2426-2429]
- Larger audit (40): "23 of 57 releases (40 %) ranked worse ..., against 31 % before, and 4 of the 12 labelled runs fell below 0.75 sensitivity at some chunk (lowest 0.639" [REPORT.md:2444-2446]
- Test split, as shipped: "sensitivity 0.800, specificity 0.822, oracle specificity 0.717 (mean of five; per run sensitivity 0.764-0.855" [REPORT.md:2481-2482]
- Test split last chunk (stationary | step, sens / spec / oracle): `adabn` "0.655 / 0.960 / 0.713 | 0.662 / 0.959 / 0.714", below 0.75 at some chunk "5, 5" [REPORT.md:2484, 2487]
- `shallow_em2` "0.873 / 0.614 / 0.691 | 0.873 / 0.614 / 0.692" [REPORT.md:2488]; `selftrain` "0.902 / 0.604 / 0.755 | 0.873 / 0.581 / 0.717" [REPORT.md:2490]
- `label_random` "0.796 / 0.859 / 0.787 | 0.793 / 0.852 / 0.768", reading 1 "**4, 4**", below floor "2, 2" [REPORT.md:2491]; `label_active` "0.760 / 0.838 / 0.729 | 0.731 / 0.854 / 0.737" [REPORT.md:2492]
- `label_random` improved "in 4 of 5 runs in both scenarios (specificity +0.037 and +0.030, oracle specificity +0.070 and +0.051, mean)"; patient AUROC above frozen "in 8 of the 9 runs ... (mean +0.022)" [REPORT.md:2494-2498]
- "AdaBN raised both in 3 of 5 while losing 0.14 sensitivity" [REPORT.md:2499]; the em2 pair "hold the floor but give up 0.21 specificity" [REPORT.md:2500-2501]
- `label_random` "falls below the floor in 2 of 5 runs per scenario (0.727-0.745" [REPORT.md:2502-2503]; `label_active` "(mean -0.040 and -0.069, 3 of 5 runs below, lowest 0.655)" [REPORT.md:2504-2505]
- "the released model referred fewer held-out patients than `frozen` in 15 (mean 3-4 points fewer)" of 17 runs [REPORT.md:2509-2510]
- "The labelled arms did not approach `mixed` (oracle specificity 0.889): `label_random` reached 0.787." [REPORT.md:2536-2537]
- Answer: "Label-free updating did not improve the model: AdaBN cuts sensitivity, em2 and self-training trade specificity for sensitivity. Grading borderline patients was worse than grading random ones." [REPORT.md:2547-2549]

## 12. Other cameras and external datasets

- Held-out Nikon (5-seed Canon sweep, per patient, shipped threshold): "Canon sensitivity 0.932 / specificity 0.949 and the held-out Nikon 0.954 / 0.933, both meeting the IDx-DR targets on every seed" [REPORT.md:825-826]
- "The camera ladder: the held-out Nikon passes as trained" [CHANGELOG.md:257]
- ODIR-5K = "the third, unfamiliar camera (DR only; age/sex comparator)"; "No licence is stated for ODIR-5K: evaluation only, never redistributed." [REPORT.md:623-626]
- ODIR bar: "age + sex predict referable DR there with AUROC 0.545 (image must reach 0.568; 135 positive test patients, well powered)" [REPORT.md:637-638]
- On-device calibration fidelity test used "64 ODIR-5K photographs (a camera the trunk never saw)" [REPORT.md:536-537]
- Messidor-2 draft plan (§10.20): "a Topcon TRC NW6 tabletop camera that no run trained on, and an independent adjudicated reference standard. It does not test the handheld camera" [REPORT.md:2828-2829]
- Status: "not registered, nothing run" [REPORT.md:2816]; `train_retinareach.py` "refuses Messidor-2 (`ONCE_ONLY_DATASETS`)" and the ledger "has no entry" [REPORT.md:2826-2827]
- Box copy: "1,744 PNGs cropped to the field of view and resized to 512 x 512; the 4 photos adjudicated ungradable are missing (1,748 in the release)" [REPORT.md:2839-2841]
- Messidor-2 label counts: "ICDR 0/1/2/3/4 = 1,017 / 270 / 347 / 75 / 35. 457 photos have referable DR and 151 have DME, 8 of them without referable DR" [REPORT.md:2843-2844]
- Official release: "874 exams, 1,748 photos"; "Messidor-Original: 529 exams, PNG; Messidor-Extension: 345 exams, JPG" [REPORT.md:2851-2852]
- Models: "The 25 cross-validation checkpoints ... no retraining, and no calibration on Messidor-2 (no AdaBN, no threshold re-set from its photos)" [REPORT.md:2857-2858]
- Rules at validation sensitivity 0.875: A (DR only) and B (max of mean DR and mean edema score); "Adopt B if its endpoint-2 mean sensitivity is higher than A's and its mean specificity is at most 0.010 lower" [REPORT.md:2866-2878]
- Messidor-2 primary endpoint: IDx-DR's definition, "Pass if the mean over the 25 runs of sensitivity is at least 0.85 and of specificity at least 0.825" [REPORT.md:2890-2892]
- Precedent: "IDx-DR on Messidor-2 reached sensitivity 96.8 % (95 % CI 93.3-98.8) and specificity 87.0 % (84.2-89.4) for referable DR" [REPORT.md:2904-2905]
- Closest evidence for a camera shift: on BRSET tabletop test photos "the runs' phone-placed photo thresholds kept sensitivity near 0.9 (run fold 0 / seed 0: 0.895 / 0.979, photo level)" [REPORT.md:2924-2925]
- This plan "replaces the Messidor-2 look planned in §10.8-10.9 (the `ck_rr_canon` checkpoints with test-time calibration), which was never run" [REPORT.md:2830-2831]
- Old once-only design: `score_once.py` with "(5) patient-grouped folds ... statistics re-estimated, labels unread, on the other folds" [CHANGELOG.md:271]
- IDRiD and FGADR appear only in the segmentation track ("a GCG-gated MobileNetV3 U-Net on IDRiD/FGADR lesion masks") [REPORT.md:30]; "ImageNet pretraining had moved IDRiD Dice 0.183 → 0.387" [REPORT.md:102]
- FGADR Seg-set "1,842 images", partition "1290 / 185 / 367" [README.md:323-326]; DDR listed only as an optional segmentation/pretraining source [README.md:331]

## 13. Image quality and gradability across cameras

- Transfer experiments score "all gradable mBRSET images (n = 4,884)" [REPORT.md:154-155]
- Per-patient rules: "A patient with no gradable photo is a retake, reported, not scored." [REPORT.md:1812-1813]
- Lockbox: "257 scored, 55 referable; 1 ungraded patient is a retake" [REPORT.md:1854]; CV: "The other 6 had no gradable photo and are retakes" [REPORT.md:2747-2748]
- Referral outcomes: "retake photo when no eye is gradable (the dataset's own quality grade stands in for the device's check)" [CHANGELOG.md:278]
- Mechanism checks built into every run: "a quality-flags-only comparator, calibration metrics, gradable vs ungradable strata" [REPORT.md:619-621]
- Eye-label training: "An ungraded photo stays unlabelled, so an unreadable photo is never taught to look referable." [REPORT.md:1915-1916]
- BRSET encodes "`quality` Adequate/Inadequate" [README.md:329-330]
- Messidor-2: "the 4 photos adjudicated ungradable are missing" [REPORT.md:2840]; "Messidor-2's ungradable photos carry none" (no grade, counted as retake) [CHANGELOG.md:273]

## 14. Known caveats; things tried that failed or were not adopted

- README "Known caveats": "Segmentation numbers before 2026-09-01 predate three fixes"; "FGADR numbers before 2026-08-20 used per-seed partitions and are not comparable at all" [README.md:336-340]
- "**Fixed-seed runs are not bitwise reproducible.**" Only one of the first four control seeds reproduced [REPORT.md:233-234]
- Distillation: "**Null in both sweeps:** distillation on zero-shot transfer (+0.0022, +0.0011)" [REPORT.md:323]
- Mac ANE latency is "an *optimistic* proxy"; "read 0.7 ms as a lower bound on device latency" [REPORT.md:354-356]
- The capability table's `trained` protocol "is therefore a weak baseline" [REPORT.md:759-760]
- Anchor threshold failed on real data; EM failed after full AdaBN [REPORT.md:798, 776-777]
- Simulator: five candidate designs "drew lesion-like structure on the samples and were dropped" [REPORT.md:939-943]
- Simulator: tighter shadow allowance tried and dropped ("summed realism gap 0.88 -> 1.12") [REPORT.md:1327-1330]
- Simulator /3 arm "not kept as a candidate" [REPORT.md:1537]
- Fixes 1-3 (Medium 512 px + eye labels + per-patient epoch choice) "not adopted" [REPORT.md:1905, 1911, 1994]
- Eye labels did not help single-photo eyes: median score "from 0.089 to 0.119, against 0.991 for the referable photos and 0.023 for photos of clean eyes" [REPORT.md:2010-2011]
- Larger audit in the deployment stream: "it does not help" [REPORT.md:2412]
- "The old test split is development data now." [REPORT.md:1734]
- Lockbox: "Part of the margin above the bar is this draw of 55 referable patients, not the model." [REPORT.md:1864]
- CV fails IDx-DR's definition "because it refers on the DR score alone" [REPORT.md:2808-2809]
- Style transfer (colour, FDA, CycleGAN) was built but "No style-transfer arm has results in REPORT.md yet" [CHANGELOG.md:344]; FDA "a 3x3 block, beta 0.003, because the paper's 7x7 block painted lesion-sized blotches on real BRSET photos" [CHANGELOG.md:340]
- Messidor-2 remaining limit: it "would not show handheld performance outside Brazil; that needs new handheld data" [REPORT.md:2933-2934]

## 15. Earlier version on branch disease/diabetic-retinopathy

- Headline: "rose from **0.813 → 0.886** (control) and **0.907** with label-free test-time adaptation" [DR-branch REPORT.md:11-12]
- Same gap: "**−0.144 → −0.090**" [DR-branch REPORT.md:15]
- Same 7-seed table: ctrl "0.8855 ± 0.0115 | 0.8959 ± 0.0073 | **+0.0104 [+0.0024, +0.0185] — significant**" [DR-branch REPORT.md:176]; kd "0.8877 ± 0.0193 | **0.9068 ± 0.0113** | **+0.0191 [+0.0013, +0.0369] — significant**" [DR-branch REPORT.md:177]
- Earlier claim later demoted: "**Significant (n = 7):** AdaBN, on both the control (+0.0104) and the distilled student (+0.0191); and distillation *combined with* AdaBN over AdaBN alone (+0.0109, 6/7 seeds)" [DR-branch REPORT.md:237-239] (retinareach REPORT §5.3 demotes this to "suggestive" [REPORT.md:289-290])
- Earlier reading of kd_seed3 as "the most informative run" with "zero-shot 0.8489 (the worst)" [DR-branch REPORT.md:209-210] (later found to be "an unlucky non-deterministic roll" [REPORT.md:217-218])
- Ladder: "0.813", "0.863", "0.886", "0.896", "0.907", teacher "0.936", ceiling "0.933" [DR-branch REPORT.md:220-226]
- No operating-point table yet: "**`evaluate_deploy.py` on `kd_seed1.pt`** with `--external-root <mBRSET>` (server): target-domain sensitivity/specificity at a val-calibrated threshold" listed as open item 3 [DR-branch REPORT.md:280-282]
- DR-branch README table: "(control, 5 seeds) | 0.882"; "+ AdaBN ... | 0.896"; "+ distillation + AdaBN | 0.909" [DR-branch README.md:25-27]

## 16. DGDR / GDRNet (MICCAI 2023, third-party) and GDRBench

- "early accepted by MICCAI2023 with ratio of 14%" [DGDR/README.md:16]
- Motivation: "its real-world deployment is still challenging due to distribution shifts among source and target domains" [DGDR/README.md:21]
- Three issues (in an HTML comment): "visual and degradation style shifts, diagnostic pattern diversity, and data imbalance" [DGDR/README.md:22]
- Components (HTML comment): "fundus visual-artifact augmentation (FundusAug), dynamic hybrid-supervised loss (DahLoss), and domain-class-aware re-balancing (DCR)" [DGDR/README.md:24]
- FundusAug "generates realistic augmented images via visual transformation and image degradation"; DahLoss "jointly leverages pixel-level consistency and image-level semantics"; DCR "mitigates the data imbalance from a domain-class view" [DGDR/README.md:24]
- "GDRBench contains eight datasets and unified pre-processing" [DGDR/README.md:25]
- Methods in the code: "GDRNet, ERM, GREEN, CABNet, MixupNet, MixStyleNet" [DGDR/README.md:91-96] (text says "seven other methods for comparison" [DGDR/README.md:88]; five others are listed)
- Protocols: DG = one target domain, others source; ESDG = one source, others target; "DDR and Eyepacs datasets will not be regarded as source domains to train" [DGDR/README.md:98-118]
- GDRBench datasets: "APTOS, DeepDR, FGADR, IDRiD, MESSIDOR, RLDR, DDR and Eyepacs" [DGDR/GDRBench/README.md:5]
- Labels "0 = nodr ... 4 = pdr" (five ICDR grades) [DGDR/GDRBench/README.md:56-60]
- Sizes: APTOS "3,662 public images" [DGDR/GDRBench/README.md:65]; DeepDR "nearly 2,000 images of the regular fundus images" [DGDR/GDRBench/README.md:69]; FGADR "1,842 images of the Seg-set" [DGDR/GDRBench/README.md:88]; IDRiD "task 2 (516 images)" [DGDR/GDRBench/README.md:105]; Messidor-2 "Totally 1,748 images" [DGDR/GDRBench/README.md:120]; RLDR "1,593 images" [DGDR/GDRBench/README.md:151]; DDR "13,673 fundus images from China" [DGDR/GDRBench/README.md:167]; EyePACS "88,702 fundus images", RLDR overlap removed to "87109 images" [DGDR/GDRBench/README.md:186]
- Pre-processing: fundus mask, black-border removal, "resized to 512*512" (code from EyeQ) [DGDR/GDRBench/README.md:219]
- FGADR and MESSIDOR-2 are not redistributed ("except FAGDR and MESSIDOR-2") [DGDR/GDRBench/README.md:53]
- Headline numbers are only in figures: "Comparison with state-of-the-art approaches under the DG test." (`results.png`) and "under the ESDG test." (`esdg_results.png`) [DGDR/GDRBench/README.md:41-48]

## 17. mBRSET dataset authors' README

- No DR model performance number appears in the README. It points to notebooks for modelling: "`Nclass_TARGET_MODEL.ipynb` and `modeling_embeddings.ipynb`" [mBRSET/README.md:52]
- Pre-trained embeddings offered for 20 backbones, from "'dinov2_small'" to "'retfound'" [mBRSET/README.md:57-76]
- Citation: "mBRSET, a Mobile Brazilian Retinal Dataset (version 1.0). PhysioNet. https://doi.org/10.13026/qxpd-1y65" [mBRSET/README.md:84]

## 18. Open questions (relevant, but no number found in these sources)

- DGDR/GDRNet headline accuracy, AUC or F1 under DG / ESDG: numbers exist only as images (`results.png`, `esdg_results.png`), not in README text [DGDR/GDRBench/README.md:41-48].
- mBRSET authors' DR model performance: not in the README; it may be in the notebooks or the paper, which were not read.
- Round 3 thresholds (`em2`, `rate`) and the prevalence-matched pool (experiment D) on the five-seed Canon camera ladder: the REPORT says "not yet run" [REPORT.md:822] and gives no ladder numbers. The only real-data em2 numbers are the deployment-stream `shallow_em2` arm (§11).
- Gradable vs ungradable strata and the quality-flags-only comparator: built [REPORT.md:619-621], but no results are reported.
- Held-out Nikon AUROC: only per-patient sensitivity / specificity (0.954 / 0.933) are reported [REPORT.md:826].
- Whole-field simulator arm (`FIELD=whole`) and the style-transfer arms: built, no results reported [REPORT.md:1041, CHANGELOG.md:344].
- Messidor-2: nothing run yet. Patient counts after exam pairing and the sampling width are marked "[Before registration ...]" [REPORT.md:2928-2929].
- MobileNetV4-Medium 512 px DR model latency on a phone: "has not been exported or timed" [REPORT.md:2120-2122].
- APTOS, DDR, EyePACS, IDRiD and FGADR were not used as DR cross-camera test sets in this project. "APTOS" and "EyePACS" do not appear in REPORT.md.
- README's ladder (0.882 "5 seeds", 0.909) differs from REPORT's 7-seed numbers (0.886 / 0.882, 0.907 / 0.904). Which one to quote is an open choice; REPORT calls v2 "the number of record" [README.md:30-32, REPORT.md:265, 302-304].
- A second handheld site and a prospective clinic study: "those need new data" [REPORT.md:2599-2600].
