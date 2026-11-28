# Oculomics — Project Report, 20 August – 5 September 2026

On-device diabetic-retinopathy screening from smartphone fundus photographs.
This report covers the work done from the 20th of August to the 5th of
September: a full audit of the codebase, the architecture decision that followed
a null result on the original hypothesis, the two new levers that were built and
tested (foundation-model distillation and test-time BatchNorm adaptation), the
move to a MobileNetV4 backbone at 384 px, the resulting numbers with their
statistics, a full replication of the headline sweep under the final code
(which surfaced a reproducibility finding and demoted one result), the
deployment evaluation — including an operating-point shift that is the most
practically important finding of the project — and the extension of the harness
to glaucoma / AMD and systemic targets.

**Headline.** The model's zero-shot AUROC on 4,884 never-seen smartphone images
rose from **0.813 → 0.882–0.886** (control, two independent 7-seed sweeps) and
**0.904–0.907** with label-free test-time
adaptation (transductive AdaBN: BatchNorm statistics re-estimated on the same
unlabelled mBRSET images that are then scored; the exported Core ML model is the
zero-shot network unless exported with `--bn-stats adapted`), the tabletop→smartphone domain gap shrank from **−0.144 → −0.090**,
and the deployed network runs in **0.7 ms on the Apple Neural Engine** at 384 px.

---

## 1. Where things stood on 20 August

The project's premise is on-device viability: a model that stays accurate on
unconstrained smartphone captures at mobile latency. The repo had two tracks:

* **Segmentation** — a GCG-gated MobileNetV3 U-Net on IDRiD/FGADR lesion masks.
  Core ML latency had been measured (9.0 ms at 512 px); the GCG-vs-control
  comparison was underpowered and null.
* **Classification** — MobileNetV3-Small predicting referable DR. The
  well-powered experiment: train on BRSET (11,405 tabletop images), test
  in-domain on BRSET's held-out split and zero-shot on all of mBRSET (4,884
  smartphone images, patient-disjoint, never used for training or selection).

The classification transfer experiment had been run at 5 seeds (224 px, the
old recipe) and had just returned:

| | in-domain AUROC | mBRSET AUROC | gap |
|---|---|---|---|
| control (no GCG) | 0.957 | 0.8129 ± 0.0087 | −0.144 |
| GCG | 0.959 | 0.8167 ± 0.0074 | −0.142 |
| paired GCG − control | — | +0.0038, 95 % CI [−0.011, +0.019] | inconclusive |

Two facts from that result shaped everything after: the paired seed-to-seed
noise floor on mBRSET AUROC was **0.0119**, and an attention-style block
(GCG) was a third of it — "reached the limit of GCG" was the right reading.

## 2. Codebase audit (20 August)

Every Python file in the repo was read line by line (the segmentation core,
the dataset loaders, the tooling and the classification track). Findings were
verified against the code before being fixed. Twenty-seven files changed; the full test suite (42
tests) passes.

### Bugs that were corrupting results

| where | defect | fix |
|---|---|---|
| `fgadr_dataset.py` | FGADR's train/val/test partition followed the run seed, so every 3-seed sweep scored each run on a *different* test set, and `eval_fgadr.py` (default seed 42) scored seed-0/1/2 checkpoints on images ~70 % of which were in their training set | `split_seed=42`, decoupled from `--seed`; all pre-fix FGADR numbers invalidated |
| `train_idrid.py` | DDP evaluation double-counted `DistributedSampler` padding into the all-reduced Dice counts (~9 % distortion of val selection at 4 GPUs) | non-padded strided shards for every eval path |
| `eval_fgadr.py`, `export_coreml.py`, `edge_optimize.py` | gating came from a CLI flag with `strict=False`, so a `--no-gcg` checkpoint could be scored or exported with randomly-initialised GCG gates | gating read from the checkpoint; GCG key mismatch is fatal |
| `evaluate_deploy.py` | the INT8 calibration sweep selected the method on the *test* set and reported that same test AUROC as the quantization cost | selection on val, test touched once |
| `train_mbrset.py` | balanced sampler **and** inverse-frequency CE weights together (~quadratic over-weighting of the 5 % positive class) | one correction (`--imbalance sampler`) |
| `dataset.py` | eval did 1.14× resize + centre-crop on an already FOV-cropped image, discarding ~23 % of the retina at its periphery | full-frame resize |
| `train_idrid.py` | `dice_bce` masked logits instead of probabilities (`sigmoid(0)=0.5` inflated the Dice denominator of annotated samples) | mask probabilities, weight the BCE |
| `train_idrid.py` | MPS AMP ran fp16 with no loss scaling — the underflow mode that collapses microaneurysms | bf16 on MPS |
| `metrics.py` | a lesion absent from both prediction and target scored Dice 0, deflating means | NaN + `mean_present` |
| `train_mbrset.py` | single-class val split → AUROC NaN forever → no checkpoint ever saved → crash at final test (a lost run) | NaN-safe fallback to accuracy |
| `run_experiment.py`, `run_mbrset.py` | all-runs-failed still wrote a NaN summary and exited 0 | fatal + nonzero exit |
| `run_arch_sweep.py`, `precision_check.py` | `--skip-existing` reused stale JSONs from different configurations | config validated before reuse |
| `train_mbrset.py` | "domain gap" label had the sign backwards | fixed |

### Code added to make the model better

* `--eval-tiled-val`: checkpoint selection on tiled native-resolution val, so
  the "best" epoch is no longer chosen on a whole-image metric where
  NEAREST-downsampled masks have erased most 1–2 px microaneurysms.
* `--loss lesion_seg` wires in the previously dead `losses.py` (focal Tversky +
  focal BCE); per-epoch sensitivity/precision logging diagnoses MA collapse.
* One shared dihedral+jitter augmentation for every lesion source (e-ophtha's
  47 images previously got a single flip).
* Classification recipe: warmup→cosine, optional label smoothing, weight EMA
  (an explicit implementation — `AveragedModel` mishandles BatchNorm buffers),
  AMP, on-device loss accumulation.
* Throughput: `--cache-images` (bit-packed IDRiD decode cache), persistent
  workers, removal of per-step `.item()` syncs and the per-tile sync in
  `tiled_predict`; epoch-diverse augmentation with `num_workers=0`.

## 3. The architecture decision (22 August)

The question was whether to move to flow matching or another generative
approach. The answer was no, for a reason specific to this project: flow /
diffusion models sample iteratively, so a 10-step segmenter costs ~10× the
9 ms budget, for gains those methods don't show on tiny sparse lesions — and
for classification the framing doesn't apply at all.

What the repo's own measurements said the lever was:

* ImageNet pretraining had moved IDRiD Dice 0.183 → 0.387 — larger than any
  block change ever measured. *What the network knows* matters more than its
  wiring.
* The network is memory-bandwidth-bound on the ANE: a 4.3× MAC cut bought 0 %
  latency, attention encoders were slower, and there was ~4× latency headroom
  to spend on resolution.
* The 14-point domain gap is a *distribution* problem; attention re-weighting
  operates at the half-point scale.

Chosen, in order: **(1)** distil a large fundus-competent teacher into the
unchanged mobile student (same params, same latency); **(2)** label-free
test-time BatchNorm adaptation (AdaBN) on the target images; **(3)** the
MobileNetV4 backbone the project had intended all along (it existed only in the
segmentation track; the classifier had always been V3-Small); **(4)** 384 px.

## 4. What was built

* `model.py` — `--backbone timm:<name>` (any timm model as a teacher, or V4 as
  the student); `embed()` / `forward_with_feat()` expose the pooled embedding.
  The head width is probed by a forward pass because timm's `num_features` is
  the pre-head width (MobileNetV4: 960 vs the real 1280).
* `train_mbrset.py` — `--teacher <ckpt>`: loss = (1−α)·CE + α·T²·KL(teacher ‖
  student) (the standard Hinton form), α = 0.7, T = 4, optional cosine feature matching; teacher
  architecture/size/gating read from its checkpoint, task mismatch fatal, seed
  mismatch warned (different patient split = leakage). `--bn-adapt`: AdaBN on a
  deep copy — BN layers in cumulative-average mode, everything else in eval —
  reported as `external_bnadapt`, separately from the zero-shot number.
* `dataset.py` — `DeviceAug`: the photometric/blur/erasing half of the
  augmentation applied per-sample on the GPU. Same ops and ranges; it lifted a
  CPU-bound cap of ~145 img/s (ColorJitter alone was 11 of 23 ms/img in the
  workers) and made two-GPU parallel sweeps possible.
* `run_kd_xfer.sh` — the whole paired design per seed: `ctrl` (student, no
  teacher) → `teacher` → `kd` (student distilled from that seed's teacher), all
  with `--bn-adapt`; idempotent, resumable; knobs `STUDENT`, `TEACHER`,
  `TEACHER_CK` (reuse another sweep's teachers), `SIZE`, `WORKERS`, `AMP`,
  `EXTRA`. Includes the fixes that came out of the first remote launch:
  unbuffered output (Python block-buffers stdout through `tee`, which hid every
  epoch line), `channels_last` only with `--nondeterministic` (deterministic
  cuDNN depthwise NHWC is far slower), NNPACK probing silenced.
* `summarize_xfer.py` — paired statistics over any two condition prefixes, plus
  the BN-adaptation table (paired adapt effect per condition, paired
  treatment-vs-control on adapted AUROC).
* `export_coreml.py` — classifier path (architecture read from the
  checkpoint; normalisation + softmax baked into the graph), ANE and CPU
  benchmark, PyTorch-vs-Core ML verification.
* `evaluate_deploy.py` — rebuilds any backbone from the checkpoint, rebuilds
  BRSET-trained splits via `load_any`, and adds a target-domain operating point
  (`--external-root`) with the threshold still calibrated on source-domain val.

## 5. Results

All runs: train on BRSET, patient-grouped 70/10/20 split, in-domain test on
BRSET's held-out split (n = 3,239), zero-shot on all gradable mBRSET images
(n = 4,884). Conditions within a seed share the patient split, so every
comparison is paired. Teacher: ConvNeXt-Small (ImageNet-22k), 49.7 M params,
trained with the same script on the same split.

### 5.1 Three seeds, 384 px (23 August)

| student | condition | in-domain AUROC | mBRSET AUROC | gap |
|---|---|---|---|---|
| V3-Small | ctrl | 0.9757 ± 0.0078 | 0.8633 ± 0.0100 | −0.112 |
| V3-Small | kd | 0.9798 ± 0.0090 | 0.8731 ± 0.0081 | −0.107 |
| **V4-Small** | ctrl | 0.9769 ± 0.0044 | 0.8871 ± 0.0120 | −0.090 |
| **V4-Small** | kd | 0.9831 ± 0.0036 | **0.9026 ± 0.0108** | −0.081 |

V4 + kd + AdaBN: 0.9161 ± 0.0065. Paired kd − ctrl on V4: +0.0155, 3/3 seeds,
95 % CI [−0.0011, +0.0320] — the same marginal n = 3 profile that had produced
a false positive on 22 August, so two more seeds were run before claiming it.

### 5.2 Seven seeds, V4-Small at 384 px (31 August, first sweep)

Five seeds (30 August) reproduced the 22-August lesson exactly: the 3-seed
zero-shot distillation delta (+0.0155, 3/3) fell to +0.0064 with a CI spanning
zero. Two more seeds were added for a 7-seed verdict:

| | zero-shot mBRSET | BN-adapted mBRSET | adapt effect (paired) |
|---|---|---|---|
| ctrl | 0.8855 ± 0.0115 | 0.8959 ± 0.0073 | **+0.0104 [+0.0024, +0.0185] — significant** |
| kd | 0.8877 ± 0.0193 | **0.9068 ± 0.0113** | **+0.0191 [+0.0013, +0.0369] — significant** |

Paired kd − ctrl: **zero-shot +0.0022, CI [−0.0149, +0.0193], 4/7 seeds —
null.** On BN-adapted AUROC **+0.0109, CI [+0.0020, +0.0198], 6/7 seeds —
significant.** In-domain: ctrl 0.9756 ± 0.0067, kd 0.9780 ± 0.0071; gap
−0.090 for both. Teacher zero-shot mBRSET over the 7 seeds: 0.9446 / 0.9335 /
0.9298 / 0.9354 / 0.9349 / 0.9349 / 0.9396 (mean 0.936).

The reading: distillation on its own does **not** improve zero-shot transfer,
but the distilled student benefits about twice as much from test-time BN
adaptation as the control does, and the combination is significantly better
than AdaBN alone. The two levers interact: the teacher's representation is
more transferable, but that only shows once the student's BatchNorm statistics
match the target domain.

**Ceiling.** The same V4-Small at 384 px trained *on* mBRSET and tested
in-domain (3 seeds, n = 964 per test split): **0.9331 ± 0.0029** (0.9297 /
0.9368 / 0.9328). So the 49.7 M-parameter teacher's zero-shot 0.936 already
sits *at* the in-domain ceiling, and the 2.8 M-parameter student with AdaBN
(0.907) is within 0.026 of it — 97 % of the ceiling without ever training on a
smartphone image.

Per-seed, first five seeds (in-domain / zero-shot / adapted):

| seed | ctrl | kd | teacher |
|---|---|---|---|
| 0 | 0.9748 / 0.9020 / 0.9088 | 0.9801 / 0.9179 / 0.9223 | 0.9829 / 0.9446 |
| 1 | 0.9729 / 0.8726 / 0.8904 | 0.9882 / 0.8945 / 0.9189 | 0.9879 / 0.9335 |
| 2 | 0.9829 / 0.8868 / 0.8958 | 0.9810 / 0.8954 / 0.9072 | 0.9890 / 0.9298 |
| 3 | 0.9683 / 0.8786 / 0.8955 | 0.9696 / 0.8489 / 0.9084 | 0.9826 / 0.9354 |
| 4 | 0.9820 / 0.8696 / 0.8907 | 0.9736 / 0.8851 / 0.8876 | 0.9956 / 0.9349 |

`kd_seed3` looked like the most informative run: val AUROC 0.9944 (excellent),
zero-shot 0.8489 (the worst), and AdaBN restores it to 0.9084 — a
BatchNorm-statistics mismatch, the mechanism AdaBN exists for. **The replication
in §5.3 changed that reading:** re-run under the final code with the same seed,
`kd_seed3` scored 0.8861 zero-shot. The collapse was an unlucky non-deterministic
roll, not a property of the model, and individual runs should not be
over-interpreted. What does survive is the structural point: in-domain val is
saturated (0.97–0.99) and cannot rank checkpoints by how well they transfer,
and mBRSET cannot be used for selection without breaking the experiment.

### 5.3 Replication under the final code (3–5 September)

The 1 September hardening commit touched the training script (teacher
construction wrapped in `fork_rng`, so the kd arm's random stream is no longer
offset from the control's; AdaBN loader shuffled; `.done` completion markers;
GCG on a timm backbone is now an error). None of it changes the model, data,
loss or selection on CUDA, but the RNG alignment does change the kd arm, so
both student arms were re-run for all seven seeds with the seven teachers
reused (`exp_kd_v4_384_v2`).

**Fixed-seed runs are not bitwise reproducible.** The control's code path was
unchanged, yet only one of the first four control seeds reproduced:

| run | sweep 1 in / zero-shot / adapted | v2 in / zero-shot / adapted | Δ zero-shot | Δ adapted |
|---|---|---|---|---|
| ctrl_seed0 | 0.9748 / 0.9020 / 0.9088 | 0.9631 / 0.9016 / 0.8995 | −0.0004 | −0.0092 |
| ctrl_seed1 | 0.9729 / 0.8726 / 0.8904 | 0.9796 / 0.8815 / 0.8965 | +0.0089 | +0.0061 |
| ctrl_seed2 | 0.9829 / 0.8868 / 0.8958 | 0.9776 / 0.8552 / 0.8743 | −0.0316 | −0.0215 |
| ctrl_seed3 | 0.9683 / 0.8786 / 0.8955 | 0.9683 / 0.8786 / 0.8959 | 0.0000 | +0.0004 |
| kd_seed0 | 0.9801 / 0.9179 / 0.9223 | 0.9809 / 0.9151 / 0.9147 | −0.0029 | −0.0075 |
| kd_seed1 | 0.9882 / 0.8945 / 0.9189 | 0.9855 / 0.8927 / 0.9040 | −0.0018 | −0.0149 |
| kd_seed2 | 0.9810 / 0.8954 / 0.9072 | 0.9895 / 0.9075 / 0.9142 | +0.0121 | +0.0070 |
| kd_seed3 | 0.9696 / 0.8489 / 0.9084 | 0.9693 / 0.8861 / 0.9181 | +0.0371 | +0.0097 |

The run-to-run SD at a *fixed* seed (≈0.02) is as large as the seed-to-seed SD
(0.012). A probe with `torch.use_deterministic_algorithms(True)` set to raise
rather than warn ran a full epoch without flagging any op, so the residual
nondeterminism is not an op lacking a deterministic kernel. The most likely
remaining source is cuDNN algorithm *selection*, which under
`cudnn.deterministic=True` guarantees each algorithm is deterministic but not
that the same algorithm is chosen when GPU memory state differs — and the v2
runs shared their GPU with other jobs while the first sweep ran alone. The
cheap test (two identical runs back to back on an idle GPU, diff the loss
trace) is queued. Three consequences hold regardless:

1. **AdaBN results are immune** — paired *within* a run (same weights, adapted
   vs not), so training nondeterminism cannot reach them.
2. **The kd − ctrl contrast is legitimate but weaker than "paired by seed"
   implies**: pairing buys little power, and the two sweeps are replicates, not
   extra seeds.
3. **Single runs are not evidence** (`kd_seed3`, above).

**v2, seven seeds — the number of record:**

| | zero-shot mBRSET | BN-adapted mBRSET | adapt effect (paired) |
|---|---|---|---|
| ctrl | 0.8822 ± 0.0151 | 0.8924 ± 0.0088 | **+0.0102 [+0.0007, +0.0197] — significant** |
| kd | 0.8832 ± 0.0297 | **0.9043 ± 0.0183** | +0.0210 [−0.0024, +0.0445] n.s. |

Paired kd − ctrl: zero-shot +0.0011, CI [−0.0347, +0.0368], 5/7 — null (as
before). On BN-adapted AUROC **+0.0119, CI [−0.0094, +0.0332], 5/7 —
inconclusive**. In-domain ctrl 0.9741 ± 0.0077, kd 0.9772 ± 0.0079; gap −0.092
/ −0.094.

**What replicated and what did not.**

* *AdaBN on the control* — replicated: +0.0104 (sweep 1) and +0.0102 (v2), both
  CIs excluding zero. This is the project's one lever that is significant in
  two independent sweeps.
* *The distillation × adaptation interaction* — replicated in **direction and
  size**, not in **significance**: +0.0109 [+0.0020, +0.0198], 6/7, in sweep 1;
  +0.0119 [−0.0094, +0.0332], 5/7, in v2. The point estimate is stable; the v2
  CI is twice as wide because the v2 kd arm had one high-variance seed
  (zero-shot SD 0.030 vs 0.019). Over both sweeps, 11 of 14 paired deltas are
  positive with a mean of about +0.011 — but those 14 pairs share 7 patient
  splits, so they are not 14 independent observations and no pooled CI is
  quoted. **This result is demoted from "significant" to "suggestive and
  replicated in direction."** Its honest sentence: distillation does not improve
  zero-shot transfer in either sweep; combined with adaptation it is
  consistently a little better than adaptation alone, by roughly one seed-SD.
* *The ceiling framing* — unchanged: the adapted student sits at 0.904–0.907
  against an in-domain ceiling of 0.933 (§5.2).

### 5.4 The ladder

| | mBRSET AUROC |
|---|---|
| old baseline (V3-Small, 224 px, old recipe) | 0.813 |
| V3-Small, new recipe, 384 px | 0.863 |
| V4-Small, new recipe, 384 px (control, n = 7; sweep 1 / v2) | 0.886 / 0.882 |
| + AdaBN | 0.896 / 0.892 |
| + distillation + AdaBN | 0.907 / 0.904 |
| teacher, zero-shot (49.7 M params) | 0.936 |
| mBRSET-trained ceiling (V4-Small, in-domain) | 0.933 |

A 2.8 M-parameter student with test-time adaptation reaches ~97 % of the
in-domain ceiling and ~97 % of a 49.7 M-parameter teacher's transfer
performance, at 1/18th the teacher's size — in both sweeps.

### 5.5 What is claimable

* **Robust:** the recipe + resolution + V4 backbone effect. Fourteen of the
  fifteen V4 runs land 0.85–0.92 zero-shot (kd_seed3: 0.849) against an old
  baseline of 0.80–0.82.
* **Significant in two independent 7-seed sweeps:** AdaBN on the control
  (+0.0104 and +0.0102, both CIs excluding zero).
* **Suggestive, replicated in direction, not in significance:** distillation
  combined with AdaBN over AdaBN alone (+0.0109 sig. / +0.0119 n.s.; 11 of 14
  paired deltas positive). Say "consistently about one seed-SD better"; do not
  say "significant".
* **Null in both sweeps:** distillation on zero-shot transfer (+0.0022, +0.0011).
* **Noise floor, restated:** seed SD 0.012 *and* fixed-seed run-to-run SD
  ≈0.02. Any effect under ~0.02 needs far more than 7 runs; the AdaBN result
  cleared significance twice *including* this noise, which is why it is
  believable.
* **The operating-point shift (§6) is robust and matters more than any AUROC
  delta:** at a threshold calibrated on tabletop images, sensitivity on
  smartphone images halves (0.88 → 0.54) while AUROC drops only 0.09. A
  screening tool ships a threshold, not an AUROC.
* **Near-parity:** the adapted student (0.907) is within 0.026 of the
  mBRSET-trained ceiling (0.933); the residual gap after adaptation is small
  compared with the 0.12 that the recipe, resolution and backbone removed.
* **Accuracy:** 0.90–0.91 on mBRSET now clears the 82.4 % all-negative base
  rate meaningfully (BRSET in-domain: 5.5 % prevalence, so 95 % accuracy there
  is barely above chance). Lead with AUROC; never headline accuracy without the
  base rate beside it.

## 6. Deployment

`export_coreml.py` on the exact deployed architecture (V4-Small, 384 px,
2.82 M params, fp16, normalisation + softmax folded in):

| | median | p10 / p90 |
|---|---|---|
| Apple Neural Engine (this Mac) | **0.7 ms** | 0.6 / 0.8 ms |
| CPU only | 2.8 ms | 2.7 / 3.5 ms |

Core ML vs PyTorch max abs difference 1.2 × 10⁻⁴ (one random-noise input —
a smoke check; the real-image pass/fail check is
`export_coreml.py --verify-images <dir>`). ONNX INT8 (val-selected
calibration) quantises the V4 to 3.1 MB from 11.3 MB fp32. The Mac ANE is an
*optimistic* proxy — the network is memory-bandwidth-bound and a Mac has far more
bandwidth than an iPhone — so read 0.7 ms as a lower bound on device latency; an
Xcode Core ML performance report on an iPhone gives the literal device number.

**Clinical operating point (`evaluate_deploy.py`, `kd_seed1.pt`, sweep 1).**
Threshold chosen on the in-domain (BRSET) validation split for sensitivity
≥ 0.90: 0.9182 (val sens 0.905, spec 0.996).

| scored on | AUROC | sensitivity | specificity | PPV | NPV | n |
|---|---|---|---|---|---|---|
| BRSET test (in-domain) | 0.9882 | 0.880 | 0.991 | 0.867 | — | 3,230 |
| **mBRSET (smartphone), same threshold** | 0.8945 | **0.535** | 0.984 | 0.876 | 0.908 | 4,884 |

This is the most practically important number in the project. The AUROC gap
is 0.09, but the *operating point does not transfer*: at the tabletop-calibrated
threshold the model misses nearly half of referable DR on smartphone images
while remaining highly specific — its output probabilities are systematically
lower on phone captures (the same BatchNorm-statistics mismatch AdaBN
corrects). Consequences for deployment: (a) a threshold must be calibrated on
the target device, which needs a small labelled handheld set, or (b) the
network must be adapted to the device (AdaBN from unlabelled captures) before a
tabletop threshold can be trusted. Quoting AUROC alone would have hidden this.

**Quantisation (RQ3).** INT8 via ONNX Runtime (val-selected MinMax calibration):
AUROC 0.9867 vs 0.9882 fp32 (−0.0015), 3.13 MB vs 11.26 MB (3.6× smaller),
sensitivity 0.870 / specificity 0.990 at an INT8-recalibrated threshold (the
fp32 threshold does not transfer across quantisation either: 0.9182 → 0.7848).
The 56 ms / 50 ms figures in that report are ONNX-CPU proxies on the lab box,
not device latency; the device number is the Core ML one above.

Chosen checkpoint for deployment: `ck_kd_v4_384/kd_seed1.pt`, selected by
in-domain val AUROC (0.9979), not by its mBRSET score. Its `.mlpackage` carries
source-domain BN statistics (zero-shot 0.8945 for this seed); the 0.9189
AdaBN figure needs `--bn-stats adapted`, and AdaBN on-device would require
re-estimating BN statistics from the phone's own unlabelled captures. Report the two 7-seed sweeps as the science and this checkpoint's numbers as
the shipped model; once a v2 checkpoint is chosen (it carries `model_bnadapt`),
re-run this evaluation on it.

## 7. Open items

1. ~~Ceiling~~ — done (0.9331 ± 0.0029, §5.2).
2. ~~Seeds 5–6~~ — done (§5.2). ~~v2 replication~~ — done (§5.3).
3. ~~`evaluate_deploy.py` on `kd_seed1.pt`~~ — done (§6); the operating-point
   shift is now the lead deployment finding.
4. **Operating point across all v2 checkpoints** (`score_external.py` on the
   fourteen v2 ctrl/kd runs): is the sensitivity collapse at a tabletop
   threshold universal, and does AdaBN restore it? One command, no training.
5. **Nondeterminism source**: two identical 1-epoch runs back to back on an
   idle GPU; if the loss traces match, the divergence is co-scheduling (cuDNN
   algorithm choice under memory pressure) and the fix is one job per GPU.
6. **`export_coreml.py`** (Mac) with real weights — the checkpoint is not on the
   Mac yet (`scp` it); latency will match the 0.7 ms probe.
7. One pre-registered attempt at the teacher–student gap (DINOv2 teacher, or
   α = 0.9 with feature matching), run at 5 seeds and judged by the same paired
   test — one configuration, not a sweep of variants.
8. The segmentation track: the 1 September fix to `make_rng` (persistent
   workers replayed the identical augmentation every epoch) means **every
   `train_idrid.py` result with `--num-workers > 0` predates a result-changing
   fix**, on top of the FGADR split change; its V4-M encoder question
   (`run_arch_sweep.py`) remains open. Treat all prior segmentation numbers as
   superseded until re-run.

## 8. Since 1 September: hardening, deployment tooling, and beyond DR

Recorded in `CHANGELOG.md`; summarised here because some of it changes how
earlier numbers should be read.

**Result-changing fixes (1 September).** `fundus_utils.make_rng` — persistent
DataLoader workers replayed the identical augmentation every epoch; every
segmentation result trained with workers predates this. `model_seg.DecoderBlock`
— GCG and control arms now share bit-identical non-gate initialisation at the
same seed. The orchestrators pass `--eval-tiled-val` through by default with
tiled evaluation. None of these touch the classification sweeps (the
classifier's augmentation uses torch's own RNG, not `make_rng`).

**Deployment tooling.** `export_coreml.py` gained `--bn-stats {source,adapted}`
(AdaBN weights are saved in the checkpoint as `model_bnadapt` from v2 onward), a
per-compute-unit benchmark, and real-image pass/fail verification
(`--verify-images`). `evaluate_deploy.py` reports median latency, qualifies the
CPU-proxy number, and accepts BRSET-trained checkpoints with an external
target-domain operating point.

**Repository.** Supported Python 3.9–3.13 stated and enforced; CUDA index
`cu126`; GitHub Actions running the CPU suite on every push; MIT licence (code
only); `reproduce.sh` / `Makefile`; `train.py`, `train_seg.py`, `seg_dataset.py`
moved to `legacy/`.

**Beyond DR (3–4 September; branches off `main`).** Three disease branches share
the DR harness verbatim — same trainer, paired-seed runner, AdaBN, summariser:

* `disease/systemic` — ten systemic targets from mBRSET's metadata
  (hypertension, nephropathy, neuropathy, myocardial infarction, …), in-domain,
  each run paired with an age+sex logistic baseline on the same split
  (`covariate_baseline.py`) and an optional arm warm-started from the DR student
  (`--init-from`). Only hypertension (71 % prevalence) is well powered.
* `disease/ophthalmic-multilabel` — BRSET's ten ophthalmic labels as one
  multi-label head vs one model per label, in-domain on tabletop images.
* `disease/glaucoma-amd` — adapters for AIROGS, REFUGE, PAPILA and ODIR-5K
  (`public_fundus.py`), `run_public_xfer.sh`, `score_external.py`. No public
  smartphone glaucoma/AMD set exists, so those are tabletop → tabletop transfers.

Novelty assessment, honestly: each disease alone re-treads published ground
(oculomics from fundus, the BRSET multi-label benchmark, cross-dataset
glaucoma). Their value is as **replication arms** for the methodological claims
of §5 — does the adaptation effect, and the suggestive distillation ×
adaptation interaction, hold on a second disease and shift? — and, combined,
as a single self-calibrating multi-head trunk on the phone. Dataset encodings on
every branch are unverified until each inspector runs on the real files; no
results from these branches exist yet.

## 9. Reproduction

One command (env vars for the credentialed data; stages selectable):

```bash
B=<BRSET root> M=<mBRSET root> bash reproduce.sh          # or: make reproduce B=... M=...
```

What it runs, by hand:

```bash
# paired design, V4 student, 384 px, GPU 0 (and V3 student on GPU 1)
SIZE=384 WORKERS=5 STUDENT=timm:mobilenetv4_conv_small.e2400_r224_in1k \
  OUT=exp_kd_v4_384 CK=ck_kd_v4_384 CUDA_VISIBLE_DEVICES=0 bash run_kd_xfer.sh 0 1 2 3 4
SIZE=384 WORKERS=5 OUT=exp_kd_v3_384 CK=ck_kd_v3_384 CUDA_VISIBLE_DEVICES=1 bash run_kd_xfer.sh 0 1 2

# paired statistics
python summarize_xfer.py --dir exp_kd_v4_384 --treatment kd --control ctrl

# deployment
python export_coreml.py --checkpoint ck_kd_v4_384/kd_seed1.pt
python evaluate_deploy.py --root <BRSET> --ckpt ck_kd_v4_384/kd_seed1.pt \
  --external-root <mBRSET> --target-sens 0.90 --calib sweep
```

Data: BRSET and mBRSET (PhysioNet), passed as `B=`/`M=` (on the lab box they
live under `/data/users4/nshaik3/Datasets/{BRSET,mBRSET}` on `arctrdgndev101`); FGADR under
the IIAI research-use agreement (non-redistributable; cite Zhou et al.,
arXiv:2008.09772).

## 10. RetinaReach: self-calibration + capability gate (24 September; branch `retinareach`)

The RetinaReach plan (engineering goal: a phone model that re-calibrates to an
unfamiliar camera from unlabelled captures and declares which targets it can
screen on that device) is built as `retinareach.py`, `capability_gate.py`,
`train_retinareach.py`, `export_retinareach.py`, `run_retinareach.sh`,
`summarize_retinareach.py` (see CHANGELOG). The image model has **not** been
trained yet: BRSET/mBRSET images are only on the lab box. Two parts of the
system could be measured on the Mac today.

### 10.1 The bar each target must clear on the handheld device (real mBRSET labels)

`capability_gate.py --dataset mbrset` on the public mBRSET v0.1 table
(5,164 images, 1,291 patients), RetinaReach split (split seed 42, test = 1,032
images). Comparator = strongest intake-form model (age/sex/diabetes
duration/oral treatment/insulin; logreg or GBM chosen by grouped CV on
train+val). "Must reach" = comparator test AUROC + max(0.02, its CV SD); a
target also needs the paired bootstrap CI of image − metadata to exclude 0.

| target | prevalence | test pos. patients | comparator | metadata test AUROC | image must reach | full chart |
|---|---|---|---|---|---|---|
| dr_referable | 0.176 | 55 | clinical/logreg | 0.756 | 0.794 | 0.749 |
| edema | 0.087 | 25 | clinical/logreg | 0.698 | 0.739 | 0.683 |
| hypertension | 0.714 | 183 | clinical/logreg | 0.727 | 0.760 | 0.743 |
| insulin | 0.208 | 56 | clinical/gbm | 0.806 | 0.845 | 0.812 |
| alcohol | 0.140 | 32 | age_sex/logreg | 0.641 | 0.682 | 0.686 |
| vascular_disease | 0.171 | 41 | clinical/logreg | 0.556 | 0.606 | 0.594 |
| diabetic_foot | 0.137 | 38 | age_sex/logreg | 0.568 | 0.629 | 0.609 |
| obesity | 0.080 | 24 | clinical/logreg | 0.503 | 0.584 | 0.614 |
| myocardial_infarction | 0.077 | 13 — underpowered | clinical/logreg | 0.654 | 0.725 | 0.736 |
| neuropathy | 0.043 | 16 — underpowered | age_sex/gbm | 0.475 | 0.556 | 0.479 |
| nephropathy | 0.036 | 7 — underpowered | age_sex/logreg | 0.543 | 0.634 | 0.608 |
| smoking | 0.064 | 11 — underpowered | clinical/gbm | 0.423 | 0.500 | 0.675 |

The full-chart hypertension baseline (0.743) is in line with the published
metadata-only ~0.765, a sanity check on the comparator. Four systemic targets
cannot pass on mBRSET's test split at any image AUROC (< 20 positive patients):
the gate will report them UNDERPOWERED, which is the honest answer at this
dataset size.

### 10.2 On-device self-calibration: fidelity and cost (Core ML, this Mac)

`export_retinareach.py --verify-images`: 64 ODIR-5K photographs (a camera the
trunk never saw) as the unlabelled captures, calibrated in 4 batches of 16 by
(a) PyTorch AdaBN and (b) the Core ML calibrator averaged over batches, then
scored by (a) the eval-mode network and (b) the statistics-input Core ML graph
(fp16, CPU_AND_NE). Weights: V4-Medium = the retinal-age v5 trunk (a trained
fundus trunk, used only for its numerics; heads random); V4-Small = random
trunk (no trained V4-Small is on the Mac). No screening performance is claimed.

| | V4-Small @384 | V4-Medium @512 |
|---|---|---|
| BN layers / statistics vector | 46 / 25,088 floats | 77 / 67,904 floats |
| calibrator vs AdaBN statistics, max error (of layer scale) | 7.1e-5 | 1.8e-5 |
| probabilities, Core ML vs PyTorch, max abs diff | 0.015 | 0.008 |
| for scale: how far calibration moved the probabilities | 0.70 | 0.15 |
| inference, BN folded (today's export), ANE median | 0.65 ms | 2.00 ms |
| inference, BN from the statistics input, ANE median | 0.94 ms | 4.71 ms |
| calibrator, one batch of 16, fp32: GPU / CPU | 37 / 116 ms | 188 / 943 ms |

Both PASS (tolerance 0.02; the error is the fp16 inference graph's, identical
with PyTorch-computed statistics). ALL ≈ CPU_AND_NE for the statistics-input
graph, so it stays on the ANE. Calibration costs +0.3 ms per screen at the
deployed V4-Small/384 (+2.7 ms for V4-Medium/512); a camera whose profile is
known at export time can ship the folded graph (`--fused --fused-profile`) and
pay nothing. An **fp16 calibrator fails on the ANE** (Program Inference error,
V4-Medium/512, batch 16), so the calibrator ships fp32: calibration is a
one-time cost of ~0.04–0.2 s per 16 captures on the GPU. Mac latencies are an
optimistic bound; the iPhone number needs an Xcode performance report.

**INT8 (26 September).** `--weights int8` (convolutions int8, head float), same
64 ODIR captures, V4-Medium/512 trained trunk: fidelity still PASS (max
probability difference 0.013 vs the float PyTorch model), latency unchanged
(4.46 ms calibratable / 1.97 ms folded on the ANE).

| package | V4-Small @384 float → int8 | V4-Medium @512 float → int8 |
|---|---|---|
| screening model | 5.1 → 2.7 MB | 17.3 → 9.0 MB |
| calibrator (fp32 compute) | 10.0 → 2.7 MB | 34.1 → 9.1 MB |

The whole self-calibrating payload for the deployed V4-Small is 5.4 MB at int8.
A multifunction bundle (screen + calibrate in one package) works but does not
share weights (18.0 MB = 9.0 + 9.1): the two graphs compute at different
precisions.

### 10.3 The phone-side code (Swift reference)

`app/RetinaReachKit` implements the app's procedure on Core ML's public API
(identical on iOS): training-identical preprocessing, the calibrator averaged
over capture batches, the camera lookup, screening at the shipped thresholds.
Against Python on the same captures (a small trained checkpoint): calibration
statistics identical to PyTorch AdaBN (camera distance 6e-11), capability
statuses identical, probabilities within 5e-6. Crop + resize match the training
pipeline to one gray level on 0.3 % of values; the JPEG decoder differs (Apple
ImageIO vs libjpeg: ~24 % of values, mean 0.4 levels), which moves the
calibrated statistics by ~1.5 % of the calibration shift. Full Xcode is needed
to wrap it in an iPhone app; the package itself builds with the command-line
tools.

### 10.4 Choices made in the build (review before the proposal)

* Systemic targets are **linear probes on the frozen, calibrated trunk** (the
  trunk never sees a handheld label, so the DR/edema transfer test stays
  clean). The plan's [DECIDE] "shared trunk vs per-target models" is then
  measurable against `run_systemic.sh`'s fine-tuned per-target models.
* The gate's comparator is the **intake form** (`age_sex`, `clinical`); the
  full chart is reported beside it but does not gate.
* Gate margin 0.02 (the measured run-to-run SD) per run; across seeds the
  final status is the worst per-seed status, demoted if the mean delta does
  not clear the seed SD of the image AUROC.
* Sensitivity floor for SUPPORTED: target 0.85 minus tolerance 0.10.
* Calibration is **inductive**: profiles from each device's train+val images;
  test patients are never in a calibration pool.
* An unfamiliar camera outside every validated profile's envelope gets
  NOT_VALIDATED for every target (conservative lookup, not a performance
  estimate). Envelopes come from 20 pool draws per N; recognition and false
  acceptance are scored out of sample on draws of test-patient captures
  (labels unread), and the camera lookup always uses the unblended measured
  statistics (the prior only enters the inference vector).
* The metadata comparator's seed is fixed across training seeds, so the bar is
  a property of the split, and per-seed image − metadata deltas stay paired.
* BRSET's `insuline` column maps to `insulin`, so the mBRSET-fit insulin probe
  also gets a tabletop row (a handheld → tabletop transfer test), provided the
  encoding audit accepts that column on the real BRSET CSV.

* Controls and mechanism checks now in every run: permuted-label probes,
  a quality-flags-only comparator, calibration metrics, gradable vs
  ungradable strata, camera decodability as-trained vs calibrated; one
  shuffled-source-label run (`SHUFFLE=1`).
* ODIR-5K is the third, unfamiliar camera (DR only; age/sex comparator): it
  tests whether the phone's label-free report matches what that camera's own
  labels show. No licence is stated for ODIR-5K: evaluation only, never
  redistributed.

### 10.5 Mechanism checks and the unfamiliar camera's bar (28 September)

* **Vessel ablation** is built without a vessel model: the multi-scale line
  detector (training-free, published) finds the vasculature, a fixed 12 % of
  the field of view is inpainted, and the control removes the same mask
  rotated 90° (13–16 % overlap with the vessels on ODIR images, vs ~11 % by
  chance). Checked by eye on ODIR photographs: the tree is traced on normal
  images; on hazy images with few visible vessels the fixed quota picks up
  texture, which is why only the paired vessels-minus-control contrast is read.
* **ODIR-5K bar:** age + sex predict referable DR there with AUROC 0.545
  (image must reach 0.568; 135 positive test patients, well powered). On the
  third camera the gate will turn on whether the threshold holds, not on the
  metadata bar.
* **Shared trunk vs per-target models** is now measurable (`PERTARGET=`), paired
  on the same handheld test rows.

### 10.6 First lab-box results: seeds 0 and 3 of 5 (30 September; preliminary)

**The gate behaves as designed.** DR and edema are SUPPORTED on the tabletop
camera (DR AUROC 0.978 / 0.988, sensitivity at the shipped threshold 0.87 /
0.85) and THRESHOLD_DRIFT on the phone camera and on ODIR (they rank well; the
shipped threshold misses too many). All ten systemic targets are suppressed:
six NO_IMAGE_EVIDENCE (hypertension probe 0.63 / 0.57 against an intake-form
bar of 0.76; insulin 0.66 / 0.63 against 0.85), four UNDERPOWERED as §10.1
predicted. Per-target fine-tuned models on the same split are no better
(hypertension 0.615 / 0.599, insulin 0.573 / 0.583), so the systemic result is
not an artefact of the frozen trunk.

**Self-calibration improves ranking but moves the threshold the wrong way.**

| referable DR | AUROC trained → AdaBN | sensitivity at shipped threshold, trained → AdaBN |
|---|---|---|
| phone camera (mBRSET) | 0.894 → 0.935 · 0.906 → 0.923 | 0.638 → 0.572 · 0.645 → 0.487 |
| unfamiliar camera (ODIR) | 0.794 → 0.830 · 0.831 → 0.851 | 0.603 → 0.411 · 0.500 → 0.350 |

Edema behaves the same (phone sensitivity 0.65 → 0.46 · 0.94 → 0.49). The
calibration-size sweep shows the drop is systematic: 16 captures already give
the full AUROC gain and the same sensitivity as 4,132. Working hypothesis:
AdaBN re-centres features on the clinic's own average, and the phone and ODIR
populations have ~2.5× BRSET's referable-DR prevalence, so part of the disease
signal is normalised away. `redesign_calibration.py` tests it (prevalence-
controlled calibration pools, including on the tabletop camera where only
prevalence changes) and three label-free fixes (shallow-only recalibration,
the in-forward prior, EM prevalence estimation with an expected-sensitivity
threshold).

**The shipped threshold flags fewer phone images than are diseased.** Referable
DR is 5.5 % of tabletop test images and 15.6 % of phone test images (2.8×). On
the phone the shipped threshold flags 11.3 % as trained (both seeds) and 10.5 % /
8.0 % after AdaBN. Even if every flagged image were a true case, sensitivity
could not exceed 0.113 / 0.156 ≈ 0.72, below the 0.75 floor, before calibration
makes it worse. The flags themselves are mostly right (85–95 % are referable
DR; specificity ~98–99 %): the threshold is too strict for this population, not
the ranking too weak. A fix therefore has to raise the flag rate on the phone,
which also means "flagged fraction stable across devices" is the wrong design
criterion when prevalence differs; sensitivity at the floor is.

**A defect found in the first results.** The source prior had been blended
into each layer's statistics after the fact; with it, sensitivity fell to 0.16
at N = 16, below both endpoints. The prior is now applied in the forward pass
(Schneider et al. 2020); runs record `prior_mode`, and the summary and figures
drop the prior rows of runs made before the fix. The phone path
(`blend_vector`) still blends post hoc: ship prior 0 or shallow-only until the
collector blends in-forward.

### 10.7 Label-free threshold (2 October; simulated, not yet on real data)

The same unlabelled captures that give the BN statistics can re-set the
threshold (`retinareach.label_free_threshold`, references fit on tabletop
validation and shipped in `profiles.json`):

- **em**: estimate the clinic's prevalence by EM on Platt-calibrated scores
  (Saerens et al. 2002), then take the threshold whose expected sensitivity
  under the EM posteriors reaches the target.
- **anchor**: move the shipped threshold in logit space by how far the lower
  quartile of the captures' scores sits from tabletop validation. The lower
  quartile is almost all disease-free eyes at any plausible prevalence, so it
  tracks a shift of the whole score distribution without estimating prevalence.

In simulation (binormal scores, source prevalence 0.055, target 0.85):

| scenario | shipped | em | anchor |
|---|---|---|---|
| prevalence 0.156, no score shift | 0.83 | 0.85 | 0.81 |
| prevalence 0.156, scores shifted down 1 logit | 0.51 | 0.37 | 0.83 |
| as above, positives lose a further 0.5 | 0.31 | 0.19 | 0.66 |
| prevalence 0.35, no score shift | 0.85 | 0.86 | 0.75 |

EM is right only under a pure prevalence change: a score shift reads to it as
"almost no disease here" (estimated prevalence 0.002–0.03) and its threshold
ends up worse than the shipped one. The phone data show a score shift, so EM is
expected to fail there. The anchor survives a uniform shift, loses some
sensitivity as prevalence rises, and only partly recovers when disease signal
itself shrinks. Capture count matters more for the threshold than for AUROC:
from N = 16 captures, 66–80 % of simulated clinics reach the floor (two
simulation seeds); from N = 128, 95–99 %. If real data agree, a clinic would
calibrate the statistics on its first 16 captures and keep refining the
threshold over its first ~100–150 screens.

What the real runs now record: `operating_point.csv` (each device's full pool,
every method, sensitivity with a patient-bootstrap CI; the tabletop rows check
the home camera loses nothing); `sens_<t>__em` / `sens_<t>__anchor` columns in
the calibration-size sweep (N = 4 … 512, threshold from the same N captures);
`redesign_calibration.py` experiment C (both methods from N captures on the
finished seed-0 and seed-3 checkpoints, 10 draws per N). Not yet on the phone:
`app/RetinaReachKit` still applies the shipped threshold.

### 10.8 Redesign round 1 on real data (3 October; seeds 0 and 3, referable DR)

`redesign_calibration.py` (experiments A, B1, B2, B3-EM; the anchor and
experiment C were added after this run).

**The mechanism is prevalence.** On the tabletop camera, where only the
calibration pool's prevalence changes, sensitivity at the shipped threshold
falls 0.91 → 0.85 → 0.46 as pool prevalence goes 0 → 0.057 → 0.35, with AUROC
flat (0.980–0.986). The phone (0.72 → 0.66 → 0.53 → 0.38, pool prevalence 0 →
0.35) and ODIR (0.51 → 0.31) do the same. AdaBN cannot tell a new camera from a
clinic with more disease.

**Most of §10.6's AUROC gain is not camera adaptation.** Re-estimating BN
statistics on clean tabletop images (no target image at all) already lifts the
other cameras; the target camera's own statistics add little on top:

| AUROC | as trained | tabletop statistics | AdaBN on the camera |
|---|---|---|---|
| phone, seed 0 · 3 | 0.894 · 0.906 | 0.906 · 0.923 | 0.935 · 0.923 |
| ODIR, seed 0 · 3 | 0.794 · 0.831 | 0.830 · 0.849 | 0.830 · 0.851 |

The training-time running statistics come from augmented batches and compress
the logits (tabletop mean logit of positives 2.1 / 5.2 as trained vs 10.1 /
12.1 re-estimated). Camera-specific gain: +0.029 / 0.000 on the phone,
0.000 / +0.002 on ODIR. The capability table's `trained` protocol is therefore
a weak baseline; the fair comparison for camera calibration is tabletop
statistics.

**Shallow-only recalibration keeps the gain and drops the cost.** Recalibrating
the first 23–34 of 46 BN layers gives AUROC at or above full AdaBN (phone
0.925–0.933 vs 0.929; ODIR 0.854–0.858 vs 0.841) with sensitivity back near
the unadapted level (phone 0.68–0.69 vs 0.53 full AdaBN, 0.68 unadapted; ODIR
0.51–0.55 vs 0.38). It does not reach the floor on its own (seed 3: 0.62–0.63).

**The in-forward prior now interpolates** (phone sensitivity 0.55 / 0.59 /
0.64 at alpha 0.25 / 0.5 / 0.75, between 0.53 and 0.68) but adds no AUROC:
shallow-only dominates it.

**EM works only on unadapted scores**, as the simulation predicted. Tabletop
statistics + EM threshold: phone sensitivity 0.72 / 0.83 (estimated prevalence
0.12 / 0.17 vs 0.18 in the pool), ODIR 0.71 / 0.62. After full AdaBN, EM
reads the shifted scores as low prevalence (0.07) and sensitivity stays at
0.55 / 0.53.

**Resulting design.** Recalibrate the shallow layers for the camera; re-set the
threshold label-free for the clinic's prevalence. The shallow depth (half the
BN layers, `--shallow-frac 0.5`) is fixed now from seeds 0 and 3; seeds 1, 2
and 4 are the confirmation. Still to measure: shallow + anchor/EM, and how many
captures the threshold needs (`redesign_calibration.py` B3 and C on all five
checkpoints). Mean logits suggest the anchor fits the phone's shift (seed 0:
negatives −1.3, positives −1.1 under AdaBN) but would under-correct at very high
prevalence, where positives fall about twice as far as negatives (tabletop,
prevalence 0 → 0.35).

**Round 2: the label-free thresholds on real data** (`redesign_v2`, same two
checkpoints, before the shallow base existed). Sensitivity, seed 0 · 3:

| threshold, full pool | phone, tabletop statistics | phone, AdaBN | ODIR, tabletop statistics |
|---|---|---|---|
| shipped | 0.66 · 0.70 | 0.57 · 0.49 | 0.59 · 0.45 |
| anchor | 0.63 · 0.52 | 0.65 · 0.49 | 0.41 · 0.34 |
| EM | **0.72 · 0.83** | 0.55 · 0.53 | **0.71 · 0.62** |

*The anchor fails on real data.* It assumed a new camera moves every score
together. Real cameras compress the scores instead: under tabletop statistics
the phone's healthy eyes score higher than the tabletop's (mean logit +0.2 /
+2.9) and its referable eyes lower (−2.8 / −1.9); ODIR the same (+2.0 / +2.5,
−3.6 / −4.3). The lower quartile rises, so the anchor raises the threshold
while the positives fell: worse than shipping the threshold unchanged. The
simulation's uniform-shift model was wrong, and only the real cameras showed it.

*EM on unadapted scores is the best label-free threshold so far*, at a
specificity cost (phone flags 15–23 % vs 13.5 % shipped; specificity
0.95 / 0.88). It converges from few captures: seed 0's phone sensitivity is
at its full-pool value from 8 captures, seed 3's climbs to it by 32–64
(0.70 → 0.82). What remains is bias, not noise: EM underestimates prevalence (0.12 / 0.17 vs 0.18; the tabletop Platt
map overstates confidence on compressed scores). Share of N-capture draws
reaching the floor on the phone: 0.55–0.85 across N = 8 … 512 (seed 3 mostly
above, seed 0 mostly just below); on ODIR it falls from 0.30 at N = 8 to 0 at
N ≥ 64 — a consistent threshold that is consistently too high. After full
AdaBN no threshold method reaches the floor on either camera.

Not yet measured: EM on shallow-recalibrated scores (B3/C shallow base). If it
too stays below the floor, the label-free design reaches its limit, and the
honest outcome is a device that reports THRESHOLD_DRIFT on a new camera until a
small labelled check is done there.

### 10.10 Round 3 of the redesign, built 25 October (not yet run on the Canon checkpoints)

What the 5-seed Canon sweep showed (24 October; per patient, shipped threshold,
mean over seeds): Canon sensitivity 0.932 / specificity 0.949 and the held-out
Nikon 0.954 / 0.933, both meeting the IDx-DR targets on every seed; the phone
0.815 / 0.762 as trained and 0.655 / 0.958 after full AdaBN (AUROC 0.913 →
0.926), meeting them on no seed; edema as trained flagging 59 % ± 24 % of phone
images; every systemic probe failing the gate, four UNDERPOWERED. Three changes
were built to test on those checkpoints without retraining:

* **The prevalence-matched calibration pool** (experiment D in
  `redesign_calibration.py`, `retinareach.prevalence_matched_sample`). Experiment
  A located AdaBN's sensitivity loss in the pool's disease rate; the device now
  builds a pool at the source's rate from its own posteriors: captures scored
  under tabletop statistics, EM for the clinic's prevalence and each capture's
  posterior, weights `r·a + (1 − r)` with `a` solved so the pool's expected rate
  is the source's (or zero), calibration batches resampled by those weights. The
  floor of what the pool can reach is set by how soft the posteriors are, and
  `matched_expected_prev` reports it label-free beside the labels' audit value.
* **Two threshold rules that survive score compression.** `em2` estimates the
  prevalence where the Platt map holds (the captures under tabletop statistics)
  and places the threshold on the same captures' calibrated scores; `rate` flags
  the top fraction `π·0.85 + (1 − π)·(1 − source specificity)` by rank alone. In
  simulation with ranks kept and logits compressed to 0.6× (the phone's
  pattern), the shipped threshold's sensitivity moves, `em` on the compressed
  scores over-flags, `anchor` collapses, and `em2` / `rate` hold 0.85. Every
  method now runs on every base in B3 and C, the ladder prints specificity next
  to sensitivity, and `score_once.py` accepts `calibrated:em2:<rule>` as the
  Messidor-2 primary.
* **Cross-fitted systemic probes** (`probe_folds.py`, or `--probe-folds 5` in a
  run): each probe fit 5-fold out of fold over all 1,291 handheld patients with
  the trunk frozen, the comparator cross-fit on the same folds. Positive patients
  available for the gate: nephropathy 46, neuropathy 55, myocardial infarction
  98, smoking 81, against 7–16 on the test split. Rows carry protocol
  `calibrated_oof5`; the test-split rows are kept beside them.

The phone path follows: `export_retinareach.py` ships the threshold references
and the shallow depth, and `app/RetinaReachKit` calibrates in `full` or `shallow`
mode and re-sets the threshold by `em2` or `rate` with the same arithmetic;
defaults are unchanged. Next: the ladder and `probe_folds.py` on
`ck_rr_canon/seed*.pt` (RUNBOOK step 5), then the primary for the Nov 8 look is
chosen from the ladder.

### 10.9 Next run (lab box)

```bash
# seconds, no GPU: are the systemic probes reading DR as a stand-in? (needs the mBRSET label table)
python dr_proxy_check.py --dir exp_retinareach
# minutes per checkpoint, no retraining: mechanism (A), the fixes (B1-B3), capture count (C);
# rerun on every checkpoint as seeds 1, 2, 4 finish
python redesign_calibration.py --ckpt ck_retinareach/seed0.pt ck_retinareach/seed3.pt \
    --out exp_retinareach/redesign_v2
B=<BRSET root> M=<mBRSET root> U=kaggle:andrewmvd/ocular-disease-recognition-odir5k SHUFFLE=1 \
  PERTARGET="hypertension insulin" CUDA_VISIBLE_DEVICES=0 bash run_retinareach.sh 0 1 2 3 4
# (a preflight runs first and stops the sweep if anything is wrong; figures at the end
#  if matplotlib is present, else: python3 plot_retinareach.py --dir exp_retinareach)
# on the Mac, with a trained checkpoint
python export_retinareach.py --checkpoint ck_retinareach/seed0.pt --weights int8 --fused \
    --fused-profile handheld --verify-images <captures> --benchmark \
    --swift-cli app/RetinaReachKit/.build/release/retinareach-cli
```

### 10.11 Simulated phone photos for training (built 30 October, reviewed and fixed 31 October; first box results 2 November, one seed scored)

**Why.** The phone-ceiling run (seed 0) split the phone gap: the Canon model ranks phone
photos almost as well as a phone-trained one once AdaBN re-estimates its statistics
(AUROC 0.920 vs 0.923), but at 0.85 sensitivity its test-oracle specificity is 0.79,
against 0.86-0.89 for models that saw phone photos. The shift lives at the
high-sensitivity end, and the only fix so far needs phone labels (the mixed model).
`phone_sim.py` renders the tabletop training photos as phone photos instead, from
statistics of unlabelled phone photos.

**What differs, in the model's view** (`fundus_samples/`, 16 BRSET vs 16 mBRSET, model view
at 384 px; AUROC 0.5 = the cameras cannot be told apart by the statistic; every number is
16 vs 16 and must be re-measured by `phone_sim.py fit` on the train split):

| | tabletop (BRSET) | handheld (mBRSET) | |
|---|---|---|---|
| FOV in model view | circle cut top and bottom, then squashed into the square: aspect 0.80, 88 % fill, Canon's orientation tab | exact digital circle: aspect 1.00, 79 % fill | the loader, not the optics, squashes Canon retinas ~20 % |
| field of view | | ~1.10x narrower (disc-fovea distance 0.67 vs 0.61 FOV radii; the disc radius ratio, 1.15, is an upper bound: phone discs bloom); disc at 0.45 vs 0.58 of the radius | |
| colour | orange, even | darker brick red; disc blown out to white in 14/16 | |
| illumination | even (log-field SD 0.15) | tilted (0.62 vs 0.17 log per frame half-width, bright toward the bottom), blotchy (residual 0.16 vs 0.04), redder at the rim (B/R x0.52), bluish haze crescent at the bottom rim in 7-13/16, dark crescents in 7/16 | AUROC 0.95 (tilt), 1.00 (blotch) |
| sharpness | vessel edge 2.29 px | 2.34 px: not blurrier | the extra high-frequency power is grain |
| grain | ~0.3 % | 0.86 / 255 at 384, luma-only (R-G 0.89), nearly white | AUROC 0.87 |
| channel structure | R-G 0.61, B-G 0.56 | R-G 0.84, B-G 0.88 (the phone ISP) | AUROC 1.0 |
| none at 384 | | phone JPEG blocks, chroma subsampling, chromatic aberration, veiling haze | |

Tabletop-only artefacts the simulator leaves alone: a central lens-reflex spot (10/16),
fixed sensor-dust specks at microaneurysm size in two camera groups (14-88 per image, 0.6-0.9
px at 384, ~6.5 % contrast), and stitched frames with a duplicated band (3/16 of the
2672x2056 frames). The dust is worth a look on its own: it is microaneurysm-like structure
in normal tabletop photos that the phone does not have.

**Design.** One row of measurements per real phone photo (the bank: colour, illumination
shape, blotchiness, rim profile, disc bloom, detail, grain, channel structure); each simulated
photo takes one whole row, so its colour, light, grain and rim belong together. Stages in
order: field (un-squash, zoom >= what clears the truncated FOV, shift toward the detected
disc, aperture), light, colour (green untouched; red and blue pulled toward green's
structure -- the phone ISP's fingerprint and the strongest single cue a frozen ImageNet network
found -- then ratio-preserving gains), disc bloom, detail (blur only, <= 0.8 px), grain (size
and channel correlation calibrated by simulation), rim. A drawn photo's horizontal light and rim are
mirrored when its disc sits on the other side. Training renders from the photo's whole FOV,
1.5x supersampled so the zoom costs no detail -- the view `fit` and `check` measure it on; the
photos it leaves alone keep the ordinary training crop.

**Label safety, measured not assumed.** Lesion contrast, on dots planted in the real tabletop
samples (green-channel depth / height against a 6-10 px ring, before vs after): the chosen
colour stage x0.97 / x0.96; a 3x3 optimal-transport colour map x1.72 / x1.44; a per-channel
map x1.97 / x1.96; real phones vs tabletop ~x1.1-1.2 (colour measurement). The moment-matching
maps closed more of the statistical gap (mean 0.17 vs 0.21) but would teach the model that
phone lesions are MORE conspicuous than tabletop ones, the opposite of what it will meet, so
they are kept only as ablation modes. Green is the channel the colour stage leaves alone; red
and blue take on green's structure, so a small red lesion's luminance contrast rises (planted
microaneurysm-sized dots, whole chain, medians: luminance x1.4, red x2.2, blue x1.8). Real
phones move the same way -- their vessel contrast over the tabletop's is x1.65 in luminance,
x1.9 in red, x6.0 in blue -- and small dark spots' luminance / green contrast reads 0.45
tabletop, 0.54 real phone, 0.62 simulated: the simulator goes ~15 % further than the phone.
Five other candidate designs drew lesion-like structure
on the samples and were dropped (CHANGELOG 2026-10-30): per-channel histogram matching (red
blotches, purple foveal rings), per-channel illumination gains (a magenta rim ring), a
luminance-wide highlight curve (white specks on rim reflections), unsharp masking, and
blotches at half the measured scale (haemorrhage-sized dark patches). The tests (synthetic
fundi) check that haemorrhages and exudates planted on a tabletop photo keep their sign and
0.7-1.3x of their relative contrast in red, green and luminance (0.65 at the 0.8 px blur cap;
both moment-matching maps fail it, as do an unsharp mask and a blur past the cap), that the
disc bloom changes nothing beyond 1.1 disc radii and leaves a lesion centred at 1.25 radii
alone, that no stage but the grain adds a lesion-scale spot to a clean fundus more than 2 disc
radii from the disc (also at the model's size with the field and the bloom on, where 3 %-deep
microaneurysm-sized dots are found), and that grain lands at the drawn photo's level. At the
disc's margin (0.9-1.1 radii) a few bright flecks remain on real photos: 4-6 in 48 renders of
the samples, against 14-20 before the review. What the simulator can still remove: peripheral
lesions outside its field -- renders keep ~65 % of the Canon FOV's area (r < ~0.76 FOV radii);
the phone's narrower field alone would keep ~86 %, the rest is the extra zoom the aperture
needs to clear the truncated Canon frame (median 1.31 on the samples against the fitted 1.10),
and a dark tabletop FOV edge can push the zoom up to 1.8 (not seen on the samples; the fit
report counts it) --, detail on a blown-out disc (new vessels on the disc, median x0.5-0.7),
faint microaneurysms under grain, and the red part of lesions where red saturates (~4 % of the
simulated retina against ~0.6 % on real phones, mostly where the transferred light brightens a
Canon photo's already high red; green still carries them).

**Review (31 October).** A review (geometry, photometry, integration and leakage, label
safety, GPU cost, tests), every finding above nit level reproduced by a second check, found
these problems, now fixed (CHANGELOG 2026-10-31): (1) training never used the view the
simulator had been measured on -- the trainer handed it the random-resized training crop,
which cuts a Canon frame's FOV on all four sides, so the FOV ellipse could not be read and
simulated training retinas came out ~14 % wide (now: the whole-FOV view, from the same
decode); (2) the disc bloom reached 1.3 disc radii and made peripapillary haemorrhages and
exudates up to 2-4x more conspicuous, and on a PDR eye a laser-scar patch took the disc's
place on every training view and was bloomed white (now: the disc only, and no disc-keyed
step when the pick is ambiguous); (3) `fit` crashed on any GPU; (4) the 576 -> 384 warp
aliased texture into crisper, microaneurysm-like dots; (5) nothing stopped a profile fitted on
another split, or holding handheld test photos, from reaching training (now refused), and
ablations could only be chosen on the decision split (now `PART=val`). The fixes cost
the sample realism a little (below): the bloom now stops at the disc, so the simulated photos
clip less than the phone's, and the warp no longer manufactures mid-band detail.

**Realism on the samples** (cross-fitted, `phone_sim.py fit --validate`, refitted after the
review): mean |AUROC - 0.5| x 2 over 21 statistics falls from 0.59 (tabletop vs real phone)
to 0.18 (simulated vs real phone; 0.16 before the review's fixes). Channel-structure
fingerprint B-G 1.00 -> 0.30 and R-G 0.80 -> 0.16, grain 0.74 -> 0.09, tilt 0.91 -> 0.15,
shadowed area 0.59 -> 0.02, blotchiness 0.99 -> 0.46 (kept on the low side on purpose: finer
or stronger blotch fields drew banding and haemorrhage-like patches), disc whiteout (clipped)
0.13 -> 0.16 (the simulated photos now clip less than the phone's: 1.3 % vs 2.1 % of the FOV).
Through a frozen ImageNet ResNet-18 (camera classifier on
whole-view and interior-patch embeddings, bank and classifier cross-fitted on disjoint phone
halves): p(phone) 0.06 tabletop -> 0.61 simulated (real phone held out 0.84), embedding MMD^2
to the phone 0.114 -> 0.063 (phone-vs-phone floor 0.027) -- about 70 % and 58 % of the gap;
the colour stage does most of it (MMD^2 0.116 -> 0.084), then the disc bloom, grain and field.
The fixed classifier still scores simulated below real (AUROC 0.19 against 0.5 for
indistinguishable): the simulator is closer, not identical. With 8-row half banks and 16 tabletop photos this is a
smoke test of the machinery, not a result; the real reading is `fit_report.txt` from the full
train split and `style_transfer_xfer.py check` (the trunk's own camera probe and BN-statistics
distance).

**Next run (lab box).**

```bash
cd ~/Oculomics && git pull && mkdir -p exp_phone_sim
B=<BRSET root> M=<mBRSET root> bash run_phone_sim.sh 0 2>&1 | tee -a exp_phone_sim/run.log                      # fit, check, train, score
B=<BRSET root> M=<mBRSET root> STAGES="train score" bash run_phone_sim.sh 1 2 3 4 2>&1 | tee -a exp_phone_sim/run.log
```

Decision rule, read on `exp_phone_sim/score/score_summary.txt` (phone test, `calibrated`
protocol, mean over seeds and the per-seed difference paired with the Canon sweep; the score
stage scores every seed both sweeps have): Canon + simulated phone photos
reaching oracle specificity >= 0.825 at 0.85 sensitivity (the IDx-DR line; Canon-only ~0.79,
mixed with real phone photos 0.86) means the gap is learnable from the tabletop photos alone;
no gain means the simulator misses what matters (check the camera probe in `check`), and a
drop on the Canon test means p is too high. Ablations (`P` 0.25 / 0.75, `STRENGTH` 0.5,
`FIT_EXTRA="--colour-mode mk"`, `FIT_EXTRA="--select icdr0"`, each with a fresh `ARM_OUT` /
`ARM_CK`, and a fresh `CK` for a profile) are compared on the validation split with `PART=val`
(the commands are in `run_phone_sim.sh`'s header); there the tabletop rows are in-sample --
that split chose each arm's epoch and threshold -- so the Canon side of a choice is a guard
only. The chosen arm is then read on test once (`FINAL=1 STAGES="score patient"`); the trainer's own
handheld test numbers for each arm are not consulted while choosing.

**First box results (2 November; the fit and check on all five Canon-only checkpoints, the
score on seed 0 only -- provisional).** The fit on 2,000 mBRSET train-split photos: mean gap
0.62 (tabletop vs real phone) -> 0.13 (simulated vs real phone), 120 training-split photos per
side, cross-fitted; the renders' median zoom 1.32 against the fitted angular scale 1.18, the
FOV ellipse read on 119 of 120, 2 zooms pushed by a dark FOV edge, 2 ambiguous disc picks.
`check` (means over the five seeds): the trunk's own camera probe calls 0.85 of simulated
ICDR-0 photos handheld (colour and FDA transfer <= 0.09, real phone 0.997) and the
BN-statistics camera distance falls 0.015 -> 0.0025 (floor 0.0002); the handheld-trained judge
flags 0.32 of simulated ICDR-0 eyes against 0.33 of the originals, so no disease is invented;
but referable eyes lose signal -- the Canon model's sensitivity on simulated referable photos
falls 0.87 -> 0.74 and the judge's AUROC 0.92 -> 0.86, more than under colour or FDA transfer.
Part of that is the camera shift training should cover; part is label noise, since the field
keeps ~65 % of the Canon FOV and a referable eye can lose its peripheral lesions while keeping
its label (§10.12 tests it). Seed 0 on the phone test split, Canon only -> + simulated phone
photos: calibrated oracle specificity at 0.85 sensitivity 0.788 -> 0.820 (AUROC 0.920 ->
0.912); as trained, oracle specificity 0.787 -> 0.713 and, at the shipped threshold,
sensitivity / specificity 0.70 / 0.94 -> 0.82 / 0.79 (flagged 16 % -> 31 %); Canon test
unchanged (calibrated AUROC 0.978 -> 0.980, oracle specificity 0.964 -> 0.974). Seed 0's
Canon-only baseline sits below the five-seed AdaBN mean of the phone-ceiling run (0.819), and a
second seed-0 run ran beside the sweep on the same GPU and may have written that score, so the
decision waits for the paired five-seed block. The simulator costs 932 ms per batch on the RTX
A2000 (inflated by that concurrent run), about 7 h per seed.

### 10.12 Per-patient referral rule and the whole-field arm (built 2 November; not yet run on the box)

**Per patient.** The shipped threshold is fixed on single photos, and `referral_outcomes.py`
refers a patient when any gradable photo reaches it. The maximum over a patient's photos lifts
sensitivity above the image-level target and pulls specificity below it: no model meets the
targets per patient, phone-trained ones included (phone-only, seed 0: 0.891 / 0.767 at its
shipped threshold; its five-seed image-level oracle specificity is 0.868). `patient_rule.py` scores finished
checkpoints (no retraining) and compares three rules, every threshold set on tabletop
validation -- the camera the device ships from, so no handheld label sets one: `shipped` (the
current rule, reproduced count for count), `any_patient` (the same score, its threshold re-set
on tabletop-validation patients) and `eye_mean` (each eye's gradable photos averaged, the
higher eye; the pre-specified new rule). Each also reports the scored split's own patient-level
oracle specificity, a ranking ceiling rather than a device. Retakes, truth and gradability are
`referral_outcomes.py`'s. `run_phone_sim.sh` runs it as stage `patient` on the same seed pairs
as `score`; the Canon sweep alone is scored with `--ckpt canon_only=ck_rr_canon/seed<s>.pt ...`.

**The whole field (ablation).** `FIELD=whole` (`--phone-sim-field whole`) keeps zoom 1 and no
framing shift, so the whole tabletop FOV stays inside the aperture; the un-squash, rotation,
aperture and disc bloom stay, and the truncated FOV's flat top and bottom stay black (a
tabletop cue the phone field exists to remove). It answers one question: does the phone
field's crop cost more, through label noise, than its realism buys? Its `check` stage needs no
training (it reads the Canon-only checkpoints) and says first whether the referable signal comes
back (`tab_sens` back toward 0.87); the arm is then trained and chosen on the validation split
like any ablation (`PART=val`, `FINAL=1` for its single test read).

**Seed ensemble (built 6 November; not yet run on the box).** `patient_rule.py --ensemble`
averages each arm's seeds photo by photo and scores the average like one more seed: its shipped
threshold re-set the trainer's way on the averaged tabletop-validation photos, then the same three
patient rules. Next to it, image-level AUROC and oracle specificity for every seed and the
ensemble (the score stage's reading), so the ensemble is read against the mean and the best of
the seeds it averages. It needs no GPU once `predictions.csv` exists; the `patient` stage runs it,
and an earlier run is re-read with

```bash
python patient_rule.py --from-predictions exp_phone_sim/patient/predictions.csv --ensemble --out exp_phone_sim/patient_ens
```

On the phone the ensemble runs all five networks on each photo (~5 x 0.7 ms on the ANE for
V4-Small at 384). The phone-ceiling arms (`train_phone_ceiling.py`) save checkpoints without
per-camera BN statistics, so `patient_rule.py` cannot score them; only `train_retinareach.py`
checkpoints (the Canon sweep, the simulator arms) can be ensembled here.

### 10.13 Simulator render /3 and the handheld-trained referees (built 17 November; run on the box 24-27 November, §10.14)

**What the box said was off.** Three readings, each from a report already on the box:

| reading | simulated | real handheld | source |
|---|---|---|---|
| zoom of the renders | 1.32 | 1.18 (the fitted angular scale) | `fit_report.txt`, FIELD line, 120 renders |
| Laplacian variance | 0.0002 | 0.0004 (tabletop 0.0004) | `check_summary.txt`, `sharp` |
| Canon-only model, validation | AUROC 0.896, sensitivity 0.66 | AUROC 0.920, sensitivity 0.76 | effects table, seed 0 (one seed) |

The zoom was not the phone's: it was whatever let the phone's circular aperture clear the Canon
frame's flat top and bottom, so every simulated retina came out 12 % too large with a fifth less
of it in view. The softness had three sources, found on the samples: the warp's prefilter (one
isotropic blur sized for the frame's larger, vertical step: 0.58-0.67x of a reference render's
Laplacian energy), the magnification itself, and the detail stage, which matched mid-band energy
per unit background contrast -- lower on the handheld because its contrast is higher, not because
it is softer -- and so blurred renders that were already softer than their drawn photo.

The Laplacian row itself turned out to be mostly not a reading of sharpness (*What stays open*,
below): `check` took that statistic with the frame's border lines in, and on a tabletop frame,
cut along its whole top and bottom rows, the border is most of the number. With the frame edge
counted as outside, tabletop photos read 0.00015 on the samples, the old render 0.00019 and
handheld photos 0.00029: the renders were never softer than both cameras by this statistic. They
were softer than the phone where it matters, on vessel edges (0.46 against 0.53, below), and that
is the reading the changes are judged on.

**What changed** (`phone_sim.py`, profile format `phone_sim/3`; CHANGELOG 2026-11-17). (1) `fill`:
the field stage renders at the handheld's own scale; the caps the aperture then reaches past a
truncated frame's cut are the mirror image of the retina beside the cut (3.4 % of the circle in the
median render on the samples, at their fitted scale of 1.10; less at the box's 1.18, where the
aperture reaches less far past the cut; up to 0.18 FOV radii, then the zoom rises), the mirror line set past the rows
over which a frame darkens toward its cut and following the frame's edge column by column. (2)
`prefilter: matched`: the warp
blurs each axis as far as the loader's antialiased resize would at that axis's step. (3)
`detail_by: rank`: the detail stage matches edge sharpness (fine over mid-band amplitude on the
strongest structure away from the disc; a new bank reading) by rank: a render at the q-th
quantile of the renders `fit` read is blurred down to the handheld photos' q-th quantile, and one
already softer is left alone. A `phone_sim/2` profile keeps the old render (pixel for pixel
against the committed code on the samples: render, geometry and training views all differ by 0.0;
a test holds it to renders stored from the last commit before the change, every stage in play),
so the arm trained with it can still be re-read.

**On the samples** (16 BRSET photos rendered against 16 mBRSET photos; a smoke test of
direction, not a result). `fit`'s report at seed 0; every simulated AUROC is within a fold, a
fold's renders against the real photos behind the other half of the bank:

| | old render | new render | real handheld |
|---|---|---|---|
| zoom, median | 1.31 | 1.13 | fitted scale 1.10 |
| edge sharpness, vessels (disc left out); AUROC gap | 0.46; 0.41 | 0.53; 0.05 | 0.53 (tabletop 0.59) |
| edge sharpness, disc included; AUROC gap | 0.40; 0.59 | 0.44; 0.47 | 0.51 (tabletop 0.57) |
| Laplacian variance, frame edge counted as outside; AUROC gap | 0.00019; 0.56 | 0.00022; 0.47 | 0.00029 (tabletop 0.00015) |
| realism gap, mean over 26 statistics | 0.220 | 0.202 | 0 (tabletop 0.570) |
| resampling vs a 3x-oversampled render reduced by the loader's resize (Laplacian energy) | 0.58-0.67x | 0.91-1.06x | |
| frozen ResNet-18: MMD^2 to the phone | 0.060 | 0.056 | floor 0.027 |
| frozen ResNet-18: p(phone) | 0.58 | 0.57 | 0.84 |

Closer on scale and on vessel-edge sharpness, slightly closer in a frozen network's embedding, no
more phone-like to that network's camera classifier (for those two rows the renders' detail ranks
were read on all sixteen tabletop photos, in-sample on that side). Without the detail stage that
network reads p(phone) 0.55 and MMD^2 0.056: the stage costs it nothing. The report's halving (the
fixed even/odd split, the same at every seed) is kind to the new render's vessel edges: on it the
gap is 0.04 averaged over three render seeds. Over the three other halvings of the same photos it is
0.19, and over all four 0.15 (next table), not 0.05.

**Sharpness.** The first build of this change matched the detail stage to the drawn photo's edge
sharpness read over the whole photo, and its renders read softer than the phone on that reading,
which looked like a need for sharpening. Three things were wrong with that.

*Where the reading is taken.* With the disc in, the reading is mostly the bloom's: switched off on
the same draws, the whole-photo reading of fully bloomed renders is 0.49 instead of 0.44 (handheld
0.51), and nothing away from the disc moves. Once the disc is blown out its rim is the strongest
edge in the photo, and on a bloomed render the reading there sits about 0.08 below the vessels'
(0.02 on phone photos; renders without a bloom read the same either way) -- not because the bloom
draws the rim softer than the phone's, but because it draws it shorter (*The disc's rim*, below).
Away from the disc the renders reach the detail stage sharper than the phone photos (0.56 against
0.53; `fit`'s DETAIL line). So the reading now leaves the disc out, for the bank and for the render
alike, and the report keeps the whole-photo reading as a second statistic.

*How it is matched.* Blurring each render down to one randomly drawn photo's reading leaves it at
the softer of two independent readings: softer as a set than the handheld photos, on the very
statistic matched. By rank it is blurred to the handheld photo of its own rank instead. The ranks
come from tabletop photos, so the comparison holds those out too (`fit`'s report ranks each half of
its tabletop photos on the other half). Every number below is within a fold -- the 8 renders drawn
from one half of the bank against the 8 handheld photos behind the other half, the two folds
averaged -- and since one halving of sixteen photos is largely luck, each row averages four
halvings (the report's and three random ones) of three render seeds each. The last row is the
handheld photos against themselves, 8 against 8 over 2,000 halvings: what sampling alone gives at
this size.

| detail criterion | AUROC gap | Wasserstein distance (handheld IQRs) | above the handheld's 90th percentile | below its 10th | mean gap over 26 statistics |
|---|---|---|---|---|---|
| `rank`, ranked on the other half of the tabletop photos (the report's way) | 0.15 | 0.47 | 13 % | 19 % | 0.206 |
| `rank`, ranked on its own half (in-sample) | 0.15 | 0.45 | 15 % | 24 % | 0.206 |
| `edge` (one drawn photo) | 0.27 | 0.58 | 12 % | 29 % | 0.217 |
| `band` (the /2 criterion) | 0.22 | 1.08 | 23 % | 43 % | 0.208 |
| no detail stage | 0.20 | 0.81 | 35 % | 14 % | 0.190 |
| handheld photos against themselves, 8 against 8 | | 0.43 | | | |

From run to run the AUROC gap moves by about 0.10 (by halving 0.04-0.26 for the report's ranking)
and the distance by 0.07-0.19; the mean gap over the 26 statistics by about 0.02. A single
8-against-8 halving of the handheld photos against themselves already reads an AUROC gap of 0.24
and a mean gap of 0.24 on average (two folds averaged, as in the rows, would read less), so on
AUROC gap the criteria cannot be told apart here. What these photos do support: by rank the
renders' vessel-edge sharpness is as close to the handheld photos' as two halves of the handheld
photos are to each other (0.47 handheld IQRs against 0.43); the drawn photo's reading, no detail
stage and the /2 criterion are 1.3x, 1.9x and 2.5x that floor, the last two mostly through a tail
(a third of the renders above the handheld's 90th percentile with no stage, four in ten below its
10th with the /2 criterion). Ranked on the other half or on its own, the rank criterion comes out
the same. (Earlier versions of this table pooled the two folds before comparing, so half of the
pairs set renders against the photos behind their own half of the bank, and they read 0.07 for
rank. `fit`'s report pooled them the same way, until the last pass.)

*How the render is read.* A third, smaller thing was wrong until the last pass. The bank's
reading of a handheld photo, and the report's reading of a finished render, take the flat
regions' fine-band noise out of the fine band; the detail stage read its render with the noise
left in. A tabletop photo's own noise put that reading about 3 % high, so the blur came a touch
early and the renders ended softer than the photos they were matched to. The stage now takes the
noise out at every rung of its blur ladder, as the other two readings do: the finished renders'
median goes from 0.510 to 0.519 where the handheld photos read 0.527, and in `fit`'s report over
five seeds the vessel-edge AUROC gap goes from 0.09 to 0.03 and the mean gap over the 26
statistics from 0.201 to 0.196 (lower on each seed). Against a fixed target (`detail_by: edge`) it
can only ask for less blur, the reading being lower at every rung; by rank the readings it ranks
against are re-read the same way, so a render noisier than most can drop in rank and get a lower
target, and the samples show less blur as a set: 92 % of the renders blurred where 94 % were, and
the finished median higher on each of five seeds. Two guards
came with it. A reading in which the noise taken out is more than half of the edges' fine band is
no reading, for the bank, the stage and the report alike: such a reading is the small difference
of two large numbers, it floored at 0 in the bank (the softest handheld photo there, so every
render ranked lowest was blurred to the end of the ladder), and in the stage it could rise with
blur, which then spent the whole 0.8 px on an ask of 1 %. On the samples that share is 0.05 for
handheld and tabletop photos (at most 0.19) and 0.12 for finished renders (at most 0.44), so the
guard changes nothing on them; the synthetic test photos at 384 px reach 0.87. And an image whose
reading some rung of the ladder raises by more than 1 % is left alone; one whose target no rung
reaches stops at the rung that reads lowest.

The ranks belong to the chain they were read on. `fit` reads two: the chain it fits, and the
whole-field one (`--phone-sim-field whole`), whose renders reach the detail stage sharper because
nothing is magnified (0.59 against 0.56) and which, ranked on the phone field's reading, would
leave the set sharper than the handheld photos (17 % above their 90th percentile; 12 % on a
reading of its own). A simulator on any other chain -- a stage dropped, another prefilter, a lower
strength -- still ranks against the fitted chain's reading: with the old prefilter that blurs 85 %
of the renders where a reading of its own blurs 35 %, and leaves a quarter of them below the
handheld's 10th percentile instead of a sixth. `phone_sim_effects.py` therefore re-reads the ranks
for each of its variants (`--cal-n` tabletop training photos) and adds `full_cal`, the fitted
chain ranked on those same photos, so a re-read row read against `full_cal` changes one thing and
not also the amount of blur.

*What stays open.* Two readings stay below the phone's, and any blur lowers them further: the
whole-photo edge reading (disc included) and Laplacian variance. Each was taken apart on the
samples, by intervention on a scratch copy of the simulator, and then re-derived independently,
with separate code and on render seeds the first pass had not used. Neither ends in a change to
the bloom or the grain; the second corrected the statistic itself and the detail stage's reading
(above).

*The disc's rim.* The bloom is the cause: switched off on the same draws, the whole-photo reading
of the bloomed renders rises from 0.44 to 0.49 (handheld 0.51) and nothing away from the disc
moves. But the rim it draws is not softer than the phone's, as the first reading of the statistic
had it. It is shorter. Along a ray, a blown-out handheld disc falls from its plateau to the retina over 22 px,
as a tabletop disc does before any bloom; a bloomed render's falls over 11 px, with the same
fine-band contrast and a quarter to a half more mid- and coarse-band contrast per unit of
amplitude. The statistic is fine over mid-band amplitude, so the excess lowers it. Behind that
is the taper that confines the bloom to 1.1 disc radii: the phone's glow reaches 1.5-2 radii
(luminance 0.66 at 1.0 radius, still 0.50 at 1.5 and 0.43 at 2, where a render is back at the
tabletop photo's own background by 1.1). A brightness-keyed push that reaches as far matches
every rim measure at once (the whole-photo reading 0.50-0.51, the fall 20-24 px), and makes a
third of planted dark lesions at 1.15-1.25 disc radii more than 1.1x more conspicuous, where the
present bloom does that to 1 % or none: the push label safety rules out. Everything inside 1.1
radii fails one of three conditions. A narrower or square-root taper raises the reading by
drawing a harder rim (the narrower one about twice as steep as the phone's) and raises lesion
conspicuity at the disc's margin (31-34 % of planted lesions at 1.05 radii against 23-24 %); a
wider taper or a steeper brightness weighting moves the rim's shape toward the phone's but
shrinks the bright disc and does not improve the table (mean gap unchanged to +0.03), and the
steeper weightings are less safe inside the disc. Clipping harder and swapping the order of
bloom and blur do nothing. So the bloom stays as it is, and `edge_with_disc` stays in the report as the
reading of what the confinement costs.

The same measurement showed something no test covers: inside its own zone the bloom, which lifts
bright pixels more than dark ones, already makes 24-33 % of planted dark lesions at 0.9-1.05 disc
radii more than 1.1x more conspicuous than on the tabletop photo (90th percentile 1.4x and up).
That is the committed /2 render's behaviour as well; it makes a lesion at the disc's margin easier
to see, it does not remove or invent one. A taper ending at 1.0 instead of 1.1 radii cuts it to
4 % at 1.05 radii, with a mean gap about 0.01 lower (one seed's spread), at the price of a steeper
rim and a smaller disc. Left alone; worth a decision once the box has said whether the simulator
arm is kept.

*Laplacian variance.* Part of this gap was the statistic. `check` read `style_transfer.sharpness`
(and so did the realism table's new row as this change first built it): the variance of a
zero-padded Laplacian over a FOV mask that runs up to the frame's edge. A FOV pixel on the frame's
first or last row or column reads about minus its own level there, hundreds of times an interior
pixel's square. Those pixels carried 70 % of a tabletop photo's reading (a Canon frame cuts the FOV
along its whole top and bottom rows), 13 % of a handheld photo's and 4 % of a render's; a black
margin added around a tabletop frame, which changes nothing in the photo, took the reading to
0.29x. Both now read `phone_sim.laplacian_var`, the frame edge counted as outside the FOV:

| Laplacian variance, x 1e-4, median | tabletop | handheld | new render (5 seeds) |
|---|---|---|---|
| frame border in (as read until now) | 4.26 | 3.65 | 2.13 |
| frame edge counted as outside | 1.46 | 2.86 | 2.03 |

So the box's "0.0004 on tabletop and handheld alike" was the frame on the tabletop side, and a
render reads above the tabletop photos, not below both cameras. Within folds the renders' gap to
the handheld photos on this statistic is 0.53 with the border in and 0.40 without (four halvings,
three seeds; 0.47 at the report's seed 0), while the tabletop's rises from 0.31 to 0.67, no longer
high for the wrong reason. Values of `check`'s `sharp` column in earlier reports are not comparable
with new ones (`fit`'s table had no Laplacian row before this change). (`fda_sharp` still matches
its blur on `sharpness`, border in; that baseline is left as it was run.)

What is left is at the edge of what sixteen photos show, and it is not missing sharpness. At vessel
walls the renders' fine-over-mid ratio equals the handheld photos' (0.43 and 0.42), and the grain
reaches the bank's level (1.04x) with the handheld's autocorrelation; forcing the number with more
or whiter grain breaks one of those two. What differs is amplitude: a render's vessel-wall
amplitude in luminance is 0.65-0.71x that of the handheld photo whose statistics it drew, lower in
95 % of pairs and at every band alike -- red matched, green 0.58x, blue about 0.5x -- part level
(at the vessel walls green sits at 0.80-0.86 of the drawn photo's and blue at 0.66-0.78, though the
centre-zone means the colour stage matches agree) and part relative contrast (about 0.7x in green
and blue), strongest at the centre of the field and at the strongest edges, so not one global
contrast factor. The detail stage's blur accounts for 0.2-0.35 of the 0.8-0.9 (x 1e-4) between the
medians. Scaling the structure's contrast by 1.2-1.4x closes the gap, and makes every lesion that
much more conspicuous than on the tabletop photo, so it cannot ship; a smooth per-channel level
change would be label-safe and was not tried, because whether the handheld's higher vessel
contrast belongs to the camera (tone curve, sharpening) or to an all-diabetic population cannot be
told on these photos. On the box: per-channel vessel-wall contrast and level over the full mBRSET
and BRSET training splits, by DR grade.

Two smaller findings from the same work, both left alone. The aperture is applied twice in a
render (at the field stage and at the end), so the FOV's edge rolls off as the aperture's profile
squared (radius 1 frame half-width and `rim_width` 0.0023, both fixed: `fit` measures neither):
over the three pixels where the circle ends (191 to 194 px from the centre at 384 px) luminance is
0.51 / 0.10 / 0.01 of the interior's, against the handheld's 0.68 / 0.20 / 0.02. Applied once in
effect the edge profile matches and the FOV area overshoots, because the fixed radius gives the
handheld's area only with the squaring; putting it right means measuring the handheld's edge radius
and width in `fit`, on more than sixteen photos. And the handheld photos are brighter where the
circle meets the bottom of the frame (0.31 against 0.14), which belongs to the light and rim stages
(tilt, blotch) and not to fine detail.

Over all 26 statistics the mean gap is lowest with no detail stage at all (0.190 against 0.206 by
rank, within folds; lower on each of the four halvings): the stage buys a closer match on
vessel-edge sharpness (0.47 handheld IQRs against 0.81 with no stage) and pays for it on the
whole-photo reading (AUROC gap 0.44 against 0.14 with no stage), on Laplacian
variance (0.40 against 0.24) and on the mid-band `detail` statistic. Neither open reading is a case
for sharpening the whole image, which rings microaneurysms. Whether the detail stage earns its
place is a question for the box: the `drop_detail` row of the effects table.

One change was tried and dropped: tightening the shadow allowance from +0.05 to +0.01 matches the
median render's shadowed share to the handheld's (2 % -> 0.4 %) but scales the tilt and the
blotches back with it, and the three statistics together moved away from the phone (summed
realism gap 0.88 -> 1.12, on the build it was tried on).

**The referees.** Phone-only training does worse on the handheld test than Canon + phone
(oracle specificity at 0.85 sensitivity 0.868 against 0.889, AUROC 0.923 against 0.935, five
seeds): the tabletop photos teach something the 3,612 handheld training photos alone do not.
That gives two tests of the simulator that the Canon-only checkpoints cannot give, because both
use models that know what a real handheld photo looks like, labels included.

1. *No training* (`phone_sim_effects.py`, the phone-only and mixed checkpoints as arms, read as
   trained at their own handheld-validation threshold). For the phone-only model the unsimulated
   tabletop photos are another camera's: a faithful simulator brings them to the camera it knows,
   so its AUROC on the re-rendered rows should be at or above its AUROC on the same photos
   unsimulated. For the mixed model both cameras are home, so what it loses on the re-rendered
   rows beyond its own tabletop-to-handheld difference is evidence the simulator destroyed. The
   mixed model's camera probe says how handheld the renders look to a trunk trained on both
   cameras' labels (the phone-only model's trunk never saw a tabletop photo: a weaker reading).
   `--sets render` puts the old and the new render side by side on one bank, same draws; the
   summary names the parameters behind each of those rows. A phone-only checkpoint is scored on
   the tabletop photos of the arms beside it (the log says which; arms that read different
   cameras are refused until `--source-camera` names one, and `--source-camera` is refused beside
   an arm trained on every camera, whose split it would redraw). For an arm trained with a
   simulator the summary says whether `--profile` is the file it was trained with.
2. *Training* (`train_phone_ceiling.py --mix-phone-sim`, model `mixed_sim`; `MODES=mixed_sim` in
   `run_phone_ceiling.sh`): the mixed run with every tabletop photo re-rendered as a handheld one.
   On the same phone test rows as that seed's `mixed` and `phone` runs: at or above `mixed`, the
   simulated photo is at least as good a partner for real handheld photos as the tabletop photo
   itself; between `phone` and `mixed`, it keeps part of what the tabletop photos teach; at
   `phone` or below, it teaches nothing the handheld photos lacked. This model uses handheld
   labels, so like `phone` and `mixed` it is a reference line, never a candidate to ship.

**Next run (lab box).** The /3 fit first (no training; nothing trained so far changes), then the
referee table on it (no training, minutes per seed).

```bash
cd ~/Oculomics && git pull
export B=<BRSET root> M=<mBRSET root>
CK=ck_phone_sim_v3 STAGES=fit bash run_phone_sim.sh 0
# paste ck_phone_sim_v3/fit_report.txt
CKS=(); for s in 0 1 2 3 4; do CKS+=(canon_only=ck_rr_canon/seed$s.pt phone=ck_phone_ceiling/seed$s.pt mixed=ck_phone_mixed/seed$s.pt); done
.venv/bin/python phone_sim_effects.py --profile ck_phone_sim_v3/profile.json --source-root $B --target-root $M \
    --sets render field drop --ckpt "${CKS[@]}" --num-workers 5 --out ck_phone_sim_v3/effects_referees
# paste ck_phone_sim_v3/effects_referees/effects_summary.txt
```

On the /3 profile `full` is the new render with its own detail criterion and `render_v2` the old
render on the same bank and draws. Read, in REFEREES' VERDICT and the per-arm tables: (a)
`render_v2` against `tabletop` on the phone-only model -- above, the old simulator already helps a
handheld model read tabletop photos; below, it removes more than the camera difference costs; (b)
`full` against `render_v2` on every arm -- the new render is the better simulator if the referees'
AUROC rises and the Canon-only model's rows move toward its `REAL handheld` row (AUROC 0.920,
sensitivity 0.76 on seed 0) rather than past it. `fill_0` and `prefilter_gauss` take back one option
each, ranked on a reading of their own chain (read them against `full_cal`); `detail_by_band` and
`detail_by_edge` are the other criteria; `drop_detail` says whether the detail stage earns its place.
If (b) holds, train the /3 arm (`CK=ck_phone_sim_v3 ARM_OUT=exp_rr_phonesim_v3
ARM_CK=ck_rr_phonesim_v3 PART=val bash run_phone_sim.sh 0`, which reuses the fit, then the other
seeds), and `MODES=mixed_sim PROFILE=ck_phone_sim_v3/profile.json bash run_phone_ceiling.sh 0` for
the training test. If the referees do no better on the new render, the `drop_*` rows already in this table, and the
`only_*` rows of a further run with `--sets only`, say which stage a handheld-trained model objects
to.

The same table on the box's /2 profile needs no fit, but there every render row keeps the band
criterion, whose blur reacts to what reaches it (a render that arrives sharper or less magnified is
blurred more): `render_v3` there need not be sharper than `full`, so it cannot decide the refit. On
such a bank each render row has a `*_no_detail` twin beside `drop_detail`, which read the field and
the resampling apart from that blur.

The stored-reference test of the /2 render allows another machine's rounding (under 2e-3 anywhere,
under 2 % of pixels at 1e-4: one photo whose blur is mixed between two rungs answers a rounding
difference with a few 1e-4 on a few dozen pixels). A failure with every photo off is a real change;
the stored file is only ever regenerated from commit 45d8b37.

**Checked.** The whole change was reviewed three times and every confirmed finding fixed (the last
pass: the report's pooled folds, readings that are mostly noise, a blur ladder that rises, a
half-finished profile left under the final name, `--source-camera` beside an every-camera arm, and
tests that passed by slack). On the final code the affected test files pass (116 tests, one skipped), a /2 profile renders on the samples exactly what commit 45d8b37 rendered, and 101 mistakes planted one at a time in a copy of the code are each caught by the tests.

### 10.14 Render /3 on the box: the referees, the /3 arm and mixed_sim (24-27 November; five seeds)

**In short.** Neither use of the /3 simulator moves the phone result beyond seed-to-seed noise.
A Canon-trained model given /3-rendered photos ranks real phone photos as it did without them
(AUROC -0.004 trained, -0.002 calibrated) and fails the bar set for it (oracle specificity 0.764
trained and 0.767 calibrated, against >= 0.825). Real phone photos trained beside /3-rendered Canon
photos (`mixed_sim`) do as well as beside the real Canon photos (`mixed`) and no better (AUROC
+0.007, oracle specificity +0.009; per patient, specificity 0.751 against 0.772). Seed 0 had read
otherwise for both, in opposite directions: it was not representative.

**The gate.** `fit` on the box (the 2,000-photo handheld bank): the renders zoom 1.184 at the
median against the fitted angular scale 1.180, and the within-fold mean realism gap over the 26
statistics is 0.157 (tabletop photos 0.574). The detail stage blurs 30 % of the renders (edge
sharpness 0.523 at the stage against the handheld photos' 0.530). Then the referee table (no
training; five seeds; validation split; AUROC on referable DR; in brackets the difference from the
same photos unsimulated, paired per seed, and the seeds above them):

| model | real handheld | tabletop | `full` (/3) | `render_v2` (/2, same bank and draws) | `drop_detail` | `drop_noise` | `fill_0` |
|---|---|---|---|---|---|---|---|
| phone-only (referee) | 0.938 | 0.868 | 0.876 (+0.008; 4/5) | 0.839 (-0.029; 0/5) | 0.876 | 0.890 (+0.022; 5/5) | 0.852 |
| mixed (referee) | 0.941 | 0.972 | 0.953 (-0.019) | 0.923 (-0.049) | 0.953 | 0.965 (-0.008) | 0.936 |
| Canon-only | 0.905 | 0.972 | 0.952 | 0.926 | 0.952 | 0.961 | 0.933 |

The new render beat the old one on both referees, and on the Canon-only model it lands between
the unsimulated photos and the real handheld ones, not past the real ones (0.952; the old render's
0.926 is nearer the real 0.905, but the mixed referee reads that extra loss as signal destroyed: it
costs that model 0.049 against its own 0.031 camera difference). So rule (b) of §10.13 held and the
/3 arm and `mixed_sim` were trained. Two side readings: the detail stage does nothing measurable on real data
(`drop_detail` reads as `full` on every model), and the grain is the stage the referees object to
most (dropping it is the best single drop on both). Most of the new render's gain comes from `fill`
(`fill_0` costs the phone-only referee 0.024).

**How the runs were made.** As Slurm jobs on the TReNDS cluster (partition `qTRDGPUH`, one GPU per
job) at commit 1a3765b, with the commands of §10.13: per seed `CK=ck_phone_sim_v3
ARM_OUT=exp_rr_phonesim_v3 ARM_CK=ck_rr_phonesim_v3 PART=val STAGES="check train" bash
run_phone_sim.sh <seed>` and `MODES=mixed_sim PROFILE=ck_phone_sim_v3/profile.json bash
run_phone_ceiling.sh <seed>`; once all five seeds had finished, `STAGES="score patient"` on the arm
and `train_phone_ceiling.py --summarize exp_phone_mixed_sim --versus exp_phone_mixed
exp_phone_ceiling`. Seed 0 ran first, on 8 CPUs with 5 loader workers (arm 1 h 49 min, `mixed_sim`
49 min); seeds 1-4 ran two at a time on 12 CPUs with 10 workers (arm 48-54 min, `mixed_sim` 29-48
min). The worker count changes the augmentation's random streams, not the batch order. The models
these are paired with -- Canon-only (`ck_rr_canon`), phone-only (`exp_phone_ceiling`) and mixed
(`exp_phone_mixed`) -- were trained in October on the lab box's dev node; training is fp16 with TF32
off on every GPU, so the change of GPU adds nothing beyond ordinary run-to-run nondeterminism. The
summaries behind the tables are kept beside the code: `exp_phone_sim/score_ck_rr_phonesim_v3_val/
score_summary.txt`, `exp_phone_sim/patient_ck_rr_phonesim_v3_val/patient_rule_summary.txt`,
`exp_phone_mixed_sim/summary.txt` and `ck_phone_sim_v3/effects_referees/effects_summary.txt`.

**Table 1. The /3 arm against Canon-only** (Canon CR photos, each training draw re-rendered by
phone_sim/3 with probability 0.5, strength 1.0, phone field, against the same training without it;
referable DR; validation split: 486 graded handheld photos, 101 referable, from 129 patients, 36
referable; 1,070 Canon photos, 73 referable). The phone rows are out of sample. The Canon rows are
the split that chose each arm's epoch and threshold, so they are optimistic. Mean over five seeds
(range); the difference is paired by seed on the same rows; oracle specificity is the specificity
where the split's own ROC crosses sensitivity 0.85.

| | Canon-only | /3 arm | /3 arm minus Canon-only (range) | seeds better |
|---|---|---|---|---|
| Phone AUROC, trained | 0.913 (0.905-0.931) | 0.909 (0.901-0.914) | -0.004 (-0.030 to +0.008) | 3/5 |
| Phone AUROC, calibrated | 0.895 (0.885-0.920) | 0.893 (0.879-0.903) | -0.002 (-0.027 to +0.015) | 3/5 |
| Phone oracle specificity, trained | 0.791 (0.730-0.857) | 0.764 (0.727-0.784) | -0.028 (-0.130 to +0.052) | 2/5 |
| Phone oracle specificity, calibrated | 0.740 (0.686-0.860) | 0.767 (0.683-0.842) | +0.027 (-0.125 to +0.156) | 3/5 |
| Seeds at the bar (oracle specificity >= 0.825), trained / calibrated | 2/5 / 1/5 | 0/5 / 1/5 | | |
| Phone photos at the shipped threshold, trained: sensitivity / specificity | 0.794 / 0.887 | 0.794 / 0.838 | 0.000 / -0.049 | |
| Phone photos at the shipped threshold, calibrated: sensitivity / specificity | 0.550 / 0.986 | 0.590 / 0.978 | +0.040 / -0.008 | |
| Phone patients, shipped rule, trained: sensitivity / specificity | 0.839 / 0.729 | 0.828 / 0.626 | -0.011 / -0.103 | |
| Phone patients, shipped rule, calibrated: sensitivity / specificity | 0.600 / 0.966 | 0.622 / 0.942 | +0.022 / -0.024 | |
| Seeds meeting both IDx-DR targets on phone patients (any rule) | 1/5 (seed 3, trained, `any_patient`) | 0/5 | | |
| Five-seed ensemble, phone oracle specificity, trained / calibrated | 0.834 / 0.810 | 0.784 / 0.839 | -0.049 / +0.029 | |
| Canon AUROC, calibrated (in-sample) | 0.972 | 0.971 | -0.001 (-0.007 to +0.007) | 2/5 |
| Canon oracle specificity, trained (in-sample) | 0.961 | 0.948 | -0.013 (-0.022 to -0.002) | 0/5 |

**Table 2. mixed_sim against mixed and phone-only** (real phone photos trained with every Canon CR
photo re-rendered by phone_sim/3, phone share of draws 0.5, against the same training with the
Canon photos as they are (`mixed`) and with phone photos alone; phone test split, the same rows for
every model of a seed: 972 graded photos, 152 referable, from 258 patients, 55 referable). All
three use phone labels: reference lines, not candidates to ship. Mean over five seeds (range);
differences paired by seed.

| | phone-only | mixed | mixed_sim | mixed_sim minus mixed (seeds better) | mixed_sim minus phone-only (seeds better) |
|---|---|---|---|---|---|
| Referable DR AUROC | 0.923 (0.915-0.928) | 0.935 (0.916-0.944) | 0.942 (0.937-0.945) | +0.007 (4/5) | +0.019 (5/5) |
| Referable DR, per-patient AUROC | 0.913 (0.903-0.929) | 0.922 (0.906-0.935) | 0.931 (0.923-0.938) | +0.009 (3/5) | +0.017 (4/5) |
| Referable DR oracle specificity | 0.868 (0.823-0.889) | 0.889 (0.840-0.933) | 0.899 (0.887-0.905) | +0.009 (3/5) | +0.031 (5/5) |
| Edema AUROC | 0.953 | 0.963 | 0.963 | -0.001 (2/5) | +0.010 (5/5) |
| Edema oracle specificity | 0.914 | 0.921 | 0.929 | +0.008 (3/5) | +0.015 (4/5) |
| Patients at the shipped threshold: sensitivity | 0.898 (0.873-0.945) | 0.887 (0.855-0.909) | 0.895 (0.855-0.927) | +0.007 | -0.004 |
| Patients at the shipped threshold: specificity | 0.722 (0.639-0.767) | 0.772 (0.743-0.812) | 0.751 (0.693-0.851) | -0.021 | +0.030 |
| Seeds meeting both IDx-DR targets | 0/5 | 0/5 | 1/5 (seed 0) | | |

On the Canon test photos `mixed_sim` reads AUROC 0.971 against the Canon-only model's 0.977
(-0.006, 95 % CI -0.018 to +0.006, patient bootstrap per seed): every Canon photo it trained on was
re-rendered.

**Table 3. Per seed** (oracle specificity on referable DR, and the per-patient counts at the shipped
threshold). The arm's columns are the validation split's phone photos and the other columns the
phone test split, so the two halves of the table are not comparable with each other.

| seed | Canon-only, trained / calibrated | /3 arm, trained / calibrated | phone-only | mixed | mixed_sim | mixed, patients TP / FN / FP / TN | mixed_sim, patients TP / FN / FP / TN |
|---|---|---|---|---|---|---|---|
| 0 | 0.857 / 0.860 | 0.727 / 0.735 | 0.885 | 0.859 | 0.902 | 49 / 6 / 52 / 150 | 47 / 8 / 30 / 172 (meets both) |
| 1 | 0.782 / 0.712 | 0.779 / 0.797 | 0.823 | 0.923 | 0.905 | 49 / 6 / 43 / 159 | 51 / 4 / 58 / 144 |
| 2 | 0.751 / 0.688 | 0.784 / 0.683 | 0.884 | 0.891 | 0.898 | 49 / 6 / 46 / 156 | 49 / 6 / 43 / 159 |
| 3 | 0.730 / 0.753 | 0.782 / 0.777 | 0.889 | 0.933 | 0.901 | 50 / 5 / 51 / 151 | 49 / 6 / 58 / 144 |
| 4 | 0.836 / 0.686 | 0.745 / 0.842 | 0.856 | 0.840 | 0.887 | 47 / 8 / 38 / 164 | 50 / 5 / 62 / 140 |

**What it means.**

*The /3 arm.* Seed 0 paired weak phone readings for the arm (0.727 trained, its lowest of five;
0.735 calibrated) with Canon-only's two strongest of the ten (0.857 and 0.860), and its loss of
0.13 in oracle specificity was mostly that. Over five seeds the arm ranks real phone photos as Canon-only does: both paired
AUROC ranges straddle zero, and the oracle-specificity differences go either way by up to 0.16. It
fails the bar it was set (mean 0.764 trained and 0.767 calibrated; one reading of ten above 0.825).
What it does change is where a threshold fixed on Canon photos lands on phone photos: it flags more
of them (specificity -0.049 at the shipped threshold, trained) and, per patient, refers more phone
patients for no gain in sensitivity (specificity 0.626 against 0.729). It also costs a little on
Canon (trained oracle specificity -0.013, lower on all five seeds, in-sample). This is the 17
November effects result again, now over five seeds: the arm learns the simulated shift without
gaining on the real one. The referees say /3 is closer to the phone than /2 was. It is still not
the shift real phone photos carry, as seen by a model that has never been trained on one.

*mixed_sim.* By the reading set in §10.13 -- at or above `mixed`, a simulated photo is at least as
good a partner for real phone photos as the Canon photo itself -- it is that, and only that: within
seed noise of `mixed` on every phone metric, ahead of phone-only on every seed as `mixed` already
was, and no different per patient. One seed of five meets both targets, seed 0, by one patient (47
of 55 caught; 46 would fail). Re-rendering the Canon photos keeps what they teach a phone-trained
model and adds nothing to it. One thing to watch, not a result at five seeds: its spread from seed
to seed is narrower than `mixed`'s (oracle specificity SD 0.007 against 0.040; AUROC SD 0.004
against 0.011).

*Where this leaves the simulator.* It does not make a Canon-trained model phone-ready, and beside
real phone photos it adds nothing measurable. The /3 arm is not kept as a candidate. If the
simulator is taken further, the box's one lead is the grain: dropping it is
the best single change on both referees (AUROC +0.014 phone-only, +0.012 mixed), and an arm without
it costs about an hour per seed.

### 10.15 The per-patient cutoff (built 28 November; not yet run on the box)

**In short.** The models trained on phone photos rank them well enough for the IDx-DR targets
(oracle specificity 0.868-0.899 at sensitivity 0.85, image level, five seeds, §10.14), but per
patient, at the cutoff in use, they refer too many healthy patients (specificity 0.722-0.772) and
catch more referable ones than the target asks for (sensitivity 0.887-0.898). The cutoff was set on
single photos; the referral is decided on patients. `patient_cutoff.py` sets it on patients
instead, from the saved checkpoints: no retraining, no new split, no photo or patient left out.

**What goes wrong.** A patient brings four photos, two per eye, and is referred if any gradable
photo reaches the cutoff. The cutoff in use is the highest at which 85 % of the validation split's
referable *photos* reach it. A healthy patient therefore gets four chances to be flagged, and a
referable one four chances to be caught. Four photos that varied independently would turn a
per-photo specificity of 0.89 into 0.89^4 = 0.63 per patient; a patient's photos rise and fall
together, so the real loss is smaller (0.72-0.77), but it is the gap between the ranking and the
referral. The same four chances push sensitivity above the target, so the specificity is spent on
sensitivity nobody asked for. The validation split shows the overshoot already; no test label is
needed to see it.

**The fix.** The decision stays the same: refer if any gradable photo reaches the cutoff, which is
the same as asking whether the patient's highest gradable photo does. Only the cutoff's placement
changes. It is set on the validation split's 130 patients (36 referable) so that, on average, 85 %
of *new* referable patients reach it: the Weibull plotting position, the (1 - 0.85)(n + 1)-th
lowest referable patient score, interpolated. (The plain "highest cutoff these patients pass" rule,
the one the photo cutoff uses, misses the target by about (1 - 0.85)/n on new patients, a point of
sensitivity at n = 36.) Nothing is given up for it:

- every gradable photo still counts, and any one of them can trigger a referral;
- no training photo is taken away: the validation split is the one that already chose each model's
  epoch and set the photo cutoff;
- the cutoff rests on about as much information as before: the 101 referable validation photos
  come from 36 referable patients, and a patient's photos move together.

The checkpoints of future `train_phone_ceiling.py` runs store both cutoffs (`thresholds["trained"]`,
the photo cutoff, and `thresholds["patient"]`). Their `referral.csv` carries a `cutoff` column
(`photo` / `patient`), and the validation photos' scores are saved (`predictions_val_<model>.csv`),
so either cutoff can be re-set later without a GPU.

**Also reported, secondary.** `patient_eye_mean`: each eye's photos averaged, the worse eye, cutoff
placed the same way. Of the 299 referable mBRSET patients, 49 show it in one photo only, which an
average dilutes. `patient_crossfit`: the primary rule with every labelled phone patient informing
the cutoff. The test patients are split into 5 folds (stratified by truth, 20 random assignments,
averaged), and each fold is judged by a cutoff set on the validation patients plus the other four
folds, so no patient is judged by a cutoff its own label helped set. `patient_at_0.875` and
`patient_at_0.9`: the primary rule placed at a higher validation sensitivity, which shows what a
safety margin costs. `oracle_spec`: specificity where the test patients' own ROC crosses 0.85, the
best any cutoff could do on them (it reads their labels, so it is a ceiling, not a device). Phone
labels set every one of these cutoffs, as they set the photo cutoff and trained the models: these
are the camera ladder's reference lines, not the label-free RetinaReach device, whose patient
cutoffs `patient_rule.py` re-sets on tabletop patients (§10.12).

**The reading, fixed before the box run.** Primary: `patient` against `photo`, paired by seed, on
the phone test split (258 patients, 55 referable), for phone-only, mixed and mixed_sim. The fix works
if mean per-patient specificity rises toward that model's `oracle_spec` while mean sensitivity stays
within sampling noise of 0.85. Each referable test patient is 1.8 points of sensitivity, and the
validation patients that set the cutoff move it about as much again, so near the line the per-seed
count of seeds meeting both targets is close to a coin toss: it is reported, not judged.
`patient_crossfit` is the estimate for a cutoff set on all 388 labelled held-out patients. A
secondary rule does not replace the primary after the box run.

**What to expect (simulation, not data).** Patients in mBRSET's layout (four photos, two per eye;
referable in all four photos, one eye, one photo or three, in roughly the real table's proportions; a
shared patient effect), tuned so the photo cutoff gives the phone models' per-patient 0.88 / 0.75. Its
photo ranking is a little weaker than the real models' (image oracle specificity 0.85 against
0.87-0.90). Real split sizes, 300 draws of new patients. The SDs are from draw to draw of the
patients: the five real seeds share one split, so they will spread less.

| rule | sensitivity (SD) | specificity (SD) | P(sensitivity >= 0.85) |
|---|---|---|---|
| `photo` (the cutoff in use) | 0.878 (0.064) | 0.756 (0.111) | 0.70 |
| `patient` (primary) | 0.850 (0.078) | 0.805 (0.106) | 0.54 |
| `patient_eye_mean` | 0.853 (0.075) | 0.782 (0.107) | 0.56 |
| `patient_crossfit` | 0.850 (0.033) | 0.821 (0.068) | 0.51 |
| `patient_at_0.875` | 0.876 (0.070) | 0.758 (0.119) | 0.69 |
| `patient_at_0.9` | 0.902 (0.059) | 0.691 (0.137) | 0.82 |
| ceiling (`oracle_spec`, highest photo) | 0.85 | 0.821 | |

In the simulation, the patient cutoff takes specificity from 0.756 to 0.805 with sensitivity on
target, which is 0.049 of the 0.065 between the cutoff in use and the ceiling. Cross-fitting
recovers the rest and halves the spread. Averaging an eye's photos costs 0.02 there (the single-photo
patients). A sensitivity margin is expensive: 2.5 points cost 0.05 of specificity. What the real
models gain depends on their per-patient ceiling, which only the box run can show.

**How to run it (box, from `~/Oculomics`, about 15 minutes on one GPU).** Copy `patient_cutoff.py` to
`~/oc_cutoff/` on the cluster. Outside the repo, it can't block a later `git pull`. Then submit
from the login node:

    SB="-J oc_cutoff -t 2:00:00" bash slurm/submit.sh gpu env PYTHONPATH=$HOME/Oculomics \
        .venv/bin/python $HOME/oc_cutoff/patient_cutoff.py \
        --runs exp_phone_ceiling exp_phone_mixed exp_phone_mixed_sim --out exp_patient_cutoff --num-workers 6

Outputs, in `exp_patient_cutoff/`: `cutoff_summary.txt` (the tables), `cutoff.csv`, `predictions.csv`
(every validation and test photo's score, so the rules re-run without a GPU through
`--from-predictions`) and `checks.csv`. The checks re-score the test photos against the scores each
run saved, recompute the stored photo cutoff from the re-scored validation photos, and compare the
`photo` rule's patient counts with each run's own `referral.csv`. The counts must match in every
run. Scores may differ by about 1e-4 when the cluster's GPU is not the one a run trained on, but
a difference that changes a patient's photo-rule decision shows up in the counts. If the counts
don't match, the numbers are not read.
