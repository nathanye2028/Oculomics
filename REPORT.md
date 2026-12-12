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

### 10.15 The per-patient cutoff (built and run on the box 28 November; five seeds)

**In short.** The models trained on phone photos rank them well enough for the IDx-DR targets
(oracle specificity 0.868-0.899 at sensitivity 0.85, image level, five seeds, §10.14), but per
patient, at the cutoff in use, they refer too many healthy patients (specificity 0.722-0.772) and
catch more referable ones than the target asks for (sensitivity 0.887-0.898). The cutoff was set on
single photos; the referral is decided on patients. `patient_cutoff.py` sets it on patients
instead, from the saved checkpoints: no retraining, no new split, no photo or patient left out.
On the box (five seeds of each model) per-patient specificity rose on all 15 models: phone-only
0.722 -> 0.819, mixed 0.772 -> 0.891, mixed_sim 0.751 -> 0.873, each at or near its own per-patient
ceiling. Overall per-patient accuracy rose 6-8 points and unnecessary referrals fell by 76-95 per
1,000 patients screened. Sensitivity came down from its overshoot to 0.829-0.836, 1-2 points under
the 0.85 target (about one referable test patient of 55), so seeds meeting both targets went from
0/5, 0/5 and 1/5 to 1/5, 2/5 and 3/5.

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

**Results (box, 28 November).** The checks passed before any number was read. All 15 runs
re-scored the same test photos their runs saved (15,480 photos, largest score difference 3.5e-6).
The stored photo cutoffs were recomputed from the re-scored validation photos (largest difference
1.0e-6). The `photo` rule's patient counts equal each run's own `referral.csv` in 15/15 runs, so the
`photo` rows below are §10.14's per-patient numbers exactly. Phone test split: 258 patients (257
scored, one retake), 55 referable; mean over five seeds; accuracy = share of scored patients
classified correctly; per 1,000 = per 1,000 patients screened:

| model | cutoff | sensitivity | specificity | seeds meeting both | referred | missed per 1,000 | unnecessary per 1,000 | accuracy | ceiling (`oracle_spec`) |
|---|---|---|---|---|---|---|---|---|---|
| phone-only | `photo` (in use) | 0.898 | 0.722 | 0/5 | 0.411 | 21.7 | 217.8 | 0.760 | |
| | `patient` | 0.836 | 0.819 | 1/5 | 0.321 | 34.9 | 141.9 | 0.823 | 0.832 |
| mixed | `photo` (in use) | 0.887 | 0.772 | 0/5 | 0.369 | 24.0 | 178.3 | 0.797 | |
| | `patient` | 0.829 | 0.891 | 2/5 | 0.263 | 36.4 | 85.3 | 0.878 | 0.874 |
| mixed_sim | `photo` (in use) | 0.895 | 0.751 | 1/5 | 0.387 | 22.5 | 194.6 | 0.782 | |
| | `patient` | 0.836 | 0.873 | 3/5 | 0.279 | 34.9 | 99.2 | 0.865 | 0.875 |

Paired by seed, `patient` minus `photo`: specificity +0.097 for phone-only (range +0.059 to +0.163),
+0.119 for mixed (+0.050 to +0.153) and +0.122 for mixed_sim (+0.030 to +0.193), higher on 15 of 15
models. Sensitivity moved -0.062, -0.058 and -0.058. Per seed, patients TP / FN / FP / TN, `photo` ->
`patient`:

| seed | phone-only | mixed | mixed_sim |
|---|---|---|---|
| 0 | 49/6/47/155 -> 41/14/24/178 | 49/6/52/150 -> 47/8/28/174 (meets both) | 47/8/30/172 -> 47/8/24/178 (meets both) |
| 1 | 49/6/56/146 -> 49/6/41/161 | 49/6/43/159 -> 45/10/17/185 | 51/4/58/144 -> 45/10/21/181 |
| 2 | 49/6/58/144 -> 46/9/46/156 | 49/6/46/156 -> 43/12/17/185 | 49/6/43/159 -> 47/8/35/167 (meets both) |
| 3 | 52/3/73/129 -> 47/8/40/162 | 50/5/51/151 -> 46/9/20/182 | 49/6/58/144 -> 44/11/25/177 |
| 4 | 48/7/47/155 -> 47/8/32/170 (meets both) | 47/8/38/164 -> 47/8/28/174 (meets both) | 50/5/62/140 -> 47/8/23/179 (meets both) |

Secondary rows, mean over five seeds (sensitivity / specificity, seeds meeting both):

| rule | phone-only | mixed | mixed_sim |
|---|---|---|---|
| `patient_eye_mean` | 0.840 / 0.814, 0/5 | 0.851 / 0.880, 4/5 | 0.836 / 0.889, 3/5 |
| `patient_crossfit` | 0.845 / 0.816, 1/5 | 0.838 / 0.881, 1/5 | 0.846 / 0.866, 2/5 |
| `patient_at_0.875` | 0.873 / 0.750, 0/5 | 0.847 / 0.859, 3/5 | 0.869 / 0.836, 3/5 |
| `patient_at_0.9` | 0.898 / 0.704, 0/5 | 0.891 / 0.785, 1/5 | 0.902 / 0.765, 1/5 |

**What it means.** By the reading fixed beforehand, the fix works:

- *Specificity.* It rose on every model, to the model's own per-patient ceiling: phone-only 0.819
  against 0.832, mixed_sim 0.873 against 0.875. Mixed's 0.891 is above its 0.874 because it sits at
  a lower sensitivity, 0.829.
- *Sensitivity.* It stayed within sampling noise of the target, 1.4-2.1 points under it. On the
  validation patients that set the cutoff it was 0.861 for every model (31 of 36). The test
  patients are a little harder for all three models, but they are the same 55 patients for every
  seed and model: one draw, not fifteen confirmations.

The photo cutoff was costing the phone-trained models 0.10-0.12 of per-patient specificity. Set per
patient, mixed and mixed_sim refer at about 0.83-0.84 sensitivity and 0.87-0.89 specificity. That is
about one referable patient short of the IDx-DR box on average, and the misses that remain are on
sensitivity: mixed seeds 1-3 caught 45, 43 and 46 of 55, where 47 is needed, at specificity
0.90-0.92. Phone-only's ceiling of 0.832 leaves it almost no room whatever the cutoff. The per-patient
ceilings are 0.015-0.036 below the image-level ones (0.868 / 0.889 / 0.899), as expected: each
referable patient counts once, including the ones that show disease in a single photo, and a
healthy patient must keep all four photos under the cutoff.

The secondary rows are leads, not results, because the test split has now been read:

- Averaging each eye's photos does as well as the highest photo on mixed_sim, and on mixed it has
  the higher ceiling (0.893 against 0.874; 4/5 seeds meet both). It is worth fixing as the primary
  rule before the next test that has not been looked at.
- A 2.5-point margin lifts mixed_sim's mean sensitivity above the target (0.869, at specificity
  0.836) for 0.037 of specificity, but costs phone-only 0.069.
- The cross-fitted cutoff brings sensitivity closer to the target (0.838-0.846) for about the same
  specificity. More labelled calibration patients, not a margin, is the cheap way to the last point
  of sensitivity.

**What was expected (simulation, written before the run).** Patients in mBRSET's layout (four photos, two per eye;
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
models gain depends on their per-patient ceiling, which only the box run can show. The run (above)
matched the shape: specificity gained more than in the simulation (+0.10 to +0.12 against +0.049),
because the real models' per-patient ceilings are higher (0.83-0.88 against 0.82). Sensitivity landed
at 0.83-0.84, inside the simulated spread around 0.85.

**How it was run (box, from `~/Oculomics`, job 5110923, 2 min 46 s on one `qTRDGPUH` GPU).**
`patient_cutoff.py` was copied to `~/oc_cutoff/` on the cluster (checksum checked). Outside the repo,
it can't block a later `git pull`. The modules it imports were byte-identical to these at 1a3765b.
It was submitted from the login node:

    SB="-J oc_cutoff -t 2:00:00" bash slurm/submit.sh gpu env PYTHONPATH=$HOME/Oculomics \
        .venv/bin/python $HOME/oc_cutoff/patient_cutoff.py \
        --runs exp_phone_ceiling exp_phone_mixed exp_phone_mixed_sim --out exp_patient_cutoff --num-workers 6

Outputs, in `exp_patient_cutoff/`: `cutoff_summary.txt` (the tables), `cutoff.csv`, `predictions.csv`
(every validation and test photo's score, so the rules re-run without a GPU through
`--from-predictions`) and `checks.csv`. The checks re-score the test photos against the scores each
run saved, recompute the stored photo cutoff from the re-scored validation photos, and compare the
`photo` rule's patient counts with each run's own `referral.csv`. The counts had to match in every
run before any number was read; they did. The three aggregate files (`cutoff_summary.txt`,
`cutoff.csv`, `checks.csv`) are kept beside the code. `predictions.csv` holds one row per photo,
with patient IDs and grades, so it stays on the lab box.

### 10.16 Where the remaining accuracy goes, and the pre-registered next test (29 November; lockbox run 30 November: pass)

**In short.** With the cutoff set per patient (§10.15), every mixed and mixed_sim model already
ranks phone patients well enough to meet both IDx-DR targets: at sensitivity 0.85 its own test ROC
gives specificity 0.842-0.926 (eye-averaged photos, ten models). Two things still stand between the
models and a reliable pass. First, the cutoff is placed on only 36 referable validation patients,
so where it lands moves new-patient sensitivity by about 6 points either way. Second, the ROC falls
steeply above 0.85: about one referable patient in nine has moderate NPDR seen in a single photo
and scores like a healthy patient, so buying a safety margin costs 12-17 points of specificity. The
fix for the first is a calibration target with headroom; that headroom has to come from the model,
on exactly those patients. The eye-averaged rule (`patient_eye_mean`) is fixed below as the primary
for a new phone test, built from patients no rule has been judged on.

**The old test split is development data now.** It has been read twice (§10.14, §10.15) and chose
`patient_eye_mean`, so it cannot also test it. Everything in the diagnostics below was measured on
it and the validation split; they are leads, not results. They come from
`exp_patient_cutoff/predictions.csv` (the 28 November re-scoring; every validation and test photo
of the 15 models) joined to the mBRSET label table.

**Where it goes.**

- *The cutoff's placement, not the ranking, decides most seeds.* The eye-mean cutoff gave
  validation sensitivity 0.861 on every model; on the test split it gave 0.745-0.891 (0.800-0.873
  on mixed and mixed_sim). With 36
  referable validation patients the cutoff's position alone moves new-patient sensitivity with
  SD 0.057 (simulated; 91 patients would give 0.037, 300 give 0.021), and the 55 referable test
  patients add SD 0.048 of their own. A recipe whose true sensitivity is exactly 0.85 shows at least
  0.85 on such a test about half the time.
- *Above 0.85 the ROC is a cliff.* Eye-mean, mean of five seeds, specificity at sensitivity 0.85 /
  0.875 / 0.90 / 0.925 on the test split: phone-only 0.831 / 0.763 / 0.706 / 0.660, mixed 0.893 /
  0.755 / 0.722 / 0.598, mixed_sim 0.877 / 0.831 / 0.752 / 0.715 (validation split: 0.862-0.901 at
  0.85, 0.735-0.804 at 0.90). §10.15's margin rows showed the same from the other side.
- *The misses are one kind of patient.* Mixed, eye-mean, five seeds pooled: all 41 missed referable
  patients (11 distinct) have moderate NPDR (ICDR 2) without macular edema, and 61 % show it in one
  photo only, against 17 % of the patients caught. Six are missed by four or five seeds of five,
  with scores of 0.07-0.28 against cutoffs near 0.34. Per photo (mixed, seed 0), 26 % of the
  referable photos of ICDR-2 patients score below the 90th percentile of healthy patients' photos;
  ICDR 3: 6 %, ICDR 4: none. On the other side, mild NPDR (ICDR 1) is 26 % of the over-referred
  patients and 7 % of the correctly cleared ones. The weakness is the mild/moderate boundary: a few
  small lesions, often in one field.
- *The photo labels disagree within an eye.* Of 144 referable eyes with two photos (validation and
  test), 31 (21.5 %) have one photo graded not referable; 90 of 775 two-photo eyes carry different
  ICDR grades on their two photos. The models are trained on photo labels, so they are told that
  some photos of a referable eye are healthy, and single-photo eyes are where they fail.
- *The model is the small one.* MobileNetV4-Conv-Small at 384 px. In the retinal-age track,
  MobileNetV4-Medium at 512 px (2.1 ms on the phone's neural engine) moved the error floor where
  other changes did not.
- *The epoch is chosen on a different question.* The checkpoint is the epoch with the best
  validation photo-level AUROC averaged over referable DR and macular edema, not the per-patient
  referable-DR decision the targets judge.
- *Averaging seeds buys little.* The five seeds' photo scores averaged lift per-patient AUROC by
  0.001-0.007 (mixed eye-mean 0.921 -> 0.928), for five times the phone's compute.

**What would make a pass likely.** Meeting both targets with confidence on a 55-patient test needs
a true sensitivity near 0.90 at specificity 0.85 or more: specificity at sensitivity 0.90 has to rise
from about 0.72-0.75 to about 0.85, and the patients it turns on are the single-photo ICDR-2 ones.
The candidates, in order of the evidence above, each a retraining on the old split judged on the old
test and validation splits:

1. MobileNetV4-Medium at 512 px, for small lesions.
2. Train on the decision: each eye's label for both of its photos, or a loss on the mean of the
   eye's two photo probabilities against the eye's label (the quantity `patient_eye_mean` scores).
3. Choose the epoch by validation per-patient eye-mean AUROC for referable DR.
4. Only if 1-3 bring development specificity at sensitivity 0.90 to 0.85 or above (mean of five
   seeds, eye-mean, old test split): place the cutoff at validation sensitivity 0.90 instead of
   0.85.

The bar in step 4 is fixed now, before any of these is trained.

**Pre-registration (fixed 29 November 2026, before any model was trained on the lockbox split).**

- *Test.* The lockbox split: `make_lockbox_split.py`, seed 20261129, input
  `exp_rr_canon/seed0/split_handheld.csv` (SHA-256 `c72bbc70...891d`, the split every phone run so
  far used). New test split: 258 patients (55 referable, 1 ungraded; 1,032 photos) drawn from the
  old training patients, stratified to the old test split's counts. The old test patients join
  training, which keeps its size (903 patients, 208 referable); validation is unchanged (130
  patients, 36 referable). No photo or patient is dropped. Fingerprints: sorted test patient ids
  `305c4eb3f72b4be45ff581afdf461010120a67cab1992b2f570074e2293375e3`, the CSV
  `207f753f7961fd1adfc3b009b0384ab2e1e357b33fe5552bd583c449249f8862`. Both were rebuilt
  identically on the lab box from its own mBRSET label table and on the Mac from the public one.
  The file lists patient ids, so it stays off git (`lockbox/`); the script and seed rebuild it.
- *Models.* Arm `mixed` (Canon BRSET train split + phone photos, phone share 0.5), seeds 0-4,
  trained by `train_phone_ceiling.py --split-file <lockbox>` (`SPLIT_FILE=` in
  `run_phone_ceiling.sh`). The recipe is today's unless a dated addendum, written before any
  lockbox training starts and decided on development data only, names candidates 1-3 above. That
  addendum may change only the recipe and the cutoff's validation target (0.85, or 0.90 if step 4's
  bar is met). Phone-only and mixed_sim are trained and reported as secondary arms. mixed_sim's
  simulator profile was fitted on the old training photos, which include the new test patients'
  photos (image statistics, no labels), one more reason it is secondary.
- *Primary rule.* `patient_eye_mean`, referable DR in either eye: each eye's gradable photos
  averaged, the patient's score is the worse eye, referred at or above a cutoff placed on that
  model's validation patients at the Weibull plotting position for the validation target. A patient
  with no gradable photo is a retake, reported, not scored.
- *Verdict.* The mean over the five seeds of per-patient sensitivity and specificity on the lockbox
  test. Pass if mean sensitivity >= 0.85 and mean specificity >= 0.825. Reported beside it, not
  judged: patient-bootstrap 95 % intervals, seeds meeting both targets, the `photo` and `patient`
  (highest photo) rules, and `oracle_spec`.
- *One look.* The training runs score the lockbox themselves. The first complete set of five seeds
  is the result: no rerun, no seed added or dropped, no change of rule, arm, target or cutoff after
  it. A run that crashes before writing `referral.csv` may be restarted.
- *What the old split suggests.* On the old test split, mixed with eye-averaging gave 0.851 /
  0.880, but cutoff placement and the 55 test patients make a sensitivity pass close to a coin toss
  at today's recipe. That is the case for doing 1-3 before the look.

**Addendum, 29 November 2026 (written before any lockbox training; development data only).** By the
rule fixed in §10.17.1 before its run, the recipe changes to candidate 1 alone: MobileNetV4-Medium
(`timm:mobilenetv4_conv_medium.e500_r256_in1k`) at 512 px, trained otherwise as today (photo-level
labels; the epoch by validation photo AUROC averaged over referable DR and macular edema; arm
`mixed`, phone share 0.5, seeds 0-4; batch size, learning rate, schedule and augmentation unchanged;
in `run_phone_ceiling.sh` terms `STUDENT=timm:mobilenetv4_conv_medium.e500_r256_in1k SIZE=512`).
Candidates 2 and 3 (eye-level labels; the epoch by per-patient eye-mean AUROC) are not adopted
(§10.17). The cutoff's validation target stays 0.85: step 4's bar is not met (development
specificity at sensitivity 0.90 is 0.732; the bar is 0.85). Per seed (0-4) the deciding number moved
by +0.059, -0.158, -0.099, -0.035 and +0.282, and patient AUROC by 0.000, +0.014, +0.012, +0.002 and
+0.038, so the adoption rests more on the AUROC than on the deciding number. The secondary arms use
the same recipe. Everything else above stands: the split and its fingerprints, the
rule, the verdict, the one look. No model has been trained on the lockbox split; its test patients
have only ever been training patients. A pass on sensitivity stays close to a coin toss at this
recipe too (old test split, mean of five seeds, 0.855 against the 0.85 pass mark).

**Result of the one look (lockbox, 30 November; array 5114315, scoring job 5114316).** Arm `mixed`, the
addendum's recipe, five seeds, every seed's run on the lockbox split (its `split_handheld.csv` copies
identical in all five). The checks passed: the re-scored test photos matched what each run saved
(5,160 photos, largest difference 2.0e-7), the stored photo cutoffs were reproduced (1.0e-7), the
photo rule's patient counts equal each run's `referral.csv` in 5/5 runs, and each run's own
`patient_eye_mean` row gives the same patient counts as the re-scoring. Training took 21-53 minutes
per seed (A100 GPUs); chosen epochs 5-9.

*Primary, `patient_eye_mean` on `mixed`: mean sensitivity 0.891, mean specificity 0.920. Pass*
(the bars were 0.85 and 0.825).

Reported, not judged:

- Per seed, patients TP / FN / FP / TN (257 scored, 55 referable; 1 ungraded patient is a retake):
  50/5/28/174, 49/6/15/187, 48/7/14/188, 50/5/16/186, 48/7/8/194. Sensitivity 0.873-0.909,
  specificity 0.861-0.960; 5/5 seeds meet both targets.
- Patient-bootstrap 95 % intervals per seed: sensitivity lower bounds 0.774-0.830, specificity lower
  bounds 0.816-0.929. With 55 referable patients, a single run cannot show sensitivity above 0.85
  with 95 % confidence; the mean of five seeds is the pre-registered verdict.
- Other rules (mean of five seeds, sensitivity / specificity, seeds meeting both): `photo` 0.902 /
  0.868, 5/5; `patient` (highest photo) 0.895 / 0.900, 5/5; `oracle_spec` 0.969 (eye-mean).
- The lockbox test came out easier than the old test split for the same recipe: test sensitivity
  0.891 against 0.855 at the same validation cutoff position, and oracle specificity 0.969 against
  0.909. Part of the margin above the bar is this draw of 55 referable patients, not the model.
- Secondary arm phone-only (same recipe, phone photos only; array 5132209, scoring job 5132220,
  checks passed: 5,160 photos, largest difference 1.7e-7, counts equal `referral.csv` in 5/5 runs):
  `patient_eye_mean` 0.902 / 0.920, 5/5 seeds meeting both (TP / FN / FP / TN 50/5/10/192,
  51/4/23/179, 49/6/16/186, 50/5/17/185, 48/7/15/187); oracle specificity 0.970. On the lockbox it
  matches `mixed` (0.891 / 0.920), although on the old split phone-only was the weaker arm.
- Secondary arm mixed_sim (same recipe; 1 December). Its 384 px simulator profile could not render at
  512 px, and a 512 px refit on the old training photos was refused by the trainer, because 561 of its
  bank photos are lockbox validation or test photos. The profile was refit on the lockbox train split
  (`phone_sim.py fit --target-split-file`, new; job 5132274; `ck_phone_sim_v3_512_lockbox`, realism mean
  gap 0.613 for the tabletop photos and 0.163 after simulation, against 0.574 and 0.157 for the 384 px
  profile), so no lockbox test photo shapes the simulator. Array 5132275, scoring job 5132276; checks
  passed (5,160 photos, largest difference 1.9e-7, counts equal `referral.csv` in 5/5 runs).
  `patient_eye_mean` 0.905 / 0.882, 5/5 seeds meeting both (TP / FN / FP / TN 51/4/23/179,
  50/5/20/182, 50/5/25/177, 49/6/30/172, 49/6/21/181); oracle specificity 0.960. The training jobs
  rendered with the box repo's `phone_sim.py`; the change touches only the fit's photo selection.
- All three arms pass on the lockbox: `mixed` 0.891 / 0.920, phone-only 0.902 / 0.920, mixed_sim
  0.905 / 0.882.

The summaries are in `exp_lockbox/` on the Mac (`cutoff_summary.txt`, `cutoff.csv`, `checks.csv`;
ignored by git; phone-only in `exp_lockbox_phone/`, mixed_sim and its fit report in `exp_lockbox_mixed_sim/`). The photo-level `predictions.csv` stays on the lab box.

**Code.** `train_phone_ceiling.py` stores the eye-mean cutoff (`thresholds["patient_eye_mean"]`; the
checkpoint's `patient_cutoff` entry names it the primary) and writes `referral.csv` rows with
`cutoff = patient_eye_mean` for referable DR. `patient_cutoff.py` judges `--primary` (default
`patient_eye_mean`, arm `--primary-arm mixed`) and prints a PRIMARY line per arm; `--primary
patient` reads the 28 November run as it was read, with the same numbers (checked line for line on
its `predictions.csv`). `run_phone_ceiling.sh` takes `SPLIT_FILE` (one phone split for every seed,
without the Canon comparison). On the box, from `~/Oculomics`:

    PYTHONPATH=$HOME/Oculomics .venv/bin/python make_lockbox_split.py \
        --split-file exp_rr_canon/seed0/split_handheld.csv \
        --root /data/users4/nshaik3/Datasets/mBRSET --out lockbox/split_handheld_lockbox.csv
    # check both fingerprints against the ones above before training anything

`tests/test_lockbox_split.py` (4): the new test comes only from old training patients, the old test
patients train, validation is unchanged, every photo is kept and the strata match the old test's;
the seed fixes the draw whatever the row order; a patient in two splits or without labels is
refused; the command line prints the fingerprints it wrote. `tests/test_patient_cutoff.py` now also
checks the eye-mean cutoff stored by a run against the re-scored one, patient for patient.

### 10.17 Development run: fixes 1-3 together (built and run on the box 29 November; reading fixed before the run; not adopted)

**What it is.** One retraining of the pre-registered arm, `mixed` (Canon BRSET train split + phone
photos, phone share 0.5), five seeds, on the OLD phone split (the one every run so far used), with
§10.16's candidates 1-3 switched on together and nothing else changed:

1. `--backbone timm:mobilenetv4_conv_medium.e500_r256_in1k --image-size 512`: MobileNetV4-Medium
   (8.4 M parameters with these two heads, against 2.5 M for Small) at 512 px. The same backbone
   at the same size ran at 2.1 ms on the phone's neural engine in the retinal-age track.
2. `--eye-labels`: every graded training photo is trained on its eye's label, the highest grade
   among the eye's graded photos, per target. An ungraded photo stays unlabelled, so an
   unreadable photo is never taught to look referable. Validation and test photos keep their own
   grades; a patient's truth (referable in any photo) is unchanged.
3. `--select patient_eye_mean`: the epoch is the one with the highest per-patient eye-mean AUROC
   for referable DR on the validation patients, the score the pre-registered rule uses. Until now
   it was the validation photo-level AUROC averaged over referable DR and edema.

Batch 32, learning rate, schedule, augmentation, EMA, sampler and patience are as before. The
lockbox patients are training patients on this split; nothing here reads them as test patients.

**The reading, fixed before the run.** On the old test split (development data), eye-mean score,
mean over five seeds, `recipe_compare.py` against today's `mixed` (from the 28 November
re-scoring: patient AUROC 0.921, specificity 0.893 at sensitivity 0.85 and 0.722 at 0.90):

- *Adopt* the recipe in the lockbox addendum if its specificity at sensitivity 0.90 (the old test
  split's own patient ROC) is higher than 0.722 and its patient AUROC is no more than 0.005 below
  0.921. Otherwise the addendum keeps today's recipe.
- *Cutoff target.* The addendum places the lockbox cutoff at validation sensitivity 0.90 if the
  adopted recipe's specificity at sensitivity 0.90 is 0.85 or more; otherwise at 0.85, as
  pre-registered.
- Reported, not judged: the rule itself at both validation targets (cutoff on validation patients,
  sensitivity and specificity on the old test split; today's `mixed`: 0.851 / 0.880 at 0.85, 0.884
  / 0.803 at 0.90), seeds meeting both targets, how often the six patients today's model misses in
  four or five seeds are caught, and the training time.
- The three fixes go in together, so a gain cannot be credited to one of them. If the recipe is
  adopted, all three go into the addendum; ablations come later, on development data, if needed.
- The spread is large at the top of the ROC: today's per-seed specificity at sensitivity 0.90 runs
  from 0.515 to 0.802 because it rests on the 50th of 55 referable patients. A difference of a few
  points between recipes is inside that noise.

**How it is run (box).** `train_phone_ceiling.py`, `patient_cutoff.py` and `recipe_compare.py` are
staged in `~/oc_dev/` (checksums checked; every other module the trainer imports is byte-identical
to the box repo at 1a3765b). A Slurm array, one seed per task (12 CPUs, 10 loader workers, one
GPU, not the V100 node), runs from `~/Oculomics`:

    PYTHONPATH=$HOME/oc_dev:$HOME/Oculomics .venv/bin/python $HOME/oc_dev/train_phone_ceiling.py \
        --root $M --mix-root $B --mix-camera "Canon CR" --phone-share 0.5 \
        --split-file exp_rr_canon/seed$S/split_handheld.csv \
        --mix-split-file exp_rr_canon/seed$S/split_tabletop.csv \
        --backbone timm:mobilenetv4_conv_medium.e500_r256_in1k --image-size 512 \
        --eye-labels --select patient_eye_mean --seed $S --num-workers 10 \
        --out exp_dev_recipe_mixed/seed$S --ckpt ck_dev_recipe_mixed/seed$S.pt

A job that waits on the array then re-scores the five checkpoints (`patient_cutoff.py --runs
exp_dev_recipe_mixed --out exp_dev_recipe`, with its checks) and writes
`exp_dev_recipe/recipe_compare.txt` (`--recipe today=exp_patient_cutoff/predictions.csv:mixed
--recipe dev=exp_dev_recipe/predictions.csv:mixed`).

**Code.** `train_phone_ceiling.py`: `--eye-labels` (`eye_level_labels`, applied to the phone and,
in mixed runs, the tabletop training photos before the sampler weights and loaders read them; the
numbers changed per target go into `results.json` and the checkpoint) and `--select {photo,
patient_eye_mean}` (`patient_eye_mean_auroc`; `results.json` records `selection` and
`best_val_score`, and `best_val_mean_auroc` only when the photo score chose). Both default to the
old behaviour. `recipe_compare.py` (new): the comparison and the two verdicts above. Tests:
`tests/test_dev_recipe.py` (4): an eye's referable photo relabels its other graded photo but not
the other eye, an ungraded photo or another target; the selection score is the eye-mean patient
AUROC; a mixed run with both options relabels exactly the single-photo eyes' training photos and
logs and stores its selection; the default run is unchanged. `tests/test_recipe_compare.py` (3): a
recipe against itself is not adopted, a sharper one is and catches the hard patients, arms and
recipe specs are checked.

**Results (box, 29 November; array 5113760, scoring job 5113761).** The checks passed before any
number was read. The re-scored test photos matched what each run saved (5,160 photos, largest
difference 1.9e-7), the stored photo cutoffs were reproduced exactly, and the photo rule's patient
counts equal each run's `referral.csv` in 5/5 runs. Training took 19-46 minutes per seed (L40,
H100 and A100 GPUs). The eye labels changed 56 phone training labels for referable DR (30 for
edema; 2 and 1 tabletop). The chosen epochs were 6-19, at validation patient AUROC 0.955-0.964.
Old test split, eye-mean score, mean of five seeds (range):

| | today's `mixed` | fixes 1-3 |
|---|---|---|
| patient AUROC | 0.921 (0.901-0.934) | 0.922 (0.915-0.943) |
| specificity at sensitivity 0.85, the split's own ROC | 0.893 | 0.862 |
| specificity at sensitivity 0.90, the split's own ROC | 0.722 (0.515-0.802) | 0.675 (0.609-0.797) |
| the rule at validation target 0.85: sensitivity / specificity, seeds meeting both | 0.851 / 0.880, 4/5 | 0.800 / 0.933, 0/5 |
| the rule at validation target 0.90 | 0.884 / 0.803, 3/5 | 0.840 / 0.869, 1/5 |
| the six hard patients caught (of 30 patient-seeds) | 1 | 0 |
| photo level: AUROC / specificity at sensitivity 0.85 | 0.935 / 0.889 | 0.954 / 0.954 |

Verdict 1: do not adopt (specificity at sensitivity 0.90 fell by 0.047; patient AUROC +0.002).
Verdict 2: the lockbox cutoff stays at validation sensitivity 0.85 (today's recipe: 0.722, below
0.85). So this run produces no addendum: the lockbox keeps today's recipe and the pre-registered
target, and it stays closed.

**What it means.**

- *Per photo the new recipe is clearly better; per patient it is not.* Photo AUROC rose from 0.935
  to 0.954 and photo-level specificity at sensitivity 0.85 from 0.889 to 0.954, but patient AUROC
  stayed at 0.92 and specificity at patient sensitivity 0.85 fell from 0.893 to 0.862. The gain is
  in photos that never decided a patient, so photo-level numbers are the wrong yardstick here.
- *It is more decisive at the grade boundary, both ways.* At the rule it over-referred 68
  patient-seeds against 121, and mild NPDR made up less of them (ICDR 1: 12 % against 26 %). It
  also missed more: 55 patient-seeds against 41 (14 distinct patients against 11). Every miss of
  both recipes is moderate NPDR (ICDR 2); it caught 73 % of the ICDR-2 patients against 80 %.
- *Eye labels did not teach it to see disease in the clean-looking photo of a referable eye.* Those
  test photos' median score went from 0.089 to 0.119, against 0.991 for the referable photos and
  0.023 for photos of clean eyes. Where a photo shows nothing, there is nothing in it to learn.
- *Its cutoff transferred worse.* It sits higher (0.46 against 0.34, mean of five seeds), and the
  test split's borderline ICDR-2 patients fell under it. Test sensitivity was 0.800 for validation
  0.861; today's recipe gave 0.851.
- *Sensitivity 0.90 is out of reach on this split for either recipe.* Six referable patients of 55
  were missed in 59 of 60 tries (six patients x ten models, two architectures). A cutoff that
  catches 50 of 55 must drop below at least one of them. Sensitivity 0.85 means catching 47 of 55, which
  leaves room for exactly those six misses and two more.
- The three fixes went in together, so the run cannot say which did what. The larger model at 512
  px is the only part with a measured gain (per photo); a run of it alone, with photo labels and
  the photo-based epoch choice, is §10.17.1.

The five summaries are in `exp_dev_recipe/` on the Mac (`recipe_compare.txt` / `.csv`,
`cutoff_summary.txt`, `cutoff.csv`, `checks.csv`; per-seed totals only, ignored by git like every
`exp_` folder). The photo-level `predictions.csv` stays on the lab box.

#### 10.17.1 The larger model alone (built and run on the box 29 November; reading fixed before the run; adopted by the rule)

**What it is.** One more development run on the same old phone split and the same arm (`mixed`), to
take the development run above apart. Only its fix 1 is switched on: `--backbone
timm:mobilenetv4_conv_medium.e500_r256_in1k --image-size 512`. The training labels stay photo-level
and the epoch is chosen by the validation photo score, as in today's recipe. Five seeds; nothing
else changes. It asks whether the larger model on its own costs anything per patient, or only helps
per photo.

**The reading, fixed before the run.** The same data, score (eye-mean, old test split, mean over
five seeds) and rule as above, `recipe_compare.py` with today's `mixed` first and this run second:

- *Adopt* this recipe for the lockbox addendum if its specificity at sensitivity 0.90 (the old test
  split's own patient ROC) is higher than today's 0.722 and its patient AUROC is no more than 0.005
  below today's 0.921. Otherwise the addendum keeps today's recipe (Small at 384 px).
- *Cutoff target.* The lockbox cutoff goes to validation sensitivity 0.90 if the adopted recipe's
  specificity at sensitivity 0.90 is 0.85 or more; otherwise it stays at 0.85.
- *Which part of fixes 1-3 cost the specificity* is described, not judged. The development run above
  (`fixes`) is in the same table. If this run's specificity at sensitivity 0.90 sits near the
  development run's (0.675), the larger model carries the cost; if it sits near today's (0.722), the
  eye labels or the per-patient epoch choice carry it; if it falls between, or its per-seed range
  covers both, the data cannot say and this section says so. Today's per-seed range is 0.515-0.802,
  so every mean is given with its range.
- *Reported, not judged:* the rule at both validation targets with the seeds meeting both targets,
  the six hard patients caught, the photo-level AUROC and specificity at sensitivity 0.85, the
  over-referrals and misses by ICDR grade, and the training time.
- *Second look.* This is the second recipe judged on the old test split by this rule. Adopting one
  of several candidates whose differences are small against the seed-to-seed spread can pick
  noise, so an adoption here takes its per-seed numbers into the addendum with it, and a third
  candidate on this split would need a stricter bar than this one.

**How it is run (box).** The development run's two job scripts with the two options removed:
`dev_medium.sbatch` (an array, one seed per task, the same Slurm settings; `--select photo`, no
`--eye-labels`; out `exp_dev_medium_mixed/seed<s>`, checkpoint `ck_dev_medium_mixed/seed<s>.pt`) and
`dev_medium_score.sbatch` (waits for the array: `patient_cutoff.py --runs exp_dev_medium_mixed --out
exp_dev_medium` with its checks, then `recipe_compare.py` with `today` =
`exp_patient_cutoff/predictions.csv`, `medium` = `exp_dev_medium/predictions.csv` and `fixes` =
`exp_dev_recipe/predictions.csv`, arm `mixed`, into `exp_dev_medium/recipe_compare.txt`). The staged
code is the same as for the development run (`~/oc_dev/`, checksums unchanged). The reading
above was written to `~/oc_dev/READING_medium_alone.md` at 01:34:25 UTC on 30 November (sha256
bd490d73...) and the jobs were submitted after it, at 01:34:36 UTC: array 5113943, scoring job
5113944.

**Results (box, 29 November; array 5113943, scoring job 5113944).** The checks passed: the re-scored
test photos matched what each run saved (5,160 photos, largest difference 3.0e-8), the stored photo
cutoffs were reproduced exactly, and the photo rule's patient counts equal each run's `referral.csv`
in 5/5 runs. Training took 27-43 minutes per seed (A100
40 GB); the chosen epochs were 6-12, at validation photo AUROC 0.966-0.971 (mean of DR and edema).
Old test split, eye-mean score, mean of five seeds (range):

| | today's `mixed` | fixes 1-3 (§10.17) | larger model alone |
|---|---|---|---|
| patient AUROC | 0.921 (0.901-0.934) | 0.922 (0.915-0.943) | 0.934 (0.928-0.939) |
| specificity at sensitivity 0.85, the split's own ROC | 0.893 | 0.862 | 0.909 |
| specificity at sensitivity 0.90, the split's own ROC | 0.722 (0.515-0.802) | 0.675 (0.609-0.797) | 0.732 (0.614-0.827) |
| the rule at validation target 0.85: sensitivity / specificity, seeds meeting both | 0.851 / 0.880, 4/5 | 0.800 / 0.933, 0/5 | 0.855 / 0.902, 4/5 |
| the rule at validation target 0.90 | 0.884 / 0.803, 3/5 | 0.840 / 0.869, 1/5 | 0.876 / 0.822, 1/5 |
| the six hard patients caught (of 30 patient-seeds) | 1 | 0 | 0 |
| photo level: AUROC / specificity at sensitivity 0.85 | 0.935 / 0.889 | 0.954 / 0.954 | 0.959 / 0.957 |

Verdict 1, by the rule: *adopt* (specificity at sensitivity 0.90 up 0.010, 0.722 to 0.732; patient
AUROC up 0.013, 0.921 to 0.934). Verdict 2: the lockbox cutoff stays at validation sensitivity 0.85
(0.732 is below 0.85). The recipe goes into the addendum of §10.16.

Paired by seed (larger model alone minus today, seeds 0-4; the two are trained on the same patients):
patient AUROC 0.000, +0.014, +0.012, +0.002, +0.038; specificity at sensitivity 0.85 (own ROC) +0.015,
+0.005, +0.035, +0.020, +0.005; at 0.90 +0.059, -0.158, -0.099, -0.035, +0.282; the rule at 0.85,
sensitivity -0.036, 0.000, +0.036, 0.000, +0.018 and specificity +0.064, +0.020, -0.015, +0.040, 0.000.

**What it means.**

- *By the rule, adopt, but the deciding number cannot tell the two recipes apart.* Three of the five
  changes in specificity at sensitivity 0.90 are negative, and the mean (+0.010) rests on seed 4,
  where today's model was an outlier (0.515 to 0.797). The larger model's per-seed range (0.614-0.827)
  covers both today's 0.722 and fixes 1-3's 0.675, so on this number the data cannot say which is
  better: the noise the reading's second-look caution is about.
- *Most other numbers favour the larger model; the 0.90 row does not.* Patient AUROC is higher in 4 of 5 seeds and
  level in the fifth (mean +0.013); specificity at sensitivity 0.85 on the split's own ROC is higher
  in every seed (mean +0.016); the rule at 0.85 keeps sensitivity (0.855 against 0.851) with 0.022
  more specificity, and 4 of 5 seeds meet both targets either way. At the rule, 40 patient-seeds were
  missed (10 distinct patients, all ICDR 2) against 41 (11), and 99 over-referred against 121. The
  photo-level AUROC is 0.959 against 0.935. Worse: at validation target 0.90 sensitivity is 0.876
  against 0.884 with 1/5 seeds meeting both targets against 3/5, and 0 hard patient-seeds are caught
  against 1.
- *Which part cost fixes 1-3: by the fixed reading, the data cannot say* (the per-seed range covers
  both means). Suggestive only, not judged: same backbone, size and data without the eye labels and
  the per-patient epoch choice, the rule's test sensitivity is 0.855 against 0.800 at the same
  validation sensitivity (0.861), the mean cutoff 0.30 against 0.46, and 80 % of the ICDR-2 patients
  are caught against 73 %. That points at fixes 2 and 3, and cannot separate them.
- *What does not change.* The six hard patients are missed in all 30 patient-seeds, so sensitivity
  0.90 stays out of reach on this split and the lockbox target stays 0.85. The photos graded 0 in an
  eye that also has a referable photo score a median 0.091 (0.089 for today's model, 0.119 for fixes
  1-3): the larger model did not learn to see disease in them either.
- *Phone cost.* MobileNetV4-Medium at 512 px ran at 2.1 ms on the phone's neural engine in the
  retinal-age track (8.4 M parameters, against 2.5 M for Small at 384 px). This DR model has not
  been exported or timed.

The summaries are in `exp_dev_medium/` on the Mac (`recipe_compare.txt` / `.csv`, `cutoff_summary.txt`,
`cutoff.csv`, `checks.csv`; per-seed totals, ignored by git). The photo-level `predictions.csv` stays
on the lab box.

### 10.18 Does the model improve with use? A simulated deployment (built 29 November; rehearsed on the validation split; test split run 1 December)

**In short.** The question "can the model learn by itself and keep getting better" as one
experiment. A Canon-trained checkpoint (`ck_rr_canon/seed<s>.pt`) is installed at a phone clinic,
and the clinic's patients arrive in chunks of about 100. Between chunks each of seven arms updates
the model its own way; after every chunk all of them are scored on the same held-out phone patients.
Five arms never see a label: frozen, AdaBN, shallow + em2, shallow + em2 behind a drift guard, and
self-training on the model's own calls. Two spend a grader's labels, on random or on borderline
patients, and retrain behind an audit-gated release. Built and tested on synthetic data
(`deployment_stream.py`, `run_deployment_stream.sh`, `cutoff_study.py`, `audit_power.py`, 17 tests); a seed-0 dress rehearsal on the
validation split (below) found that the labelled arms' cutoff, not their learning, was the open
problem. It was amended on 29 November (the cutoff now keeps the shipped device's referral share),
checked offline on saved phone validation scores, and re-rehearsed on the validation split with
three seeds. There the label-free arms came out worse than the frozen device on average; the
labelled arms held its mean sensitivity with specificity up 0.02-0.08, but their ranking gains
changed sign from run to run and a release can cost a run its 0.75 sensitivity floor. A fourfold
larger audit (40 patients per chunk) did not fix this, judged by a reading set before its results.
The test split was then run once, five seeds, with the design as amended (result below). Random
graded labels improved ranking and specificity with use (reading 1, 4 of 5 runs in both scenarios),
but in 2 of 5 runs a release cost one or two referable patients below the 0.75 floor, so by the
reading fixed beforehand the arm is not shown to do no harm. No label-free arm improved, and
grading borderline patients did worse than grading random ones.

**Why.** The sections above answer pieces of it, each on one fixed pool:

- Label-free updates move the operating point more than the ranking. On the five-seed camera ladder
  (`exp_rr_canon/ladder.csv`, phone, image level) full AdaBN raised AUROC from 0.913 to 0.926 while
  sensitivity at the shipped threshold fell from 0.776 to 0.580. Shallow recalibration with the EM
  threshold was the best label-free setting: 0.766 at specificity 0.925 (§10.8, §10.10).
- Phone labels change the ranking itself: oracle specificity at sensitivity 0.85 is 0.889 for
  `mixed`, about 0.80 for the Canon-only model (five seeds, §10.14).
- None of that is a deployment. A device that updates itself in the field must also notice when an
  update made it worse. The stream adds that machinery (a label-free drift guard, a random audit, a
  release gate) and measures it next to the updates.

**Design.**

- *Stream.* The checkpoint's handheld train split without the lockbox patients (below): 645
  patients, about 2,580 photos, in 6 chunks of about 107. `stationary`: random order.
  `prevalence_step`: the first three chunks at half the clinic's referable rate, the rest at about
  three times that (an outreach camp becomes a diabetic clinic; labels build the order and nothing
  else). Held out: the old test split (258 patients, 55 referable), development data since §10.16.
  `PART=val` scores the validation split instead, for a dress rehearsal.
- *Arms.* All start as the device ships (tabletop BN statistics, shipped threshold), so they are
  identical at chunk 0.

  | Arm | Between chunks | Cutoff | Graded patients |
  |---|---|---|---|
  | `frozen` | nothing (the locked device) | shipped | none |
  | `adabn` | full AdaBN on every capture so far | shipped | none |
  | `shallow_em2` | the first half of the BN layers on every capture so far | em2 | none |
  | `shallow_em2_guard` | `shallow_em2` behind the drift guard | em2 | none |
  | `selftrain` | retrained on its own confident calls (1 logit either side of its cutoff) | em2 | none |
  | `label_random` | retrained on 20 graded random patients per chunk; gated release | shipped, then the shipped device's referral share once a retrained model ships (amended 29 November) | 30 per chunk |
  | `label_active` | the same, the 20 patients nearest the cutoff | as `label_random` | 30 per chunk |

- *Drift guard (label-free).* Each new chunk against the captures already accepted, on the
  tabletop-statistics scores (which never change): EM prevalence estimates more than 3
  patient-bootstrap SEs apart, or PSI above 0.25 *and* beyond a patient-permutation null (p <= 0.01;
  on small chunks PSI exceeds 0.25 by chance). An alarmed chunk stays out of the calibration pool
  and nothing changes; two alarms in a row re-baseline the pool on the alarmed chunks. Simulated at
  these sizes (100-patient chunks, compressed phone-like scores): a false alarm in 2 of 40
  stationary streams; the step flagged at its own chunk in 14 of 20 streams, a chunk or two later in
  2, missed in 3, and 1 stream alarmed before the step.
- *Audit and release gate (labelled arms; amended 29 November, before any test-split run, see the
  amendment below).* 10 random patients per chunk are graded and never trained on (the same patients
  for both arms). A release is held until the audit holds 8 referable patients and one that is not;
  until then the arm is the shipped device. After that a retrained challenger ships if its audit
  patient AUROC is within 0.02 of the champion's. A released model's cutoff is not set by labels: it
  refers the same share of the captured patients it was not trained on as the shipped device does,
  both re-set after every chunk on every capture so far (`--cutoff rate`). Two cutoffs set
  from the audit's labels are computed on the same models as diagnostics (`calibrated`, `audit`).
  Training patients never set a cutoff, because a model's own training patients score optimistically.
- *Retraining.* Every update restarts from the checkpoint, so no update compounds the last one. It
  mixes the Canon training photos (every referable one plus random others, 4,000; the developer
  holds their labels) with the phone photos, half of each batch of 32 from each, balanced within
  each camera, BatchNorm in train mode (the mixed recipe). AdamW 1e-4 with warm-up and cosine decay;
  4 passes over the phone photos, within 100-600 steps; GPU augmentation on photos decoded once into
  memory. No EMA and no early stopping, because a clinic has no validation set.
- *Measured.* After each chunk, on the held-out patients: per-patient sensitivity and specificity
  at each arm's own cutoff (also at the shipped and em2 cutoffs), patient AUROC and patient oracle
  specificity (the ranking), and the same at image level. Per chunk: the stream's own patients as
  the model decided them at the time (prequential), and an audit monitor (alarm when the Wilson
  upper 95 % bound of the audited referable patients' sensitivity drops below the 0.75 floor; it
  changes nothing). References: that seed's `mixed` and phone-only checkpoints at their own
  cutoffs, on the same patients. No output file lists a patient.

**The lockbox stays shut.** §10.16's test patients were drawn from the old training patients,
which is the pool this stream replays. Every real run therefore takes `--exclude-split-file
lockbox/split_handheld_lockbox.csv --exclude-sha256 <its CSV fingerprint>`. Those 258 patients
leave the stream and are never scored, graded or trained on, and a held-out split holding any of
them is refused. `run_deployment_stream.sh` will not start without the file (it looks in `lockbox/`,
then `~/oc_cutoff/lockbox/`) and checks it against §10.16's fingerprint `207f753f...8862`.

**Reading (fixed before any real run; amend only before the first test-split run).** Per scenario,
five runs (checkpoint seeds 0-4, one stream order each), held-out patients, each arm's own cutoff,
paired by run:

1. *Improves with use.* Patient oracle specificity and specificity are both higher at the last
   chunk than as shipped, in at least 4 of 5 runs.
2. *Does no harm.* No run falls below the 0.75 floor at any chunk, and mean last-chunk sensitivity is
   at most one referable patient (0.018) below `frozen`'s. *Meets the targets* (mean last-chunk
   sensitivity >= 0.85 and specificity >= 0.825) is reported for every arm and not expected of the
   label-free ones.
3. *A grader's labels or the model's own.* `label_random` minus `selftrain` in last-chunk oracle
   specificity, above 0 in at least 4 of 5 runs.
4. *Borderline or random patients.* `label_active` minus `label_random`, the same test. Otherwise:
   no evidence that choosing whom to grade helps.
5. *Guard.* Holds on the stationary stream are false alarms (simulation: about 1 stream in 20). On
   `prevalence_step`, the chunk of the first alarm is compared with the chunk of the step. The guard
   helps if its last-chunk sensitivity on `prevalence_step` is at least `shallow_em2`'s in 4 of 5
   runs, at a specificity cost of no more than 0.02.
6. *Audit monitor.* For each arm, the first chunk at which a 10-patient-per-chunk audit flags
   sensitivity below the floor (reported, not judged).

Expected from the sections above, so that a surprise shows: AdaBN's sensitivity falls with use;
shallow + em2 stays about where it starts; self-training is the open question, since its own errors
become its next training labels; the labelled arms climb toward `mixed` (oracle specificity 0.889)
as labels accumulate.

**First dress rehearsal (seed 0, the original cutoff rules, validation split, 29 November).** First a smoke run (job 5113772:
3 chunks, 20-40 fine-tuning steps, 5 minutes) checked the pipeline on real photos. Then job
5113783 ran the default settings, 21 minutes on one GPU (20 GB peak memory), with the validation
split held out: 130 patients, 36 referable, so one referable patient is 2.8 points of sensitivity.
Both ran from a copy in `~/oc_stream/`, and the lockbox exclusion removed exactly its 258 patients
(1,032 photos). This is one seed on development data: leads, not results. The tables are in
`exp_stream_val/` (gitignored), with the figures from `--plot`.

| Per patient, last chunk (sens / spec / oracle spec) | `stationary` | `prevalence_step` |
|---|---|---|
| `frozen` (also every arm at chunk 0) | 0.806 / 0.871 / 0.796 | 0.806 / 0.871 / 0.796 |
| `adabn` | 0.583 / 0.978 / 0.710 | 0.583 / 0.978 / 0.720 |
| `shallow_em2` (`shallow_em2_guard` identical) | 0.806 / 0.774 / 0.720 | 0.806 / 0.774 / 0.720 |
| `selftrain` | 0.750 / 0.817 / 0.688 | 0.806 / 0.796 / 0.785 |
| `label_random` (180 graded patients) | 0.806 / 0.796 / 0.763 | 0.917 / 0.441 / 0.914 |
| `label_active` (180 graded patients) | 0.861 / 0.677 / 0.785 | 0.917 / 0.495 / 0.753 |
| `mixed` reference (photo cutoff, set on these patients) | 0.917 / 0.699 / 0.839 | 0.917 / 0.699 / 0.839 |

- *No label-free arm improved the ranking.* AdaBN repeated the ladder's sensitivity collapse.
  Shallow recalibration lowered patient oracle specificity from 0.796 to 0.720, and specificity at
  the same sensitivity from 0.871 to 0.774. Self-training wandered: oracle specificity ranged
  0.61-0.85 across chunks. Its own labels were 71-78 % precise on positives and 94 % on negatives,
  and caught 66 % of referable photos.
- *The drift guard never fired (seed 0 only; it did in two of the three seeds of the second
  rehearsal, below).* On real phone scores EM sees the step at about half its size:
  the true referable rate went from 0.10-0.13 to 0.30-0.42, the EM estimate from 0.04-0.07 to
  0.15-0.21. The largest z was 2.4 (threshold 3) and PSI stayed at or below 0.12, so the guard arm
  equalled `shallow_em2`. The simulation above had assumed a calibrated Platt map.
- *Grader labels can move the ranking, but not reliably here.* `label_random` on `prevalence_step`
  reached oracle specificity 0.914 at 180 graded patients (the phone-only reference's 0.914), but
  on `stationary` it ended at 0.763. The gate shipped 2-3 of 6 challengers, on audits of 10-60
  patients. Fine-tunes ran at the 100-step floor.
- *The cutoff, not the ranking, failed the labelled arms.* em2's soft labels come from the shipped
  model. On the retrained models they put the cutoff anywhere from 0.02 to 0.37, with specificity
  0.50-0.84 at much the same ranking. The audit's patient cutoff rests on 8-16 referable patients:
  it ranged from 0.01 to 0.49, and specificity fell as low as 0.34 when the audit had just reached
  8 referable patients (`stationary`, chunk 3). On `prevalence_step` at chunk 6 it was 0.441 at an
  oracle specificity of 0.914.

**Amendment to the labelled arms' cutoff (29 November, before any test-split run; decided on the
validation split: a check on saved scores, then a second rehearsal).** In the first rehearsal the
cutoff of a labelled arm came from em2 or, once 8 audited patients were referable, from the Weibull
position of 8-16 of them. Both put it anywhere from 0.01 to 0.49, and specificity fell to 0.34
(above). The ranking was not the problem, so the amendment is about the cutoff only:

- *A released model keeps the shipped device's referral share* (`--cutoff rate`, the default). The
  share is the fraction of the clinic's captured patients the shipped device refers, measured on
  the captured patients the model was not trained on (a model scores its own training patients
  optimistically). The released model's cutoff is the one that refers the same share of those same
  patients. It reads no label, and it is re-set after every chunk on every capture so far. At one
  referral share sensitivity and specificity rise or fall together on the patients the share was
  matched on. That does not carry over to new patients (second rehearsal, below). The shipped
  device's operating point is the anchor, so the 0.85 sensitivity target is not what the cutoff aims
  at. Until its first release `label_active` now picks the patients nearest the shipped cutoff (em2's
  in the first rehearsal).
- *Releases are held until the audit holds 8 referable patients and one that is not.* Until then the
  arm is the shipped device. A release gate on an audit AUROC then compares at least a handful of
  patients per class.
- *Two cutoffs set from the audit's labels are logged on the same models as diagnostics, never
  deployed:* `calibrated` (Firth-penalised Platt scaling of the patient scores on the audited
  patients, then the highest cutoff whose expected sensitivity over every captured patient reaches
  0.85) and `audit` (the Weibull position of §10.15). `--cutoff calibrated` and `--cutoff audit`
  deploy one of them.

*Check on saved scores (before the second rehearsal).* `cutoff_study.py` (deterministic) reads the
five `mixed` models' scores on the phone validation patients (`exp_patient_cutoff/predictions.csv`,
box; validation rows only) and replays them as a stream: 107 patients per chunk drawn from each
seed's smoothed score distribution (referable rate 0.28, or 0.13 then 0.40 from chunk 4), 10
patients audited per chunk, cumulative. Each rule's cutoff is read against the distribution the
stream was drawn from, so sensitivity and specificity are exact. 5 seeds x 60 streams; mean ± SD:

| Cutoff rule | chunk 2 (about 6 audited referable) | chunk 4 (about 11) | chunk 6 (about 17) |
|---|---|---|---|
| `rate` (deployed) | 0.84 ± 0.03 / 0.88 ± 0.02 | 0.84 ± 0.03 / 0.88 ± 0.02 | 0.84 ± 0.02 / 0.88 ± 0.02 |
| `calibrated` | 0.87 ± 0.09 / 0.77 ± 0.17 | 0.86 ± 0.08 / 0.82 ± 0.12 | 0.86 ± 0.06 / 0.84 ± 0.09 |
| `audit` (Weibull, once 8 are referable) | 0.86 ± 0.11 / 0.77 ± 0.18 (18 % of streams) | 0.85 ± 0.09 / 0.81 ± 0.15 | 0.85 ± 0.08 / 0.83 ± 0.12 |

The `rate` rows above are optimistic: this run computed the shipped device's share from the streams'
true labels, without the sampling noise of its actual referrals, and the simulated model's ranking
and population never change. The script now draws the referrals (Slurm job 5114320, 10 audited per chunk). Corrected `rate`:
0.84 ± 0.04 / 0.88 ± 0.03 at chunk 2 and 0.84 ± 0.03 / 0.88 ± 0.02 at chunk 6, the same on the step;
`calibrated` 0.88 ± 0.08 / 0.77 ± 0.15 and 0.86 ± 0.06 / 0.84 ± 0.09; `audit` 0.84 ± 0.10 / 0.82 ± 0.14
(18 % of streams) and 0.85 ± 0.08 / 0.82 ± 0.12. The order of the rules stands. The study cannot see a
change of model or of population, which is what the second rehearsal adds. In the first version,
specificity fell below 0.60 in none of the `rate` streams. It did in 21 % of the `calibrated` streams
at chunk 2 (37 % in the prevalence-step scenario, 2 % at chunk 6), and in 17 % of the `audit`
streams where it was available at chunk 2. Auditing 15 patients per chunk narrows the label-set
cutoffs (`calibrated` at chunk 6, about 25 audited referable: 0.85 ± 0.06 / 0.85 ± 0.08), which is
still several times as variable as the referral share; larger audits were not simulated. (The
study's shipped-device operating point is the seed-0 rehearsal's 0.806 / 0.871; the stream itself
uses the shipped device's referral rate on its own captures.)

**Second dress rehearsal (seeds 0, 1 and 2, the amended cutoffs, validation split, 29 November).**
Jobs 5113991-5113993, about 23 minutes each, from the copy in `~/oc_stream/` (default settings,
`--cutoff rate`; the same lockbox exclusion, 258 patients / 1,032 photos out of the stream). An
earlier submission of the same runs was cancelled because its cutoff pool still contained the
models' own training patients. Held out: 130 patients, 36 referable (one is 2.8 points). Three
seeds on development data are leads, not results; the tables and figures are in
`exp_stream_val/` (gitignored), the first rehearsal's in `exp_stream_val_rehearsal1/`.

| Last chunk, mean of 3 seeds (sens / spec / oracle spec) | `stationary` | `prevalence_step` |
|---|---|---|
| `frozen` (every arm at chunk 0; per seed 0.806 / 0.871, 0.861 / 0.688, 0.750 / 0.731) | 0.806 / 0.763 / 0.731 | 0.806 / 0.763 / 0.731 |
| `adabn` | 0.611 / 0.957 / 0.627 | 0.620 / 0.957 / 0.631 |
| `shallow_em2` | 0.898 / 0.527 / 0.663 | 0.898 / 0.527 / 0.663 |
| `shallow_em2_guard` | 0.898 / 0.527 / 0.663 | 0.898 / 0.527 / 0.659 |
| `selftrain` | 0.898 / 0.577 / 0.656 | 0.898 / 0.581 / 0.710 |
| `label_random` (`rate`) | 0.806 / 0.821 / 0.692 | 0.824 / 0.792 / 0.771 |
| `label_active` (`rate`) | 0.806 / 0.781 / 0.749 | 0.815 / 0.839 / 0.821 |
| `mixed` reference (photo cutoff, set on these patients) | 0.917 / 0.756 / 0.871 | 0.917 / 0.756 / 0.871 |

- *The cutoff no longer collapses, but it is not harmless.* Deployed labelled arms kept specificity
  at or above 0.656 (as low as 0.344 in the first rehearsal) and sensitivity at or above 0.667
  (0.806 in the first rehearsal, at much lower specificity) at every chunk of every run. Mean
  last-chunk sensitivity stays within one referable patient of the frozen device's (0.806-0.824
  against 0.806). On the same released models, cutoffs read from the audit's labels would have given
  specificity 0.67-0.76 at sensitivity 0.81-0.86 (`calibrated`) or 0.60-0.66 at 0.86-0.90 (`audit`),
  and em2 0.39-0.48 at 0.93-0.95 (last chunk, mean of 3 seeds, range over the four cells); the
  shipped threshold is far too high for a retrained model (sensitivity 0.37-0.52, specificity
  0.90-1.00).
- *The sensitivity dips have two causes, and the cutoff is the larger one.* Below the 0.75 floor at some chunk: `label_random` in 1 of 6 runs (stationary seed 2, 0.722 at
  chunk 4, against the frozen device's own 0.750 there) and `label_active` in 2 of 6 (stationary
  seed 0: 0.667, 0.722 and 0.722 at chunks 3-5, 0.75 at the end; prevalence step seed 0: 0.722 at
  the last two chunks). Against the frozen device on the same held-out patients:
  `label_active` stationary ranked worse (oracle specificity -0.065; it also referred 6 points fewer
  patients at chunk 3); `label_active` on the step ranked the same (0.000) and referred 7 points
  fewer; `label_random` ranked better (+0.065) and referred 12 points fewer. One of the three runs is
  a ranking loss a release gate could have stopped; two are a referral share that did not transfer.
  Over all 35 released evaluations the held-out share differed from the frozen device's by 0.039 on
  average (largest 0.124), mostly downwards, and sensitivity and specificity moved in opposite
  directions in 7. (An earlier version of this paragraph blamed the gate for all three runs; that had
  not been checked.)
- *The audit gate carries no information at this size.* Over the 26 releases, the challenger's audit
  AUROC change is unrelated to its held-out patient AUROC change (correlation 0.02; -0.11 with oracle
  specificity). 8 of 26 releases ranked worse on the held-out patients than the model they replaced.
  Judged one release at a time, a stricter margin does not help: at >= 0 it keeps 16 (6 worse), at
  >= +0.02 6 (3 worse), at >= +0.05 1 (0 worse), and 12 referable patients with >= 0 keeps 9 (4
  worse). Caveats: releases within a run are not independent, challengers rejected at -0.02 were not
  scored on the held-out patients (which narrows the range), and the held-out set is itself 36
  referable patients.
- *Grader labels help on average, not in every run.* Against `frozen` (unchanged since chunk 0),
  `label_random` changed specificity by +0.057 (stationary) and +0.029 (step) and oracle specificity
  by -0.039 and +0.039; `label_active` by +0.018 and +0.075, and oracle specificity by +0.018 and
  +0.090 (last chunk, mean of 3 seeds). Both oracle specificity and specificity rose from chunk 0 to
  the last chunk in 1 of 3 runs for each labelled arm on the stationary stream and 2 of 3 on the
  step, and never for a label-free arm (0 of 3 each). Against `selftrain`, oracle specificity is
  higher in 5 of the 6 runs for `label_random` (mean +0.036 and +0.061); against `label_random`, in
  5 of 6 for `label_active` (+0.057 and +0.050).
- *The label-free arms are worse.* AdaBN repeated the sensitivity collapse (0.806 -> 0.611 / 0.620).
  Shallow recalibration with em2, with or without the guard, lost 24 points of specificity (0.763 ->
  0.527) at a higher sensitivity, and self-training 18-19 points; every one of them has a lower
  oracle specificity than the frozen device (-0.02 to -0.10).
- *The drift guard fires here.* It held the step's own chunk in two of three seeds (z 4.1 and 3.2
  against a threshold of 3), re-baselined the following chunk in one of them, and never alarmed on
  the stationary stream (0 of 3). Seed 0, where it did not fire, is the one the first rehearsal
  looked at. Holding a chunk out changed little the tables can see (`shallow_em2_guard` against
  `shallow_em2`: identical except oracle specificity 0.011 lower in one seed).

*What the pre-registered readings will judge.* On these development numbers no arm meets reading 1
(the labelled arms raise oracle specificity and specificity together in 1-2 of 3 runs, not 4 of 5),
and both labelled arms would miss reading 2's floor in one run or more. Readings 3 and 4 (paired
oracle specificity) are plausible either way. Tightening the gate on audit AUROC is not supported by
the numbers above. What to change before the test run, if anything, is open.

**A larger audit (sized 29 November, rehearsed 30 November: it does not help).** The gate's audit
was too small to be informative (above), so its size was set before another rehearsal. Nothing else
changes: `--cutoff rate`, 20 training patients, gate margin 0.02.

*Rule, fixed before the numbers.* The smallest of 20, 30 or 40 audited patients per chunk at which, by
the last chunk, the gate accepts a model whose true AUROC is 0.04 worse in at most 20 % of audits; 40
if none does.

*Power check* (`audit_power.py`, Slurm job 5114324, deterministic). Pairs of the five `mixed` models on
the 129 phone validation patients, one model degraded by logit noise to a chosen AUROC gap; audits
drawn with replacement at 23 % referable; share of audits on which the gate (margin 0.02) accepts:

| Audited per chunk | Audited referable by chunk 6 | 0.04 better | equal | 0.02 worse | 0.04 worse |
|---|---|---|---|---|---|
| 10 (as rehearsed) | 14 | 0.932 | 0.774 | 0.540 | 0.333 |
| 20 | 28 | 0.986 | 0.845 | 0.521 | 0.260 |
| 30 | 41 | 0.995 | 0.906 | 0.506 | 0.203 |
| 40 (chosen) | 55 | 0.999 | 0.925 | 0.522 | 0.162 |

30 misses the rule by 0.003, inside the simulation's error; the rule was applied as written. No audit
size rejects a model that is 0.02 worse, because the margin allows 0.02. The check reuses the same
validation patients, so it describes the audit's noise and not transfer to new patients. Consequences
of 40: 60 of about 107 patients graded per chunk instead of 30, and the hold (8 audited referable
patients) lifts in chunk 1 or 2 instead of 2-5, so early releases come from 20-40 training patients.

*Reading, fixed before the results* (jobs 5114325-5114327, seeds 0-2, validation split, output
`~/oc_stream/rehearsal_val3_audit40/`). The larger audit helps only if both improve on the second
rehearsal: releases ranking worse on the held-out patients below 31 % (8 of 26), and fewer than 3 of
the 12 labelled runs below 0.75 sensitivity at some chunk. Reported beside them: runs with oracle
specificity and specificity both up (6 of 12 before) and the audit-to-held-out AUROC correlation (0.02
before). The runs are not strictly paired: a larger audit leaves fewer patients to train on.

*Result* (read 1 December; jobs completed, 25-28 minutes each). Both conditions fail. 23 of 57
releases (40 %) ranked worse on the held-out patients, against 31 % before, and 4 of the 12
labelled runs fell below 0.75 sensitivity at some chunk (lowest 0.639; lowest specificity 0.613),
against 3. Reported beside them: 3 of 12 runs raised oracle specificity and specificity together (6
before), and the audit-to-held-out AUROC correlation rose from 0.02 to 0.23. The audit now follows
the held-out patients a little, but the gate also passes more: 57 of 66 candidates (86 %) against 26
of 44 (59 %). That is what the power check predicts for a non-inferiority margin when the models
compared differ by less than 0.02. The mean held-out AUROC change per release was +0.004, so on 130
patients the sign of one release's change is close to a coin toss; neither 31 % nor 40 % is precise,
but a bigger audit did not stop worse models being released, because the margin lets through
anything within 0.02. Released evaluations in which sensitivity and specificity moved in opposite
directions against the frozen device: 23 of 61 (7 of 35 before). Last chunk, mean of three seeds
(sensitivity / specificity / oracle specificity; frozen 0.806 / 0.763 / 0.731 throughout):

| Arm | stationary, audit 10 | stationary, audit 40 | step, audit 10 | step, audit 40 |
|---|---|---|---|---|
| `label_random` | 0.806 / 0.821 / 0.692 | 0.824 / 0.796 / 0.717 | 0.824 / 0.792 / 0.771 | 0.843 / 0.796 / 0.760 |
| `label_active` | 0.806 / 0.781 / 0.749 | 0.815 / 0.781 / 0.756 | 0.815 / 0.839 / 0.821 | 0.852 / 0.771 / 0.760 |

Mean last-chunk sensitivity is higher in every cell, by one or two referable patients of 36 (0.028
each), while three of the four cells hold a run below the floor at some chunk. By the rule, the
audit stays at 10 patients per chunk, the `--k-audit` default. Comparison:
`exp_stream_val/compare_audit.py` on `exp_stream_val/` and `exp_stream_val3_audit40/` (aggregate
tables only, gitignored). The test split was run next with the design unchanged (below), rather
than trying further changes on the same 130 validation patients.

**Test-split result (1 December; jobs 5132231-5132235, seeds 0-4, one stream order each).** The
design amended on 29 November, audit 10 patients per chunk, read once against the reading above
(`exp_stream_val/readings.py` on `exp_stream/`, aggregate tables only, gitignored). Held out: the
old test split, 257 patients per run, 55 referable, so one referable patient is 0.018 (258 in the
split, 257 with a gradable photo and a grade). That split is development data since §10.16. No
setting introduced for this experiment (cutoff rule, hold, gate, audit size) was chosen on it, but
the checkpoints and the label-free methods come from earlier rounds. All five runs score the same
held-out patients and draw their stream from the same 645 patients. They differ in the
checkpoint's training seed, the stream order and who is graded, so "4 of 5 runs" counts variation
in models and streams, not in patients. The 258
lockbox patients were excluded (fingerprint checked) and were not scored, graded or trained on. As
shipped: sensitivity 0.800, specificity 0.822, oracle specificity 0.717 (mean of five; per run
sensitivity 0.764-0.855, so no run starts below the floor). Last chunk, mean of five runs:

| Arm | Stationary: sens / spec / oracle | Step: sens / spec / oracle | Reading 1: both up (stat., step; of 5) | Below 0.75 at some chunk (stat., step; of 5) |
|---|---|---|---|---|
| `frozen` | 0.800 / 0.822 / 0.717 | 0.800 / 0.822 / 0.717 | 0, 0 | 0, 0 |
| `adabn` | 0.655 / 0.960 / 0.713 | 0.662 / 0.959 / 0.714 | 3, 3 | 5, 5 |
| `shallow_em2` | 0.873 / 0.614 / 0.691 | 0.873 / 0.614 / 0.692 | 0, 0 | 0, 0 |
| `shallow_em2_guard` | 0.869 / 0.614 / 0.691 | 0.876 / 0.618 / 0.697 | 0, 0 | 0, 0 |
| `selftrain` | 0.902 / 0.604 / 0.755 | 0.873 / 0.581 / 0.717 | 0, 0 | 1, 2 |
| `label_random` | 0.796 / 0.859 / 0.787 | 0.793 / 0.852 / 0.768 | **4, 4** | 2, 2 |
| `label_active` | 0.760 / 0.838 / 0.729 | 0.731 / 0.854 / 0.737 | 2, 2 | 3, 3 |

1. *Improves with use:* `label_random` only, in 4 of 5 runs in both scenarios (specificity +0.037
   and +0.030, oracle specificity +0.070 and +0.051, mean). Part of the specificity gain is the
   referral shortfall described under reading 2, but the threshold-free ranking rose too: patient
   AUROC was above `frozen`'s in 8 of the 9 runs in which `label_random` released a model (mean
   +0.022). Stationary seed 3 never released, so that run stays the shipped device. AdaBN raised
   both in 3 of 5 while losing 0.14 sensitivity.
2. *Does no harm:* no updating arm passes except the em2 pair, which hold the floor but give up 0.21
   specificity. `label_random` keeps mean last-chunk sensitivity within one referable patient of
   `frozen` (-0.004 and -0.007), but falls below the floor in 2 of 5 runs per scenario (0.727-0.745,
   one or two of 55 referable patients short; seed 0's shipped device is itself one patient above
   the floor). `label_active` falls further (mean -0.040 and -0.069, 3 of 5 runs below, lowest
   0.655). Self-training dips below in 1 and 2 runs. No arm meets both targets (0.85 / 0.825).
   Three of `label_random`'s four dips are not ranking losses. In those runs (seeds 2 and 4 on the
   step, seed 4 stationary) the released model ranked the held-out patients better than `frozen`
   (higher patient AUROC and oracle specificity) but referred 2-8 fewer of them. The fourth (seed 0,
   stationary) is a ranking loss. Across the 17 runs in which a labelled arm released a model, the
   released model referred fewer held-out patients than `frozen` in 15 (mean 3-4 points fewer). The
   referral share set on the stream does not carry over exactly to the held-out patients, as in the
   validation rehearsal.
3. *A grader's labels or the model's own:* `label_random` minus `selftrain` in oracle specificity is
   above 0 in 3 of 5 runs per scenario, so not shown, although the mean favours labels (+0.032,
   +0.051).
4. *Borderline or random patients:* 1 of 5 and 2 of 5. No evidence that choosing whom to grade
   helps; here borderline picks did worse (mean sensitivity 0.036 and 0.062 lower than random).
5. *Guard:* no holds on the stationary stream (0 of 5). On the step it held the step's own chunk
   (4) in 4 of 5 runs. In two of those it alarmed again at chunk 5 and re-baselined on the new
   clinic. Its last-chunk sensitivity was at least `shallow_em2`'s in 5 of 5 at no
   specificity cost (+0.004 specificity), so it passes as written. But four of the five are ties,
   and in the fifth the guard is one referable patient ahead. The two arms differ by that much even
   without a hold (stationary seed 1, one patient the other way), because the guard recalibrates in
   its own seeded random order. A one-patient difference from `shallow_em2` is therefore noise. The
   guard's effect is the held chunk, not a different end point.
6. *Audit monitor:* alarms only on AdaBN (1 of 5 runs per scenario, first at chunks 4 and 6). The
   labelled arms' held-out dips of one or two patients did not show in the audit.

Beside the readings. On the stream's own patients, as decided at the time (prequential, whole
stream), `label_random` matched the frozen device (sensitivity 0.797 against 0.792, specificity
0.846-0.849 against 0.846; 31 against 32 referable patients missed per run). Releases came late:
chunks were held in 37 % (stationary) and 60 % (step) of cases until the audit had 8 referable
patients, and the gate then accepted 11 of 19 and 8 of 12 candidate models. The gain therefore shows on the held-out
patients at the end, not on the patients seen during the deployment. Against the expectations above:
AdaBN's sensitivity fell, as expected. Shallow + em2 moved at chunk 1 to a high-sensitivity,
low-specificity point and stayed there. Self-training did not improve the ranking reliably. The
labelled arms did not approach `mixed` (oracle specificity 0.889): `label_random` reached 0.787.
The validation rehearsal, with half as many held-out patients and a shipped device of lower
specificity (0.763), had `label_random` meeting reading 1 in 1 of 3 and 2 of 3 runs, against 4 of
5 here.

*The section's answer.* A model retrained on a grader's labels for 30 randomly chosen patients per
chunk (20 to train on, 10 to audit), and kept at the shipped device's referral share, improved with
use in ranking and specificity. But in 2 of 5 runs a release lost one or two referable patients
below the floor, so by the reading fixed beforehand it is not shown to do no harm. The dips come
mostly from the referral share not carrying over from the stream to new patients, not from worse
ranking. Label-free
updating did not improve the model: AdaBN cuts sensitivity, em2 and self-training trade
specificity for sensitivity. Grading borderline patients was worse than grading random ones.

**Run.** On the box the code needs this branch's next push (`~/Oculomics` is at 1a3765b; the
rehearsals and the test run used the copy in `~/oc_stream/`, identical to this branch's
`deployment_stream.py`, with outputs in `~/oc_stream/test_stream/`). Then, from `~/Oculomics` on the
login node, one GPU job per seed (13-21 minutes each on the test run):

    SB="-J oc_stream_val -t 3:00:00" bash slurm/submit.sh gpu env PART=val bash run_deployment_stream.sh 0
    for s in 0 1 2 3 4; do SB="-J oc_stream$s -t 3:00:00" bash slurm/submit.sh gpu bash run_deployment_stream.sh $s; done
    .venv/bin/python deployment_stream.py --summarize exp_stream     # once all five have finished

`exp_stream/` holds aggregate tables only (no patient ids, no photos). Copied to the Mac,
`python3 deployment_stream.py --summarize exp_stream --plot` draws one figure per scenario
(sensitivity, specificity and oracle specificity against patients seen); the summary and the plot
need only numpy, pandas and matplotlib.

**Code and tests.** `deployment_stream.py`: the stream, the arms, the guard, the gate, the
retraining, the cutoffs of a released model (`--cutoff`), the summary and `--plot`. The offline
check of the cutoff rules is `cutoff_study.py` (`exp_patient_cutoff/predictions.csv`, validation
rows; a table per scenario). The audit sizing is `audit_power.py` (the same predictions; pairs of
models at a chosen AUROC gap, the gate's acceptance rate per audit size). `run_deployment_stream.sh`:
one run per seed, idempotent, lockbox required. `tests/test_deployment_stream.py` (12),
`tests/test_cutoff_study.py` (3) and `tests/test_audit_power.py` (2) check:

- each scenario holds every patient once, and the step lands where it should;
- the guard is quiet on one clinic (also on small chunks, where plain PSI fires by chance) and
  alarms on a changed one;
- EM recovers a shifted prevalence;
- the pseudo-labels, the borderline pick, and per-patient outcomes equal to `patient_rule`'s;
- the referral-share cutoff (a share reached exactly; the shipped device's own scores give a cutoff
  at or above its threshold; the training patients left out of the pool), the Firth-calibrated cutoff (near 0.85 on
  calibrated scores over 20 seeds, no answer with one class or a backwards slope) and the Weibull
  one;
- fine-tuning trains a copy and leaves the checkpoint alone;
- end to end on a synthetic checkpoint: every arm is the same device as shipped, `frozen` never
  changes, the label counts, the gate's holds and releases (none before the audit holds enough
  referable patients; the deployed cutoff is the referral share afterwards) and the guard's actions,
  every stream patient decided once per arm, the summary, the lockbox exclusion (patients dropped;
  an overlapping held-out split or a wrong fingerprint refused), and `--cutoff calibrated`;
- the cutoff study on synthetic validation scores (every rule reported, the referral share the most
  stable, the validation rows only);
- the power check (the degraded model reaches the requested AUROC gap, a larger audit rejects a
  worse model more often, the validation rows only).

### 10.19 Pre-registration: the frozen recipe on every mBRSET patient (written 4 December 2026, amended 9 December; run 9 December: referable DR pass, IDx-DR's definition fail)

**Why.** The lockbox (§10.16) passed on 55 referable patients: the five-seed means cleared both
targets, but each seed's 95 % interval for sensitivity reached down to 0.77-0.83, the draw was
easier than the old test split, and the target ignored macular edema. This test answers the
first three of those with the data in hand: every labelled mBRSET patient is scored once, by a
model that never trained or tuned on them, with the recipe frozen now. It cannot answer the last
two caveats (a second site, and a prospective clinic study); those need new data.

**The data.** 1,291 mBRSET patients (5,164 photos); 1,287 graded for DR, 299 with referable DR
(ICDR 2 or worse in any photo). 156 have macular edema in any photo; 9 of them have no
referable DR, so IDx-DR's definition ("more than mild DR": ICDR 2 or worse, or edema) gives 308
referable patients.

**Folds.** A new script, `make_cv_splits.py`, seed 20261204, splits the patients into 5 test
folds, stratified on the patient's referable-DR status and edema status, with no patient in two
folds. For each fold, 130 validation patients are drawn from the other four folds (stratified the
same way; the size of every earlier validation split) and the rest train (about 903 patients).
So each fold's run has the lockbox's shape: train about 903, validation 130, test about 258.
The tabletop side is unchanged: the Canon BRSET split `exp_rr_canon/seed<s>/split_tabletop.csv`.
Fingerprints of the five split files go into the addendum below before any training starts.

**Models.** The frozen recipe, nothing changed: arm `mixed` (Canon BRSET train split + phone
photos, phone share 0.5), MobileNetV4-Medium (`timm:mobilenetv4_conv_medium.e500_r256_in1k`) at
512 px, photo-level labels, the epoch by validation photo AUROC, batch 32 and the rest of
`train_phone_ceiling.py`'s defaults, as in the lockbox run's job script. Seeds 0-4 on each fold:
25 runs. The rule is `patient_eye_mean`: each eye's gradable photos averaged, the patient's
score is the worse eye, referred at or above a cutoff placed on that run's validation patients at
the Weibull plotting position for validation sensitivity 0.85. Every test patient is scored by
the five runs of the fold that holds them out.

**Endpoints.** For each seed, sensitivity and specificity are pooled over the five folds (each
patient counted once); the estimate is the mean over the five seeds. The 95 % interval is a
patient bootstrap (2,000 resamples of patients, stratified by fold, the five-seed mean
recomputed each time; percentile interval). A patient with no gradable photo is a retake,
reported, not scored.

1. *Primary: referable DR.* Truth = ICDR 2 or worse in any graded photo. **Pass with
   confidence** if the interval's lower bound is at least 0.85 for sensitivity and at least 0.825
   for specificity.
2. *IDx-DR's definition.* The same referrals (the rule is not changed or re-cut), with truth =
   ICDR 2 or worse or edema in any graded photo. Pass with confidence on the same bounds.

Each endpoint is its own claim and is reported whatever the other shows. Point estimates are
reported beside the bounds, with the per-seed numbers and the seeds meeting both targets.

**Reported, not judged.**

- *Without the development patients.* The recipe was chosen on the old test split (258 patients,
  §10.17 and §10.17.1), so the same numbers are given for the 1,033 other patients. The lockbox
  patients were read once (§10.16); they stay in, and are also given on their own.
- Per fold: sensitivity, specificity, the cutoff and the validation sensitivity it gave.
- The edema head's own per-patient AUROC on the pooled test predictions (no cutoff is placed).

**One look.** The five fold files and the scoring code (`cv_verdict.py`, with tests) are written,
fingerprinted and recorded in a dated addendum here before the first training job. The first
complete set of 25 runs is the result: no rerun, no fold or seed added or dropped, no change of
recipe, rule, cutoff or bar after it. A run that crashes before writing `referral.csv` may be
restarted.

**What to expect.** This bar is harder than the lockbox's. With about 299 referable patients the
interval is about ±0.035 wide, so the point estimate has to reach about 0.885 for the lower bound
to clear 0.85. The two earlier phone test splits gave 0.855 (old test, development data) and
0.891 (lockbox) for this recipe. A failure here would not undo the lockbox pass. It would mean
the recipe's sensitivity is not shown to exceed 0.85 with 95 % confidence, and that is reported
as such. The specificity bound is not expected to bind (0.902-0.920 on those splits, with about
980 non-referable patients).

**Found while building the scorer (4 December, before any fold was built on the box or any model
trained).** The bar above cannot be met as designed. The rule places its cutoff where, on
average, 85 % of new referable patients reach it, so the expected test sensitivity is 0.85
whatever the model's ranking: a perfectly ranking synthetic model scored 0.843 in
`tests/test_cv_verdict.py`. A 95 % lower bound at or above 0.85 then needs luck in where the five
validation splits put the cutoffs, and the interval as specified holds those cutoffs fixed, so it
does not count that luck. The lockbox's 0.891 against its validation target of 0.85 is an example
of that luck. The "what to expect" paragraph above is wrong on this point. On the existing splits,
the obvious amendment trades one bound for the other: at validation target 0.90 the same recipe
gave specificity 0.822 (old test split) and 0.826 (lockbox, five-seed means), so the
specificity bound would fail instead. No amendment is made yet; the folds and the scorer are built
and tested (`make_cv_splits.py`, `cv_verdict.py`, `tests/test_cv_splits.py`, `tests/test_cv_verdict.py`),
and nothing is run until the bar is settled.

**Amendment (9 December 2026, before any fold was built on the box or any model trained).** It
replaces the bar above; everything else in this section stands (folds, recipe, rule, endpoints
1 and 2, the reported items, one look).

- *Pass*, for each endpoint on its own: the mean over the five seeds of the fold-pooled
  sensitivity is at least 0.85 and of the specificity at least 0.825. These are point estimates,
  as on the lockbox, but over every patient once (about 299 referable for endpoint 1, 308 for
  endpoint 2) instead of 55.
- *The 95 % interval is reported, not judged*, and now counts where the cutoffs land: each
  bootstrap resample (2,000) redraws every fold's test patients and every fold's validation
  patients, and re-places each run's cutoff on its resampled validation patients. One resample of
  a fold serves all five seeds.
- *Also reported, not judged:* the same rule placed at validation sensitivity 0.875 and 0.90, so
  the table shows what a higher target would cost in specificity.
- What this claims, if it passes: on every mBRSET patient, scored by models that never saw them,
  the frozen rule meets both targets on average. It does not claim 95 % confidence that
  sensitivity exceeds 0.85; the rule aims at 0.85, so no test of this rule could show that.

Code: `cv_verdict.py` (sha256 5e66728d10cefaad...; the bar, the interval with re-placed cutoffs and the
operating table) and `make_cv_splits.py` (0e1cc3532d2c15af...), with `tests/test_cv_verdict.py` (5) and
`tests/test_cv_splits.py` (4). A further dated addendum, before any training, records both files'
final hashes and the five fold files' fingerprints as built on the lab box from its own label
table and checked against the Mac.

**Addendum: fingerprints (9 December 2026, before any training).** The folds were built on the lab
box from its own label table (`make_cv_splits.py --root <mBRSET> --out-dir ~/oc_cutoff/cv`, off
git like the lockbox file). They were rebuilt on the Mac from the public label table, and all
fingerprints match. Every one of the 1,291 patients is a test patient once (299 referable, 156
with edema). Each fold has 130 validation patients (30 referable) and 902-903 training patients.

| fold | test patients (referable / edema) | sorted test patient ids, SHA-256 | fold CSV, SHA-256 |
|---|---|---|---|
| 0 | 259 (60 / 31) | `a505a36bc72e4506340e839444bfed6abab9eeb7326afb56b6a349cd18f40832` | `97a39c2c004fa055e340cb9513ce7b9052393059f911cb4c1ab088a8dd03a4ec` |
| 1 | 258 (60 / 31) | `f2e80817e6265ef3463e3e7a6eae9e36a696183f229cab72058362ffbad70fde` | `3c7eb88331cab9f622dad55923c3fcac19b6e82f4bd1a72e936f9c31ea4c72df` |
| 2 | 258 (59 / 31) | `89fcab10f7a6534841b9b55cc8cd3f3186d734870f124792e9cde0074e31ba1a` | `b3b20c83f4c52aa403a28dcc3eccfb13fbc7113c716ee9c31e5e39a36c3c5c3e` |
| 3 | 258 (60 / 32) | `9c52f89eaad6302f28a40728b7c6f72d779620be09f6abf459ec6732074f77d4` | `e00e94e106517b2388b614b1f4a414706572b9306e58f9f48af008b08b727ed1` |
| 4 | 258 (60 / 31) | `4848cf9adc4f18ae2274ce69c9f640a62ba6aec87d1400ad456792b68a7bdab2` | `23cf8bbac1df30faf4e1a5f9c3c0a8f6833b2f675c5e5177a872de7f3164e2a2` |

Combined SHA-256 of the five fold CSVs: `9319ebb0bec3555441749fae682a112f30de13ae896428430ff31047cdf71023`.

Code, full SHA-256:

- `cv_verdict.py`: `5e66728d10cefaadb2524e58b0229c54cfb2b47d568d73e130b706be969bcd8a`
- `make_cv_splits.py`: `0e1cc3532d2c15af1ba65dc21dea7b5439454740475d7f9e8db271dc2be3dcca`
- The trainer is the lockbox's, unchanged: `train_phone_ceiling.py`,
  `2c76337bd110afc1463f6512f37275f8286e79f8261daf85017f2763846633e6`, the same file
  `lockbox.sbatch` checked.
- `patient_cutoff.py` (re-scoring): `ac84a6d75dbb78ed781082393b982e4f5a78ae9ce6f7efc5d530a84659633d83`.
- Every module the trainer imports is the code the lockbox ran. The box checkout moved from
  `1a3765b` to `f51afb4`. Between them the trainer's imports differ only in `patient_cutoff.py`
  and the trainer itself, both byte-identical to the copies the lockbox loaded first. The other
  changes are new scripts, and `phone_sim.py`, which arm `mixed` does not import.

The job scripts are on the box, off git, as the lockbox's were:

- `~/oc_dev/cv.sbatch` (`fc2368f8ab2e75779839fc8602804b3736ab9ade5bffc6377b3ed90c69c32b07`):
  array 0-24, with fold = i / 5 and seed = i mod 5. It uses `lockbox.sbatch`'s flags with only
  the fold's `--split-file` changed. It checks the fold file's and the trainer's SHA-256 before
  training, and skips any run that already has `referral.csv`. Output goes to
  `exp_cv_mixed/fold<k>/seed<s>/`.
- `~/oc_dev/cv_score.sbatch` (`5425d70668570cffce385e96919f4eb24391d69b51819a227e281cb76aa98978`):
  it starts only after all 25 runs succeed. It runs `patient_cutoff.py` once per fold, checked
  against each run's `referral.csv`, pools the five folds' photo predictions into
  `exp_cv/predictions.csv`, and then runs `cv_verdict.py` once, writing `exp_cv/cv_verdict.txt`.

**Result of the one look (9 December; array 5199182, scoring job 5199183).** All 25 runs finished
on the first submission: none was restarted, and no fold or seed was added or dropped. Each run
checked its fold file's and the trainer's SHA-256 before training, and the scoring job checked
`patient_cutoff.py`'s and `cv_verdict.py`'s. The checks passed. The re-scored test photos matched
what each run saved (5,164 photos, largest difference 2.4e-7), and the stored photo cutoffs were
reproduced (6.0e-8). In 25/25 runs the photo rule's patient counts equal the run's `referral.csv`.
Training took 20-65 minutes per run; the chosen epochs were 6-20 (early stop after 8 epochs
without a validation gain). 1,285 patients were scored (257 per fold). The other 6 had no
gradable photo and are retakes. All 299 referable patients are among those scored.

*Endpoint 1, primary (referable DR): mean sensitivity 0.854, mean specificity 0.900. Pass* (the
bars were 0.85 and 0.825).

*Endpoint 2 (IDx-DR's definition, referable DR or edema): mean sensitivity 0.844, mean specificity
0.904. Fail, on sensitivity.*

Reported, not judged:

- Per seed, endpoint 1, patients TP / FN / FP / TN (299 referable, 986 not): 256/43/112/874,
  256/43/91/895, 253/46/84/902, 257/42/94/892, 255/44/111/875. Sensitivity 0.846-0.860,
  specificity 0.886-0.915. 4/5 seeds meet both targets; seed 2 misses at 0.846.
- Endpoint 2 uses the same referrals, so it differs only in the 9 patients who have edema without
  referable DR. Each seed referred 3-6 of them (mean 4.4). Per seed, TP / FN / FP / TN (308 and
  977): 260/48/108/869, 261/47/86/891, 256/52/81/896, 261/47/90/887, 261/47/105/872. Sensitivity
  0.831-0.847, 0/5 seeds meet both targets. A pass needed a mean of 262 referred out of 308; the
  runs referred 259.8, about two patients short. Under the one-look rule the cutoff is not re-cut
  for this endpoint.
- The 95 % intervals (2,000 resamples; cutoffs re-placed on each resampled validation split) are
  sensitivity 0.759-0.898 and specificity 0.803-0.958 for endpoint 1, and 0.745-0.890 and
  0.808-0.960 for endpoint 2.
- With the cutoffs held fixed, "What to expect" put the sensitivity interval at about ±0.035; the
  extra width is where the cutoffs land. Every fold's cutoff gave validation sensitivity
  26/30 = 0.867, yet the fold-mean cutoffs ranged from 0.115 to 0.523. Per fold, endpoint 1, mean
  of five seeds:

  | fold | sensitivity | specificity | cutoff |
  |---|---|---|---|
  | 0 | 0.860 | 0.969 | 0.460 |
  | 1 | 0.827 | 0.970 | 0.523 |
  | 2 | 0.888 | 0.820 | 0.115 |
  | 3 | 0.810 | 0.923 | 0.447 |
  | 4 | 0.887 | 0.820 | 0.221 |

  Across folds the operating point moved by about ±0.04 in sensitivity and ±0.08 in specificity,
  and the two folds with the lowest cutoffs (2 and 4) have the highest sensitivity and the lowest
  specificity. Fold-to-fold differences in the test patients add to this spread.
- As the 4 December note predicted, the pooled test sensitivity sits at the rule's aim (0.854
  against 0.85). It is not the lockbox's 0.891. Part of the lockbox's margin was its draw of 55
  patients, as §10.16 said. Scored by the cross-validation models, the 257 lockbox test patients
  give 0.895 / 0.905 (5/5 seeds). Those patients include no edema-only patient, so both endpoints
  give the same numbers there.
- The same rule at higher validation targets, mean sensitivity / specificity (seeds meeting both):

  | validation target | endpoint 1 | endpoint 2 |
  |---|---|---|
  | 0.875 | 0.882 / 0.852 (4/5) | 0.873 / 0.856 (4/5) |
  | 0.90 | 0.898 / 0.809 (1/5) | 0.890 / 0.813 (1/5) |

  At 0.875 both endpoints clear both targets. That is not a pass, because 0.85 was the registered
  target, but 0.875 is the target to register for any next test.
- Without the development patients (1,028 patients; 244 referable for endpoint 1, 252 for
  endpoint 2): endpoint 1 0.861 / 0.908 (5/5 seeds), endpoint 2 0.850 / 0.912 (3/5).
- The edema head's per-patient eye-mean AUROC on the pooled test predictions is 0.974 (mean of
  five seeds). The referral rule does not use it.

What this shows: on every mBRSET patient, scored by models that never saw them, the frozen rule
meets both IDx-DR targets on average for referable DR. It does not show 95 % confidence that
sensitivity exceeds 0.85; the amendment says no test of this rule could. Under IDx-DR's own
definition the rule falls about two patients short, because it refers on the DR score alone. The
edema head ranks those patients well, but a rule that uses it is a new recipe and needs a new
registration.

The summaries are in `exp_cv/` on the Mac (`cv_verdict.txt`, `cv_verdict.csv`,
`cv_verdict_folds.csv`, `checks.csv`; ignored by git). The pooled photo-level `predictions.csv`
stays on the lab box.

### 10.20 DRAFT pre-registration: the frozen models on Messidor-2, the once-only external test (drafted 10 December 2026, target set 11 December; not registered, no Messidor-2 photo scored)

*Status: draft. It is registered by a dated addendum committed with the hashes below, after the
steps marked "before registration" are done. Until then any part may change.*

**Why.** The cross-validation (§10.19) passed for referable DR (0.854 / 0.900) and failed IDx-DR's
definition by about two referred patients (0.844 / 0.904). At validation target 0.875, reported
and not judged, both endpoints cleared both targets (0.882 / 0.852 and 0.873 / 0.856). Every
mBRSET patient has now been a test patient, so the next test needs data that no part of the
build has touched. Messidor-2 is that data. The frozen recipe trains only on BRSET Canon and
mBRSET, `train_retinareach.py` refuses Messidor-2 (`ONCE_ONLY_DATASETS`), and the once-only
ledger (`external_test_ledger.json`) has no entry on the Mac or on the box. It answers the caveat §10.19 left open, a second site: French patients,
a Topcon TRC NW6 tabletop camera that no run trained on, and an independent adjudicated
reference standard. It does not test the handheld camera; that claim still rests on mBRSET.
This plan replaces the Messidor-2 look planned in §10.8-10.9 (the `ck_rr_canon` checkpoints
with test-time calibration), which was never run; those models were superseded by the frozen
recipe.

**Already seen, before registration.**

- The box holds a repackaged copy (`/data/users4/nshaik3/Datasets/Messidor2`). Its label file
  `messidor_data.csv` (SHA-256 `5ddc3facb6677851758a407b6a85a8940e2f3a777400029529774a8dd057d4cb`)
  has columns `id_code, diagnosis, adjudicated_dme, adjudicated_gradable`: Krause et al.'s
  adjudicated grades (Ophthalmology 2018;125:1264-72). The images are 1,744 PNGs cropped to
  the field of view and resized to 512 x 512; the 4 photos adjudicated ungradable are missing
  (1,748 in the release). There is no exam pairing, so each photo loads as its own patient.
- Photo-level label counts, read on 10 December to size the test (no model output): ICDR
  0/1/2/3/4 = 1,017 / 270 / 347 / 75 / 35. 457 photos have referable DR and 151 have DME, 8 of
  them without referable DR. Patient-level counts need the pairing.
- The 25 cross-validation runs' scores on mBRSET (§10.19) are opened. Here they are used only
  for development (Step 1).
- Confirmed by the author on 11 December 2026: no Messidor-2 performance number from any model
  in this project has been seen. The once-only ledger has no entry, and every script in the
  project refuses Messidor-2.

**Data (needs the author).** The official release from ADCIS (free for research and teaching
under its licence; 874 exams, 1,748 photos). It has full-resolution originals (Messidor-Original:
529 exams, PNG; Messidor-Extension: 345 exams, JPG) and the spreadsheet that pairs each exam's
two photos. Patients are exams, from that spreadsheet. Labels are the Krause file above, joined
by image id. If the originals cannot be had, the 512 px copy is used with the official pairing.
That choice is recorded before registration, never after a score exists.

**Models.** The 25 cross-validation checkpoints `ck_cv_mixed/fold<k>/seed<s>.pt`, unchanged:
no retraining, and no calibration on Messidor-2 (no AdaBN, no threshold re-set from its photos).
The device ships with its cutoff. Each run keeps its own 130 mBRSET validation patients (about 30
referable) and their saved scores, `exp_cv_mixed/fold<k>/seed<s>/predictions_val_mixed.csv`
(`p_dr_referable`, `p_edema`). Photos are scored by the trainer's evaluation path, as
`patient_cutoff.rescore` does (`build_from_checkpoint`, `MultiTargetDataset`, crop to the field
of view, 512 px, deterministic). That path reproduced the runs' own test scores to 2.4e-7.

**The rule. Step 1 picks one of two by a criterion fixed here.**

- *A, DR only.* `patient_eye_mean` on `p_dr_referable`: each eye's gradable photos averaged,
  the worse eye. Referred at or above a cutoff at the Weibull position for validation
  sensitivity 0.85 on the run's validation patients, truth = referable DR. This is §10.19's
  primary rule.
- *B, either finding.* Each eye's gradable photos averaged for each head. The eye's score is
  the larger of its mean DR score and its mean edema score, and the patient's is the worse eye.
  The cutoff is at validation sensitivity 0.85 with truth = referable DR or edema. It targets
  the edema-only patients that rule A missed in §10.19.
- *Step 1, development, before registration.* On §10.19's out-of-fold scores, all 1,285 scored
  patients, pooled as `cv_verdict.py` pools them, compute both rules at the target. Adopt B if its
  endpoint-2 mean sensitivity is higher than A's and its mean specificity is at most 0.010
  lower; otherwise adopt A. Both rules' Step 1 numbers go into the addendum as development
  results.
- *Check first.* Rule A, computed by the new code on those scores, must reproduce §10.19's
  published rows at 0.85 and 0.875 (for example 0.854 / 0.900 and 0.844 / 0.904 at 0.85) before
  Step 1 is read.
- *Target: 0.85, the author's choice (11 December 2026).* The draft proposed 0.875. Its reason:
  the rule places its cutoff so that test sensitivity comes out near its target, so 0.85 leaves
  no margin over the bar. On mBRSET, rule A at 0.85 fell just short for IDx-DR's definition
  (0.844 / 0.904), while 0.875 cleared both targets (0.873 / 0.856). The camera atlas (§10.21)
  points the other way for a tabletop camera, and Messidor-2 is one. On BRSET's Nikon camera,
  cutoffs placed on phone patients over-referred (rule A at 0.85: 0.956 / 0.863; at 0.875:
  0.962 / 0.832). Runs meeting both targets fell from 20 to 16 of 25 at 0.875. So the extra
  margin bought little sensitivity and spent the specificity margin. On DDR, sensitivity fell
  well short of 0.85 at either target. Rule A at 0.875 is reported, not judged.

**Endpoints.** Per patient (exam). A patient with no gradable photo is a retake, reported and not
scored. Every run scores every Messidor-2 patient; there are no folds on Messidor-2.

1. *Primary, IDx-DR's definition.* Truth = ICDR 2 or worse, or DME, in any gradable photo.
   **Pass** if the mean over the 25 runs of sensitivity is at least 0.85 and of specificity at
   least 0.825.
2. *Secondary, referable DR.* Truth = ICDR 2 or worse. The same bar, as its own claim, reported
   whatever the primary shows.

**Reported, not judged.**

- 95 % intervals from 2,000 bootstrap resamples of Messidor-2 patients and of each run's
  validation patients, with each cutoff re-placed (as §10.19's amendment).
- Per run, and the number of runs meeting both targets.
- Rule B at 0.85 (not adopted in Step 1), and rule A at 0.875 (the draft's target), on the same
  scores.
- The patient-level AUROC of the rule's score (ranking, no cutoff), mean over runs.
- Messidor-Original and Messidor-Extension separately.
- Precedent, not a bar: IDx-DR on Messidor-2 reached sensitivity 96.8 % (95 % CI 93.3-98.8) and
  specificity 87.0 % (84.2-89.4) for referable DR (Abràmoff MD et al., Invest Ophthalmol Vis
  Sci 2016;57:5200-6). Its reference was three retina specialists, not the Krause adjudication,
  and the device was built for tabletop photos.

**One look.**

- Before any Messidor-2 photo is scored, a dated addendum is committed and pushed with: the rule
  Step 1 chose and both rules' Step 1 numbers; the patient counts after pairing (labels only);
  and the SHA-256 of the 25 checkpoints, of `external_cutoffs.csv` (each run's cutoff, written
  from its saved validation scores), of the scoring code and its tests, and of the image list,
  the pairing sheet and the label file.
- The look goes through `score_once.py`'s ledger: it is opened before any score exists, and a
  completed look at `messidor2` refuses every later run. Within the run, every photo is scored
  and the predictions file's SHA-256 is written to the ledger before the label file is read.
- No rerun, and no change of rule, cutoff, model, data or bar afterwards. A crash before the
  verdict is printed may be retried, with the same checkpoints only.

**What to expect.** Each cutoff is placed on phone photos and applied to photos from a tabletop
camera none of the runs saw, so a camera shift can move the operating point either way. The
closest evidence is BRSET's tabletop test photos: there the runs' phone-placed photo thresholds
kept sensitivity near 0.9 (run fold 0 / seed 0: 0.895 / 0.979, photo level), but that was BRSET's
own camera, country and graders. A fail would not undo the mBRSET result. It would show that
the operating point does not carry to a new site and camera without recalibration, which is a
deployment finding and would be reported as one. *[Before registration: the patient counts and
the sampling width of sensitivity at that count.]*

**What this would claim, if it passes.** At a second site, on a camera and population the models
never saw, against an independent adjudicated reference, the frozen models with cutoffs set on
phone patients meet both IDx-DR targets on average for IDx-DR's definition. It would not show
handheld performance outside Brazil; that needs new handheld data.

**Before registration, in order.**

1. The author obtains the ADCIS release. (The "already seen" line was confirmed on 11 December
   2026, and the target was set to 0.85 the same day.)
2. Code and tests:
   - `external_once.py` (done, commit 0d06303; `tests/test_external_once.py`, 13). It has
     three commands:
     - `counts` reads labels and pairing only.
     - `manifest` hashes everything the look uses, and checks that the frozen cutoffs are
       reproduced from the runs' validation scores.
     - `look` re-verifies every hash and opens `score_once.py`'s ledger. It re-scores 64 mBRSET
       photos against the runs' saved scores. It then scores every photo through the trainers'
       evaluation path (`camera_atlas.score_frame`: `build_from_checkpoint`,
       `MultiTargetDataset`, field-of-view crop, 512 px, deterministic) from a table with no
       label values. It writes the predictions and enters their SHA-256 in the ledger, and only
       then reads the label file.
   - Dress rehearsal, 11 December (box job 5219743, a throwaway ledger, not Messidor-2): 40 DDR
     photos posed as 20 exams. Counts, manifest (cutoffs reproduced to 1e-16), preflight, the look
     and the refusal of a second look all ran. The scores matched the camera atlas's own DDR
     scores to 4.2e-6, and the mBRSET check to 3.5e-6 (tolerance 1e-5; an H100, where earlier runs
     gave 3e-8).
   - `external_cutoffs.py` (done, commits 04ee498 and 949fac0): each run's cutoff from its saved
     validation scores, plus Step 1.
   - Tests:
     - §10.19's rows are reproduced (`tests/test_external_cutoffs.py`).
     - Exam pairing in long and wide sheets, and photos matched by name.
     - The scoring table carries no label value.
     - Retakes, and the truths of both endpoints.
     - Both rules, and the verdict arithmetic.
     - Any changed hash refuses the look before the ledger is touched.
     - A completed look refuses a second one, and a crashed look may be retried.
     - Predictions are hashed before labels are read.
3. The check, then Step 1. The rule is chosen. (Done 11 December: rule A, at either target.)
4. The addendum is committed and pushed. Then the look: one GPU, 25 checkpoints x 1,748 photos,
   minutes.

Commands, once the ADCIS release is on the box (from `~/Oculomics` at the registered commit):

```
python external_once.py counts --images <M2 images> --pairing <ADCIS sheet> --labels messidor_data.csv
python external_once.py manifest --images <M2 images> --pairing <ADCIS sheet> --labels messidor_data.csv \
    --checkpoints 'ck_cv_mixed/fold*/seed*.pt' --cutoffs exp_external/step1_t085/external_cutoffs.csv \
    --cutoffs-all exp_external/step1_t085/cutoffs_all.csv --cv-predictions exp_cv/predictions.csv \
    --runs . --mbrset-root /data/users4/nshaik3/Datasets/mBRSET --out exp_external/manifest.json
#   -> the addendum: the counts, the manifest's SHA-256, the pairing and label hashes; commit, push
python external_once.py look --manifest exp_external/manifest.json --manifest-sha256 <sha> --preflight
python external_once.py look --manifest exp_external/manifest.json --manifest-sha256 <sha>
```

Who runs what (the author's decision, 11 December 2026): Claude prepares everything up to and including the
preflight (counts, manifest, the addendum with the manifest's hash, the push, `look --preflight`) and stops
there. The look itself, the last command above, is run by the author.

**Step 1, run 11 December 2026 (development; `external_cutoffs.py`, commit 04ee498).** The check
passed: rule A, recomputed by the new code from §10.19's out-of-fold scores, reproduced the
published rows to 0.00003. Mean over seeds of the fold-pooled rates, 1,285 scored patients (299
referable for endpoint 1, 308 for endpoint 2), sensitivity / specificity (seeds meeting both):

| rule | target | endpoint 1 (referable DR) | endpoint 2 (IDx-DR's definition) |
|---|---|---|---|
| A, DR only | 0.85 | 0.854 / 0.900 (4/5) | 0.844 / 0.904 (0/5) |
| A, DR only | 0.875 | 0.882 / 0.852 (4/5) | 0.873 / 0.856 (4/5) |
| B, either finding | 0.85 | 0.870 / 0.881 (5/5) | 0.861 / 0.885 (3/5) |
| B, either finding | 0.875 | 0.888 / 0.841 (4/5) | 0.881 / 0.846 (4/5) |

*Decision: rule A.* At 0.875, B raised endpoint-2 sensitivity by 0.0085 (0.8727 to 0.8812) and
lowered specificity by 0.0101 (0.8557 to 0.8456), just past the 0.010 allowed. The call is on a
knife edge and is recorded as such; the criterion is applied as written. Reported, not judged: B
at 0.85 meets both targets on endpoint 2 (0.861 / 0.885), which A at 0.85 does not. Each run's
frozen rule-A cutoff at 0.875 is in `exp_external/step1/external_cutoffs.csv` on the box (25 runs).

*Target set to 0.85; Step 1 rerun at 0.85, 11 December 2026 (`external_cutoffs.py --target 0.85`,
commit 949fac0).* The check passed again (0.00003), and the rates are identical to the table
above. The criterion again picks rule A. B would raise endpoint-2 sensitivity by 0.0175 (0.8435
to 0.8610) and lower specificity by 0.0186 (0.9038 to 0.8852), beyond the 0.010 allowed. So the
rule does not depend on the target. Rule A at 0.85 is §10.19's primary rule. The frozen cutoffs
are rule A at 0.85: `exp_external/step1_t085/external_cutoffs.csv` on the box (25 runs; SHA-256
`5d10129039297f1b38852ec065ca54fc56f6478afc597ca119ad02594acc58a6`). The 0.875 file in
`exp_external/step1/` is superseded.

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
to 2.7e-8, and the analysis recomputed §10.19's primary result exactly (0.8542 / 0.9002). DDR and APTOS have no patient ids and are scored photo by photo. Each run keeps its shipped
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
registering. The author chose 0.85 on 11 December (§10.20).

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

**A tool for a new site: `site_calibrate.py` (11 December; `tests/test_site_calibrate.py`, 11).** It applies
the certification rule (version 2) to one site's real graded sample instead of a simulation. The input is one
device score (rule A) and one grade per randomly sampled patient. The output is the guaranteed cutoff and a
decision:
- **CERTIFIED:** P(sensitivity >= 0.85) >= 0.90, and specificity >= 0.825 at 90 % confidence.
- **GRADE MORE:** fewer than 15 referable patients; or a specificity bound short only for want of
  non-referable patients, with how many more are needed; or a guarantee still too coarse at this many
  referable patients, with its schedule.
- **NOT CERTIFIABLE:** only when specificity at the sample's own 85 %-sensitivity point is confidently (90 %
  upper bound) below 0.825.

The first version declared failure on the observed specificity alone. Worked examples on real atlas scores
caught it: Nikon and DDR at 200 graded patients were refused, yet certified at 400. So the refusal now
requires that upper bound.

Worked examples (one device, fold 0 / seed 0, one random sample each; sensitivity / specificity on the
site's other patients):

| Camera | 200 graded | 400 graded | Shipped cutoff |
|---|---|---|---|
| BRSET Nikon | grade more (15 referable, one scoring low) | certified: 0.961 / 0.891 | 0.954 / 0.903 |
| APTOS | certified: 0.912 / 0.905 | certified: 0.878 / 0.913 | 0.986 / 0.835 |
| DDR | grade more | certified: 0.849 / 0.885 | 0.667 / 0.979 |

The DDR certification misses sensitivity by 0.001, which falls inside the guarantee's 10 % risk. The 0.20
bound covers a single decision, and each "grade more and rerun" is another look: a site should fix its sample
size in advance or count reruns against the error budget.

**Planned looks (11 December, evening).** The tool's own "grade more" answer invites a rerun, and each rerun
is another chance to certify a failing camera. `site_calibrate.py --plan 200,400,800 --look k` now lets a
site declare its looks before grading: each look spends an equal share of the budget (delta_sens / K and
delta_spec / K, Bonferroni), the site stops at the first CERTIFIED or NOT CERTIFIABLE, and the last look
answers NOT CERTIFIED instead of "grade more". The union bound then covers every look together, so
P(certified at any look while failing a target) <= 0.20 still holds, provided the look points are fixed in
advance (or depend only on how many referable patients have been graded). A third of the budget needs 21
referable patients per look instead of 15. Without `--plan` the tool makes one decision, as before.

*Simulation, fixed before it ran* (`camera_atlas.py sequential`, `SEQUENTIAL_CONFIGS`; seed 20261215, 200
draws per run, the 25 runs, every atlas dataset; judged on the patients not graded):
- tabletop datasets: fixed 200, 400 and 800 (one look each), plan 400/800, plan 200/400/800, and "naive"
  200/400/800 (the one-look rule rerun at each look, delta 0.10 every time);
- the phone (257 patients per run): fixed 100 and 200, plan 100/200, naive 100/200.
Reported, not judged: how often sites are certified, certified while failing (mean and worst run), refused
as not certifiable, and how many patients they grade. Questions: how far the naive rerun raises false
certification above the planned version, and what the three-look plan costs or saves against a fixed 800.
Added the same evening, also before it ran: a phone site of the whole cohort (`--phone-pooled`): for each
seed, the five folds' test patients stacked (1,291 patients, each scored by the run that held it out), all
nine configurations, 1,000 draws per seed. It mixes five models' score scales in one pool, which can only
blur the ranking. It answers last night's open point, that a 257-patient phone site was too small to judge
the protocol.
A check added after the pooled phone's result and before it ran (`--with-replacement`): with a fixed 800
of the 1,285 pooled phone patients graded, 0.194 of sites were certified while failing, against 0.20
promised (worst seed 0.213). Judged on the ~113 referable patients left, a cutoff that meets the targets can
measure below them by chance, so that number mixes real failures with judging noise. The check draws each
site's patients with replacement and judges every cutoff on the whole pool, which is then the site's
population exactly. Same configurations and seed: every atlas dataset at 200 draws per run, the pooled phone
at 1,000 per seed.

*Result* (jobs 5219941 and 5219952 as declared; the check, jobs 5219971 and 5219972). "False" = certified
while failing a target, the quantity the 0.20 bounds. *Judged on the rest* is the declared measure, on the
patients not graded; *exact* is the check's, the whole pool as the site's population. Atlas datasets: mean
over the 25 runs, 200 draws each; the pooled phone: mean over the 5 seeds, 1,000 draws each.

| site | configuration | certified | false, judged on the rest (worst run) | false, exact (worst run) | patients graded, mean |
|---|---|---|---|---|---|
| APTOS | fixed 800 | 1.000 | 0.111 (0.165) | 0.082 (0.135) | 800 |
| | plan 400/800 | 1.000 | 0.048 (0.080) | 0.036 (0.055) | 408 |
| | plan 200/400/800 | 1.000 | 0.027 (0.050) | 0.027 (0.055) | 294 |
| | naive 200/400/800 | 1.000 | 0.081 (0.120) | 0.074 (0.110) | 228 |
| Nikon | fixed 800 | 0.954 | 0.095 (0.130) | 0.057 (0.090) | 800 |
| | plan 400/800 | 0.889 | 0.045 (0.105) | 0.031 (0.055) | 625 |
| | plan 200/400/800 | 0.828 | 0.028 (0.075) | 0.019 (0.045) | 658 |
| | naive 200/400/800 | 0.966 | 0.085 (0.120) | 0.064 (0.125) | 500 |
| DDR | fixed 800 | 0.657 | 0.093 (0.150) | 0.094 (0.125) | 800 |
| | plan 400/800 | 0.514 | 0.065 (0.090) | 0.052 (0.080) | 710 |
| | plan 200/400/800 | 0.411 | 0.052 (0.075) | 0.047 (0.080) | 713 |
| | naive 200/400/800 | 0.696 | 0.136 (0.195) | 0.122 (0.170) | 565 |
| phone, whole cohort (1,285) | fixed 800 | 0.848 | 0.194 (0.213) | 0.085 (0.097) | 800 |
| | plan 400/800 | 0.659 | 0.129 (0.148) | 0.052 (0.067) | 695 |
| | plan 200/400/800 | 0.523 | 0.112 (0.128) | 0.041 (0.048) | 685 |
| | naive 200/400/800 | 0.849 | 0.185 (0.217) | 0.099 (0.107) | 522 |

(Certified and graded are from the declared runs. Drawing with replacement certified within 0.03 of them
everywhere except the pooled phone's fixed 800 and naive rows, 0.749 and 0.757. The 100/200 configurations
and the single phone fold are in `exp_atlas/sequential*/sequential.txt` on the box.)

- **The bound held everywhere.** Judged exactly, no configuration on any dataset certified a failing site more
  than 0.122 of the time on average (DDR, naive), against 0.20.
- **The pooled phone's 0.194 was judging noise.** The same sites judged on the whole pool fail 0.085 of the
  time (worst seed 0.097). Judged on the ~113 referable patients left after grading 800, a cutoff that meets
  0.85 can measure below it by chance. Where the pool is large (DDR, 11,700 patients left) the two measures
  agree.
- **The naive rerun is the risk the plan removes.** Rerunning the one-look rule at every look gives 2.4 to 3.4
  times the three-look plan's false certifications, judged exactly (DDR 0.122 against 0.047; its worst run
  0.170). The extra certifications it buys are partly false ones.
- **The planned version is conservative.** Its false certifications stayed at or below 0.052 judged exactly,
  against 0.20 allowed, because the Bonferroni split ignores that the looks share patients.
- **No plan dominates.** Against a fixed 800, the three-look plan stops early where the camera has headroom
  (APTOS: always certified, after 294 patients on average instead of 800) and pays where it does not: Nikon 83 %
  against 95 %, DDR 41 % against 66 %, the phone 52 % against 85 %. Two looks (400/800) sit in between (Nikon
  89 % after 625 patients, the phone 66 % after 695). The choice is grading against the chance of
  certification, and it is the site's to make before grading.
- **Default plan: 400/800 (the author's choice, 11 December 2026).** Against a fixed 800 it cuts the false
  certifications judged exactly by 39-56 % (Nikon 0.031 against 0.057, the phone 0.052 against 0.085) and grades
  625-710 patients on average on the cameras that need the second look, at the price of some certifications
  (Nikon 89 % against 95 %, the phone 66 % against 85 %). `site_calibrate.py` uses it unless told otherwise:
  `--look 1` after 400 graded patients, `--look 2` after 800; `--plan none` makes a single decision.
- **The phone can now be judged.** On a phone site of the whole cohort (1,285 patients: the 1,291 less the 6
  with no gradable photo; pool AUROC 0.942-0.953 by seed), a fixed 800
  graded certifies 75-85 % of sites, and 89 % of the certified ones meet both targets, judged exactly. That is
  harder than Nikon or APTOS (the phone's oracle specificity is 0.918), but it works. Last night's single fold
  (257 patients) was too small, as the report said: its worst runs' 0.25-0.33 "false" were judging noise too.
- The fixed rows reproduce last night's version-2 table (Nikon 400 / 800: 64 % / 95 % both times; DDR 39 % /
  66 %).

**Does the device need its own quality gate? (11 December, evening; `camera_atlas.py gating`, job 5219950;
development, no bar.)** Every evaluation so far let only the photos the graders called gradable count. A
device has no graders. This asks what changes when every photo counts (no gate), at each run's shipped
cutoff (mean over the 25 runs):

| | patients scored | AUROC | sensitivity / specificity | referred |
|---|---|---|---|---|
| phone, graders' gate | 257.0 | 0.947 | 0.854 / 0.900 | 0.275 |
| phone, every photo | 257.4 | 0.945 | 0.852 / 0.892 | 0.281 |
| Nikon, graders' gate | 2,800 | 0.978 | 0.955 / 0.862 | 0.191 |
| Nikon, every photo | 2,997 | 0.980 | 0.964 / 0.841 | 0.212 |
| Nikon, every photo, the same 2,800 patients | 2,800 | 0.980 | 0.962 / 0.842 | 0.210 |

- On the phone the graders' gate barely matters. Of the ~58 photos per test fold they called ungradable,
  about 53 carry no DR grade; counting them costs 0.008 specificity.
- On Nikon 19 % of photos are ungradable, and 197 patients (7 %) have no gradable photo. Counting every photo
  scores those patients and costs 0.021 specificity, with sensitivity up 0.009 (0.020 on the same patients).
- The DR score hardly separates ungradable photos from gradable ones (AUROC among non-referable photos 0.65 on
  the phone, from about 5 per fold, and 0.52 on Nikon). The artifact-resilient training seems to have done its
  job: without a gate the device degrades by 0.01-0.02 specificity, not more.
- So a learned quality gate (the cross-camera report's next step 4) can win back at most about 0.02 specificity
  on these cameras. Its real job would be to ask for retakes, which the graders' gate did for 7 % of Nikon
  patients. It is not trained here.

**Can the device tell that it is on an unfamiliar camera? (11 December, evening; `camera_novelty.py`,
`tests/test_camera_novelty.py` 4; design fixed before it ran.)** The cutoff does not travel, so a new camera
needs the site protocol. A device that notices an unfamiliar camera could ask for calibration itself, and
notice when a calibrated site's camera changes (the cross-camera report's idea 1). Method: each fold's
seed-0 network embeds photos with its trunk; a Gaussian (Ledoit-Wolf covariance) is fitted to that fold's
own training photos (phone, and 3,000 Canon training photos drawn at random); a photo's novelty is its
Mahalanobis distance. A photo is flagged above the 99th percentile of the fold's validation photos (phone
and Canon), so about 1 % of familiar photos are flagged by construction. A site is flagged when the median
distance of its first 10 or 25 photos exceeds the 99th percentile of that median over 2,000 validation
sites. Judged on each fold's held-out phone and Canon test photos (familiar) and on BRSET Nikon, DDR and
APTOS (unfamiliar; 3,000 photos each from DDR and APTOS, drawn at random); seed 20261216. Reading fixed
beforehand: useful as a trigger if, at 25 photos, familiar sites are flagged at most 2 % of the time and
every unfamiliar camera at least 90 %, in every fold. Nikon is the hard case: same dataset, clinic and
graders as the Canon, a different camera.

*Result* (job 5220014; mean over the 5 folds, lowest fold in brackets):

| photos from | median distance | photos flagged | AUROC against familiar photos | sites flagged, 10 photos | sites flagged, 25 photos |
|---|---|---|---|---|---|
| phone, held out (familiar) | 33.6 | 0.011 | | 0.029 | 0.026 |
| Canon, held out (familiar) | 31.0 | 0.007 | | 0.002 | 0.001 |
| BRSET Nikon | 38.4 | 0.007 | 0.687 | 0.080 (0.006) | 0.335 (0.019) |
| DDR | 36.9 | 0.010 | 0.659 | 0.137 (0.066) | 0.282 (0.060) |
| APTOS | 48.6 | 0.028 | 0.732 | 0.528 (0.422) | 0.720 (0.590) |

- **It fails the reading on both counts.** At 25 photos, familiar phone sites were flagged 2.6 % of the time
  (above 2 %), and the unfamiliar cameras 28-72 % (below 90 %; one fold flagged 2 % of Nikon sites).
- **The trunk barely sees the camera.** Photo by photo, the distance separates unfamiliar from familiar
  photos with AUROC 0.66-0.73, and unfamiliar photos are hardly more often outliers than familiar ones
  (0.7-2.8 % flagged, against 0.7-1.1 %). Their typical distance is a little larger, which only shows when 25 photos are
  pooled.
- **Reading.** The trunk was trained with augmentations that mimic acquisition faults (colour, blur,
  occlusion), and its embedding of a fundus photo hardly depends on which camera took it. That fits the
  atlas: the ranking travels. The cutoff moves anyway, so the shift is in how the scores are calibrated,
  which this distance does not see. Detecting a new camera would need a different signal; untested here:
  image statistics such as colour and field-of-view shape, or a supervised camera probe (the trunk's
  phone/tabletop probe called 0.997 of real phone photos handheld, but it knows only the cameras it was
  trained on). Until then a site's camera has to be declared, not detected.

**Does a better ranking buy certifications? (11 December, late evening; `camera_atlas.py devices`; design
fixed before it ran.)** Under the shipped cutoff, ensembles and test-time augmentation nudged the ranking and
left the operating point where it was. With the cutoff set at each site, a better ranking should instead show
up as more certified sites and higher specificity at the certified cutoff. Devices: one model; its fold's
seed ensemble (the mean of five models' photo scores, 5 forward passes per photo); test-time augmentation
(the four training flips, 4 passes); both (20 passes). Each runs the default plan (400/800) on the phone
(whole cohort: 5 seeds for the single model, 1 pool for the ensemble), Nikon, DDR and APTOS (per run, or
per fold for the ensemble). Sites are drawn with replacement and judged on the whole pool, 1,000 draws per
pool, and draw i of every pool of a dataset picks the same patients, so the devices are compared on the
same simulated sites (seed 20261217). Reported, not judged: certification, certified-and-failing,
specificity and sensitivity at the certified cutoff, patients graded, AUROC and oracle specificity.

*Result* (job 5220307; mean over pools; certified-and-failing 0.024-0.059 for every device on every dataset):

| site | device (forward passes) | AUROC | oracle specificity | certified (range over pools) | patients graded | specificity at the certified cutoff |
|---|---|---|---|---|---|---|
| phone, whole cohort | one model (1) | 0.946 | 0.925 | 0.630 (0.547-0.718) | 671 | 0.888 |
| | seed ensemble (5) | 0.954 | 0.939 | 0.706 (one pool) | 654 | 0.895 |
| | test-time flips (4) | 0.950 | 0.928 | 0.768 (0.665-0.872) | 637 | 0.886 |
| | both (20) | 0.955 | 0.937 | 0.876 (one pool) | 599 | 0.891 |
| DDR | one model | 0.938 | 0.894 | 0.501 (0.161-0.827) | 705 | 0.871 |
| | seed ensemble | 0.945 | 0.913 | 0.764 (0.685-0.843) | 640 | 0.880 |
| | test-time flips | 0.941 | 0.902 | 0.633 (0.224-0.919) | 675 | 0.875 |
| | both | 0.946 | 0.915 | 0.816 (0.750-0.892) | 621 | 0.883 |
| Nikon | one model | 0.978 | 0.990 | 0.875 (0.770-0.973) | 616 | 0.936 |
| | seed ensemble | 0.980 | 0.992 | 0.900 (0.883-0.949) | 606 | 0.943 |
| | both | 0.980 | 0.993 | 0.901 (0.875-0.933) | 605 | 0.943 |
| APTOS | every device | 0.963-0.964 | 0.924-0.926 | 0.999-1.000 | 410-413 | 0.909-0.911 |

- **Yes: with the cutoff set at the site, small ranking gains become large certification gains.** On the
  phone, AUROC rose by 0.009 and certification from 63 % to 88 % of sites, with fewer patients graded (599
  against 671) and no rise in false certifications (0.030 against 0.040). On DDR, 50 % to 82 %. Where the
  camera has room (APTOS, and mostly Nikon) there is little left to gain. The reason is the margin: a site is
  certified when specificity at the guaranteed cutoff clears 0.825 with confidence, and on the phone and DDR
  that cutoff sits close to the bar, so a little more specificity moves many sites across it.
- **One model's certification is a lottery over its training seed.** The five seeds of one recipe certified
  between 55 % and 72 % of phone sites, and between 16 % and 83 % of DDR sites. The ensemble removes most of
  that: on DDR every fold's ensemble beat the mean of its five models (0.69-0.84 against 0.42-0.61), and in
  three of five folds it beat the best of them. On the phone, the ensemble with test-time flips tied the best
  single seed with flips.
- **The cost is compute on the phone:** 5, 4 or 20 forward passes per photo. This DR model has not been
  exported or timed (§10.17.1), but the same architecture at 512 px ran in 2.1 ms on the phone's neural engine
  in the retinal-age track; if it times alike, 20 passes would take about 40 ms a photo.
- Limits: one pool for each phone ensemble (one cohort, five folds); development data, every number from
  patients the models never trained on but which have been looked at before; the flips were the training
  augmentation's, with cutoffs set from the sample as always.
- This reverses the cross-camera report's reading of these changes (its §3.6), which judged them by the
  shipped cutoff: they did not move the operating point. Under the site protocol they are among the largest
  levers found, and they cost no new data.
