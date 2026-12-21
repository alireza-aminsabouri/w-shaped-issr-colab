# Methods and experiment registry

This file documents the baseline experiment, the implementation, and how the notebook relates to the paper.
It separates **facts about the code** from **assumptions** and **proposals**.

## 1. Baseline = Experiment 2 (regularized)

| Item | Value |
|---|---|
| Split | train 008, 004, 003, 009, 006, 007, 010 · validation 005 · test 001, 002 |
| Preprocessing | clip [-200, 300] HU, scale to [0, 1] |
| Training triplets | all `z`: inputs `z`, `z+2`, target `z+1` (964 train / 120 validation triplets) |
| Model | `WShapedISSR`, kernel size 7, `cascade` separable filtering, ~31.5 M parameters |
| Loss | Charbonnier, ε = 1e-3 |
| Optimiser | Adam, lr 1e-4, weight decay 1e-5 |
| Scheduler | ReduceLROnPlateau(min, factor 0.5, patience 5, min_lr 1e-6) on validation loss |
| Epochs / early stop | max 60 / patience 12; best = `val < best − 1e-6` |
| AMP | fp16 autocast + GradScaler on CUDA |
| Evaluation | odd `z` in `range(1, depth−1, 2)` from `z±1`; Linear, CubicSpline on even slices, ISSR |
| Reported results (Experiment 2) | best epoch 45, val loss 0.022599; early stop at epoch 57 |

## 2. Implementation safeguards

These safeguards do not change the Experiment-2 training protocol or the metric definitions.

| Area | Safeguard |
|---|---|
| Execution order | Each function is defined once, before its first use. The notebook runs from top to bottom with "Run all". |
| Configuration | One configuration dictionary. The metadata JSON is written from it. |
| Training history | `training_history.csv` is rewritten after every epoch (atomic write). |
| Resume | `issr_last.pt` holds model, optimizer, scheduler, AMP scaler, history, early-stopping counter and RNG states. `RESUME_TRAINING = True` continues a run. |
| Checkpoint loading | `weights_only=True`; architecture signature and state-dict keys/shapes are verified; `strict=True`. A mismatch stops the run. |
| Experiment isolation | Each experiment writes only to its own folder. `experiment_config.json` identifies the experiment; earlier experiment folders are protected; an unfinished run is never restarted silently. The patient split and the ZIP archive are saved in the experiment folder. |
| Data checks | Shape, spacing, orientation, data type and intensity range are inspected. The run stops if a volume is not 3D, has another orientation, or if the slice axis is not superior–inferior. No volume or mask is transposed or resized. |
| Mask checks | Mask and CT must have the same shape and affine. |
| Same predictions | Linear, Cubic and ISSR predictions are computed once per test patient. The whole-slice and duct evaluations use the same stored predictions. |
| Cubic spline memory | The spline is fitted in blocks of image rows. The result is identical to one global fit (verified, max difference 3e-8) and needs much less RAM. |
| Figures | Fixed grey window [0, 1]; error maps use `magma` with a fixed scale and a colour bar; images are shown in radiological orientation (anterior at the top, patient right on the image left). Display only; metrics use the raw arrays. |
| File names | Patient IDs are taken without the `.nii.gz` suffix, e.g. `patient_001_duct_roi_slice_195.png`. |

## 3. Observations about the data and method (not changed, reported)

* **Slice spacing differs.** Test patients have 2.0 mm spacing (input gap 4 mm). Training patients have
  1.0 mm (004), 1.6 mm (003, 006, 007, 008, 009) and 2.5 mm (010); validation 1.6 mm. The model is thus selected on
  a 3.2 mm gap and tested on a 4 mm gap. This is a domain shift; report it as a limitation. A spacing-matched
  experiment (e.g. resampling, or training with stride-2 triplets on 1.0 mm data) is possible future work.
* **Training uses all `z`, testing odd `z`.** Kept: slice parity has no anatomical meaning, and test patients are
  disjoint. No leakage.
* **Cubic uses more information.** The spline uses all even slices, Linear and ISSR only `z±1`.
* **BatchNorm with batch size 1.** Batch statistics come from one 512×512 slice. Kept for fidelity.
* **Experiment-2 duct results.** ISSR had the best Duct_MAE, ROI_PSNR and ROI_MAE, but the lowest
  ROI_SSIM (0.6138 vs Linear 0.6171, macro). The ROI_SSIM result is consistent with a loss of local structure
  (over-smoothing), but two patients cannot confirm a cause.
* **Bit-exact re-training is not possible** (non-deterministic CUDA kernels). `exp03_baseline_repro` reproduces the
  protocol; `exp02_reevaluate` reproduces the evaluation of the Experiment-2 weights.

## 4. Differences from the paper

See Section 10 of the notebook for the table. Summary: the paper uses SpeConv (SepConv-style SKE with four
parallel kernel branches, average pooling, additive skips, three-layer conv blocks without BN, additive
combination of the two filtered slices) inside a jointly trained ISSR + segmentation network. This repository
implements only an approximate ISSR network. Kernel size and padding are not given in the paper text and are not
claimed to match.

## 5. Proposed improvements (separate experiments, one factor each)

| Preset | Change | Rationale | Risk |
|---|---|---|---|
| `exp04_true_separable` | per-pixel kernel = outer product `k_v ⊗ k_h` | matches the separable-kernel idea of SepConv/SKE; `cascade` is not an exact outer product | ~7× more filter operations (K² vs 2K) |
| `exp05_gradient_loss` | + 0.1 × L1 gradient-difference loss | counter over-smoothing of thin structures | weight 0.1 is a priori, not tuned; tune only on validation |
| `exp06_symmetric_aug` | swap `z−1`/`z+1`, random flips | the target does not depend on input order; more data variety | flips create left/right-mirrored anatomy |

Rules for all proposals: same split, same validation criterion (plain Charbonnier), same test protocol. Decide which
proposal is "best" on **validation** loss only; report test results of all of them, not only the winner.
