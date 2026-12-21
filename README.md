# W-Shaped ISSR: inter-slice super-resolution for hepatic-duct CT

Reconstruct a missing CT slice from its two neighbours and compare **linear interpolation**, **cubic-spline
interpolation** and an **approximate W-Shaped Net ISSR** deep-learning model, on the whole slice and in the
hepatic-duct region (expert 3D duct masks).

> **Scope and limitation.** This repository implements only the inter-slice super-resolution (ISSR) component,
> as an approximate separable-kernel network *inspired by* Cai et al. (2025). It is **not** the authors' code and
> **not** a verified reproduction of SpeConv. See [`docs/METHODS.md`](docs/METHODS.md).

## Contents

```text
notebooks/W_Shaped_ISSR_Experiments.ipynb   complete Colab workflow (training, evaluation, duct analysis)
docs/METHODS.md                             baseline, corrections, paper differences, proposed experiments
tests/smoke_test.py                         end-to-end test on synthetic data (CPU)
requirements.txt
LICENSE                                     MIT license
```

## Experiments

| Preset | Purpose |
|---|---|
| `exp02_reevaluate` | Re-evaluate the existing Experiment-2 checkpoint (read-only) with the corrected evaluation |
| `exp03_baseline_repro` | **Baseline**: re-train the Experiment-2 configuration |
| `exp04_true_separable` | Improvement A: true per-pixel separable kernel |
| `exp05_gradient_loss` | Improvement B: Charbonnier + gradient loss |
| `exp06_symmetric_aug` | Improvement C: input-swap + flip augmentation |

## Run in Google Colab

1. Put the data on Google Drive:
   ```text
   MyDrive/W_Shaped_Net/
   ├── data/patient_001.nii.gz … patient_010.nii.gz
   └── duct_masks/patient_001_duct_mask.nii.gz, patient_002_duct_mask.nii.gz
   ```
2. Open the notebook in Colab, select a GPU runtime.
3. In Section 3 set `EXPERIMENT_PRESET`. Run all cells.
4. After a disconnection: set `RESUME_TRAINING = True` and run all cells again.

Each experiment writes only to `MyDrive/W_Shaped_Net/<experiment folder>/` (`checkpoints/`, `results/`,
`experiment_config.json`, a ZIP archive). `experiment_02_regularized/` is never written.

## Test locally

```bash
pip install -r requirements.txt
python tests/smoke_test.py
```

The smoke test uses random synthetic volumes; its numbers have no meaning.

## Data and privacy

No patient data, masks, checkpoints or result images are part of this repository (`.gitignore`). Before you
publish figures or metrics from real patients, confirm that your data agreement and ethics approval permit it.

## Reference

Cai, et al. *W-Shaped Net: An Inter-Slice Super-Resolution Segmentation Deep Network for CT Scans of Hepatic Ducts.*
Electronics 2025, 14(2), 321.

## License

MIT — see [`LICENSE`](LICENSE). The license covers only the code in this repository. It does not cover
any patient data, duct masks, trained checkpoints, or the W-Shaped Net paper.
