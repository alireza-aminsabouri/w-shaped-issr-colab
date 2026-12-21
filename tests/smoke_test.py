"""End-to-end smoke test of the notebook on tiny SYNTHETIC data (CPU, a few minutes).

It checks that the notebook runs top to bottom and that the safety logic works:
  1. training -> simulated disconnection -> refusal to restart without RESUME -> resume -> finished
  2. re-running a finished experiment skips training and re-evaluates
  3. evaluation-only re-evaluation of a legacy (Experiment-2 format) checkpoint, without writing into the
     protected Experiment-2 folder
  4. a checkpoint/architecture mismatch is detected (no strict=False)
  5. the row-block cubic spline equals a single global CubicSpline fit
  6. the 'true_separable' preset trains, and its checkpoint is refused by the 'cascade' model

The synthetic volumes are random smooth noise. The metric values mean nothing.

Usage:  python tests/smoke_test.py [path/to/notebook.ipynb]
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "notebooks" / "W_Shaped_ISSR_Experiments.ipynb"
SIZE = 64
DEPTHS = {1: 70, 2: 31, 3: 16, 4: 18, 5: 14, 6: 13, 7: 15, 8: 17, 9: 14, 10: 12}
SPACING = {1: 2.0, 2: 2.0, 3: 1.6, 4: 1.0, 5: 1.6, 6: 1.6, 7: 1.6, 8: 1.6, 9: 1.6, 10: 2.5}


def make_project(root: Path):
    rng = np.random.default_rng(0)
    (root / "data").mkdir(parents=True)
    (root / "duct_masks").mkdir()
    for pid, depth in DEPTHS.items():
        affine = np.diag([-0.7, -0.7, SPACING[pid], 1.0])           # LPS orientation, like the real data
        vol = gaussian_filter(rng.normal(size=(SIZE, SIZE, depth)), sigma=(3, 3, 1.5))
        vol = (vol / vol.std() * 80 + 60).astype(np.float32)        # roughly -200..300 HU
        mask = np.zeros(vol.shape, dtype=np.uint8)
        if pid in (1, 2):
            z0, z1 = (20, 60) if pid == 1 else (5, 25)
            yy, xx = np.mgrid[:SIZE, :SIZE]
            for z in range(z0, z1):
                cy, cx = 30 + 5 * np.sin(z / 6), 28 + (z - z0) * 0.2
                tube = (yy - cy) ** 2 + (xx - cx) ** 2 <= 4
                mask[:, :, z][tube] = 1
                vol[:, :, z][tube] -= 60                              # darker duct lumen
            nib.save(nib.Nifti1Image(mask, affine), root / "duct_masks" / f"patient_{pid:03d}_duct_mask.nii.gz")
        nib.save(nib.Nifti1Image(vol, affine), root / "data" / f"patient_{pid:03d}.nii.gz")


def code_cells():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "code"]


def run_notebook(project: Path, preset: str, resume=False, stop_after=0):
    os.environ.update({"WSN_SMOKE_TEST": "1", "WSN_PROJECT_DIR": str(project), "WSN_PRESET": preset,
                       "WSN_RESUME": "1" if resume else "0", "WSN_STOP_AFTER_EPOCH": str(stop_after)})
    ns = {"__name__": "__main__"}
    for i, src in enumerate(code_cells()):
        exec(compile(src, f"<notebook code cell {i}>", "exec"), ns)
    return ns


def expect(exc_type, fn, label):
    try:
        fn()
    except exc_type as exc:
        print(f"[ok] {label}: {exc_type.__name__}: {str(exc).splitlines()[0][:110]}")
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__}")


def tree(path: Path):
    return sorted(str(p.relative_to(path)) for p in path.rglob("*"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "W_Shaped_Net"
        make_project(project)

        # 1. train, simulated disconnection, refusal, resume
        expect(KeyboardInterrupt, lambda: run_notebook(project, "exp03_baseline_repro", stop_after=1),
               "simulated disconnection after epoch 1")
        expect(FileExistsError, lambda: run_notebook(project, "exp03_baseline_repro"),
               "restart without RESUME_TRAINING is refused")
        ns = run_notebook(project, "exp03_baseline_repro", resume=True)
        exp3 = project / "experiment_03_baseline_repro"
        hist = (exp3 / "results" / "training_history.csv").read_text().strip().splitlines()
        assert len(hist) == 1 + 2, hist                      # header + 2 epochs
        assert ns["TRAINING_STATUS"].startswith("finished"), ns["TRAINING_STATUS"]
        print("[ok] resumed and finished:", ns["TRAINING_STATUS"])
        for f in ["patient_level_results.csv", "macro_average_results.csv", "duct_slice_level_results.csv",
                  "duct_patient_level_results.csv", "duct_macro_average_results.csv", "training_curve.png",
                  "patient001_slice65_comparison.png", "experiment_metadata.json", "results_summary.md"]:
            assert (exp3 / "results" / f).exists(), f
        assert list((exp3 / "results").glob("patient_001_duct_roi_slice_*.png"))
        assert (exp3 / "experiment_03_baseline_repro_results.zip").exists()
        print("[ok] all expected output files exist")

        # 2. a finished experiment is not retrained
        ns = run_notebook(project, "exp03_baseline_repro")
        assert ns["TRAINING_STATUS"].startswith("already finished"), ns["TRAINING_STATUS"]
        print("[ok] finished experiment: training skipped, evaluation re-run")

        # 4. checkpoint mismatch is detected
        wrong = ns["WShapedISSR"](kernel_size=5)
        best = ns["load_checkpoint_file"](exp3 / "checkpoints" / "issr_best.pt")
        expect(ns["CheckpointMismatchError"], lambda: ns["verify_and_load_state"](wrong, best, "test"),
               "kernel-size mismatch detected")

        # 5. block-wise cubic spline == global fit
        vol = np.random.default_rng(1).random((SIZE, 70, 23)).astype(np.float32)
        z_list = list(range(1, 22, 2))
        even = np.arange(0, 23, 2)
        ref = np.clip(CubicSpline(even, vol[:, :, even], axis=2)(z_list), 0, 1)
        blk = ns["cubic_predictions"](vol, z_list, rows_per_block=7)
        assert np.abs(ref - blk).max() < 1e-6, np.abs(ref - blk).max()
        print("[ok] block-wise cubic spline equals global fit (max diff %.1e)" % np.abs(ref - blk).max())

        # 3. legacy Experiment-2 checkpoint, evaluation only, protected folder untouched
        exp2 = project / "experiment_02_regularized"
        (exp2 / "checkpoints").mkdir(parents=True)
        (exp2 / "results").mkdir()
        legacy_model = ns["WShapedISSR"](kernel_size=7)
        torch.save({"epoch": 45, "best_val_loss": 0.0226, "model": legacy_model.state_dict(),
                    "optimizer": torch.optim.Adam(legacy_model.parameters()).state_dict(),
                    "kernel_size": 7, "hu_min": -200.0, "hu_max": 300.0, "slice_axis": 2, "seed": 42},
                   exp2 / "checkpoints" / "issr_best_exp2.pt")
        (exp2 / "results" / "training_history_regularized.csv").write_text(
            "epoch,train_loss,val_loss,learning_rate\n1,0.02,0.03,0.0001\n2,0.019,0.029,0.0001\n")
        before = tree(exp2)
        ns = run_notebook(project, "exp02_reevaluate")
        assert tree(exp2) == before, "Experiment-2 folder was modified!"
        assert (project / "experiment_02_regularized_reevaluation" / "results" / "duct_macro_average_results.csv").exists()
        print("[ok] legacy checkpoint re-evaluated; protected folder unchanged")

        # 6. true_separable preset trains; its checkpoint is refused by a cascade model
        ns = run_notebook(project, "exp04_true_separable")
        assert ns["TRAINING_STATUS"].startswith("finished")
        ts_best = ns["load_checkpoint_file"](project / "experiment_04_true_separable" / "checkpoints" / "issr_best.pt")
        ns3 = run_notebook(project, "exp03_baseline_repro")
        expect(ns3["CheckpointMismatchError"],
               lambda: ns3["verify_and_load_state"](ns3["model"], ts_best, "true_separable ckpt"),
               "true_separable checkpoint refused by cascade model (same keys, different signature)")

        print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
