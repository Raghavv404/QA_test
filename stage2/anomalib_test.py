"""
Phase 0 — Anomalib PatchCore smoke test  (anomalib >=2.x API)
--------------------------------------------------------------
Trains PatchCore's memory bank on clean images from one MVTec category,
then runs inference on clean + defective test images and saves heatmap
overlays.

PatchCore uses a frozen, ImageNet-pretrained backbone (WideResNet-50) as a
feature extractor. Only a coreset memory bank is built from clean images —
no gradient training.  Build time is seconds-to-minutes on a small subset,
making this a fast Phase 0 smoke test.

Usage:
    python stage2/anomalib_test.py \\
        --data_root ./data \\
        --category metal_nut \\
        --output_dir ./stage2/eval/phase0_anomalib \\
        --num_test_samples 6

API note:
    anomalib 2.x renamed  MVTec -> MVTecAD  and dropped the positional
    `accelerator` / `devices` kwargs from Engine (pass them as **kwargs
    via PyTorch-Lightning passthrough instead).
"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True,
                        help="Path to dataset root (contains category subfolders)")
    parser.add_argument("--category", default="metal_nut",
                        help="MVTec category subfolder, e.g. 'metal_nut' or 'screw'")
    parser.add_argument("--output_dir", default="./stage2/eval/phase0_anomalib")
    parser.add_argument("--num_test_samples", type=int, default=6,
                        help="Max heatmap overlays to save")
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--coreset_sampling_ratio", type=float, default=0.01,
                        help="PatchCore coreset subsampling ratio (0.01 avoids MPS OOM in smoke test)")
    parser.add_argument("--accelerator", default="auto", choices=["auto", "mps", "gpu", "cpu"],
                        help="Device accelerator to use")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # anomalib 2.x imports
    from anomalib.data import MVTecAD
    from anomalib.models import Patchcore
    from anomalib.engine import Engine

    if args.accelerator == "auto":
        accelerator = "mps" if torch.backends.mps.is_available() else \
                      "gpu" if torch.cuda.is_available() else "cpu"
    else:
        accelerator = args.accelerator

    if accelerator == "cpu":
        print("[warn] Running on CPU — PatchCore will be slower than GPU/MPS. "
              "Fine for this smoke test.")
    else:
        print(f"[info] Using accelerator: {accelerator}")

    print(f"[info] Setting up MVTecAD datamodule  category='{args.category}'  "
          f"root={args.data_root}")
    datamodule = MVTecAD(
        root=args.data_root,
        category=args.category,
        train_batch_size=args.train_batch_size,
        eval_batch_size=1,
        num_workers=0,          # 0 avoids multiprocessing issues on macOS
    )

    print(f"[info] Building PatchCore model (coreset_sampling_ratio={args.coreset_sampling_ratio}, "
          "frozen pretrained backbone — no gradient training)")
    model = Patchcore(coreset_sampling_ratio=args.coreset_sampling_ratio)

    # Engine in anomalib 2.x forwards **kwargs straight to pl.Trainer
    engine = Engine(
        default_root_dir=args.output_dir,
        accelerator=accelerator,
        devices=1,
    )

    print("[info] Fitting memory bank on clean training images ...")
    t0 = time.time()
    engine.fit(model=model, datamodule=datamodule)
    print(f"[info] Memory bank built in {time.time() - t0:.2f}s")

    print(f"[info] Running inference + generating heatmap overlays "
          f"(saving up to {args.num_test_samples} results to {args.output_dir}) ...")
    t0 = time.time()
    predictions = engine.predict(model=model, datamodule=datamodule)
    elapsed = time.time() - t0

    n_saved = 0
    total_images = 0

    for batch in predictions:
        image_paths = batch.image_path if isinstance(batch.image_path, list) \
                      else [batch.image_path]
        pred_scores = batch.pred_score
        pred_labels = batch.pred_label
        anomaly_maps = batch.anomaly_map

        for i, img_path in enumerate(image_paths):
            total_images += 1
            score = float(pred_scores[i]) if hasattr(pred_scores, "__len__") \
                    else float(pred_scores)
            label = "DEFECT" if bool(
                pred_labels[i] if hasattr(pred_labels, "__len__") else pred_labels
            ) else "clean"
            print(f"    {Path(img_path).name}: score={score:.4f}  pred={label}")

            if n_saved < args.num_test_samples:
                _save_overlay(img_path, anomaly_maps[i], args.output_dir, score, label)
                n_saved += 1

    print("\n[summary]")
    print(f"  Test images scored : {total_images}")
    print(f"  Overlays saved     : {n_saved}  ->  {args.output_dir}")
    print(f"  Inference time     : {elapsed:.2f}s total  "
          f"({(elapsed / max(total_images, 1)) * 1000:.1f} ms/image avg — "
          "includes dataloader overhead, not a clean per-frame number)")
    print("  Next: use these scores/labels to sanity-check a clean-vs-defective "
          "threshold ahead of Phase 2's full recall/referral-rate tuning.")


def _save_overlay(img_path, anomaly_map, output_dir, score, label):
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt

    image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    amap = (anomaly_map.squeeze().detach().cpu().numpy()
            if hasattr(anomaly_map, "detach") else np.array(anomaly_map))
    amap_resized = cv2.resize(amap, (image.shape[1], image.shape[0]))
    amap_norm = ((amap_resized - amap_resized.min()) /
                 (amap_resized.max() - amap_resized.min() + 1e-8))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image);       axes[0].set_title("Original");        axes[0].axis("off")
    axes[1].imshow(amap_norm, cmap="jet")
    axes[1].set_title("Anomaly heatmap"); axes[1].axis("off")
    axes[2].imshow(image)
    axes[2].imshow(amap_norm, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Overlay  score={score:.3f}  {label}"); axes[2].axis("off")
    fig.tight_layout()

    stem = Path(img_path).stem
    out_path = os.path.join(output_dir, f"{label.lower()}_{stem}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"        saved overlay -> {out_path}")


if __name__ == "__main__":
    main()
