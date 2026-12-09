"""
Phase 0 — SAM2 smoke test
--------------------------
Runs SAM2's automatic mask generator on a small number of sample images
and saves visual overlays + basic timing so you can confirm the repo
works end-to-end before wiring it into Stage 1.

Usage:
    python stage1_seg/sam2_smoke_test.py \\
        --image_dir ./data/metal_nut/test/good \\
        --checkpoint ./tools/sam2/checkpoints/sam2.1_hiera_tiny.pt \\
        --output_dir ./stage1_seg/eval/phase0_sam2 \\
        --num_samples 5

Notes:
- config_file is resolved relative to the installed sam2 package so you
  don't need to specify an absolute path.
- Use --points_per_side 16 and --points_per_batch 32 on memory-constrained
  MPS (Apple Silicon) setups to avoid OOM.
- This script deliberately does NOT do any part-filtering or cropping —
  that's Stage 1 (Phase 1). This is just a sanity check that SAM2 runs
  and produces sane masks on our data.
"""

import argparse
import glob
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    print("[warn] No GPU detected — SAM2 will run on CPU. This will be "
          "much slower than the <300ms/frame target; fine for a smoke "
          "test, but flag this for the Phase 0 compute check.")
    return "cpu"


def load_sample_images(image_dir, num_samples):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))
    paths = sorted(paths)
    if not paths:
        raise FileNotFoundError(f"No images found under {image_dir}")
    return paths[:num_samples]


def overlay_masks(image, masks, alpha=0.5):
    """Draw each mask in a random color on top of the image."""
    overlay = image.copy()
    rng = np.random.default_rng(42)
    # largest masks first so small ones remain visible on top
    masks_sorted = sorted(masks, key=lambda m: m["area"], reverse=True)
    for m in masks_sorted:
        color = rng.integers(0, 255, size=3).tolist()
        mask = m["segmentation"]
        colored = np.zeros_like(image)
        colored[mask] = color
        overlay = np.where(
            mask[..., None],
            (alpha * colored + (1 - alpha) * overlay).astype(np.uint8),
            overlay,
        )
    return overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True,
                        help="Folder of sample images (searched recursively)")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to SAM2 checkpoint (.pt)")
    parser.add_argument("--model_cfg",
                        default="configs/sam2.1/sam2.1_hiera_t.yaml",
                        help="SAM2 model config — resolved from the installed "
                             "sam2 package root (no absolute path needed). "
                             "Default: tiny model (fastest for smoke testing).")
    parser.add_argument("--output_dir", default="./stage1_seg/eval/phase0_sam2")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--points_per_side", type=int, default=16,
                        help="Lower (e.g. 16) to cut memory on MPS. "
                             "32 gives finer masks but uses more memory.")
    parser.add_argument("--points_per_batch", type=int, default=32,
                        help="Lower (e.g. 16–32) to cut peak memory per batch.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = get_device()

    print(f"[info] Loading SAM2 ({args.model_cfg}) from {args.checkpoint} "
          f"on {device} ...")
    t0 = time.time()
    sam2_model = build_sam2(args.model_cfg, args.checkpoint, device=device)
    mask_generator = SAM2AutomaticMaskGenerator(
        sam2_model,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
    )
    print(f"[info] Model loaded in {time.time() - t0:.2f}s  "
          f"(points_per_side={args.points_per_side}, "
          f"points_per_batch={args.points_per_batch})")

    image_paths = load_sample_images(args.image_dir, args.num_samples)
    print(f"[info] Found {len(image_paths)} sample image(s):")
    for p in image_paths:
        print(f"       - {p}")

    timings = []
    for idx, path in enumerate(image_paths):
        image_bgr = cv2.imread(path)
        if image_bgr is None:
            print(f"[warn] Could not read {path}, skipping")
            continue
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        t_start = time.time()
        with torch.inference_mode():
            masks = mask_generator.generate(image_rgb)
        elapsed_ms = (time.time() - t_start) * 1000
        timings.append(elapsed_ms)

        print(f"[info] {os.path.basename(path)}: {len(masks)} masks, "
              f"{elapsed_ms:.1f} ms")

        overlay = overlay_masks(image_rgb, masks)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(image_rgb);   axes[0].set_title("Original");          axes[0].axis("off")
        axes[1].imshow(overlay);     axes[1].set_title(f"SAM2 masks (n={len(masks)})"); axes[1].axis("off")
        fig.tight_layout()

        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output_dir, f"sample_{idx:02d}_{stem}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"       saved overlay -> {out_path}")

        # Release memory between images — especially important on MPS
        del masks, image_bgr, image_rgb, overlay
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    if timings:
        avg_ms = sum(timings) / len(timings)
        print("\n[summary]")
        print(f"  Images processed : {len(timings)}")
        print(f"  Avg mask-gen time: {avg_ms:.1f} ms/image  "
              f"(SAM2 alone is one stage of the <300ms/frame budget)")
        print(f"  Output dir       : {args.output_dir}")
    else:
        print("[warn] No images were successfully processed.")


if __name__ == "__main__":
    main()
