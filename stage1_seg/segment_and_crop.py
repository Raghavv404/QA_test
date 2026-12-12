"""
Phase 1 — Stage 1: Auto-Segmentation & Cropping
-----------------------------------------------
Zero-shot isolates hardware parts from the background using SAM2's automatic
mask generator, selects the dominant foreground part mask, removes background,
crops with padding, normalizes to a square target size, and saves crops +
metadata + visual validation grids.

Usage (50-sample validation across metal_nut and screw):
    python stage1_seg/segment_and_crop.py \
        --input_dirs ./data/metal_nut/test ./data/screw/test \
        --checkpoint ./tools/sam2/checkpoints/sam2.1_hiera_tiny.pt \
        --output_dir ./stage1_seg/eval/phase1_validation \
        --num_samples 50 \
        --target_size 256 \
        --save_viz
"""

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_sam2_generator(
    checkpoint: str,
    model_cfg: str = "configs/sam2.1/sam2.1_hiera_t.yaml",
    device: str | None = None,
    points_per_side: int = 16,
    points_per_batch: int = 32,
    encoder_size: int = 1024,
) -> SAM2AutomaticMaskGenerator:
    """Load SAM2 and wrap it in SAM2AutomaticMaskGenerator."""
    device = device or get_device()
    overrides = [] if encoder_size == 1024 else [f"model.image_size={encoder_size}"]
    sam2_model = build_sam2(model_cfg, checkpoint, device=device, hydra_overrides_extra=overrides)
    generator = SAM2AutomaticMaskGenerator(
        sam2_model,
        points_per_side=points_per_side,
        points_per_batch=points_per_batch,
        **({"pred_iou_thresh": 0.6, "stability_score_thresh": 0.85} if overrides else {}),
    )
    if overrides:
        # SAM2's image predictor otherwise assumes the default 1024px feature sizes.
        generator.predictor._bb_feat_sizes = [(encoder_size // s,) * 2 for s in (4, 8, 16)]
    return generator


def select_part_mask(
    masks: list[dict],
    image_shape: tuple[int, int],
    min_area_ratio: float = 0.05,
    max_area_ratio: float = 0.75,
) -> dict | None:
    """Select the dominant foreground hardware part mask from SAM2 candidates.

    Filters out tiny noise/inner holes (<5% area) and full-frame background
    masks (touching >=3 image borders). If SAM2 only segmented the background
    (common on uniform backdrops), inverts the background mask to recover the
    foreground part.
    """
    if not masks:
        return None

    h, w = image_shape[:2]
    total_area = float(h * w)
    cx_img, cy_img = w / 2.0, h / 2.0
    max_dist = math.hypot(cx_img, cy_img)

    candidates = []
    bg_candidates = []

    for m in masks:
        area = float(m["area"])
        area_ratio = area / total_area
        x, y, bw, bh = m["bbox"]
        border_touches = int(x <= 8) + int(y <= 8) + int(x + bw >= w - 8) + int(y + bh >= h - 8)

        if area_ratio >= 0.70 or (border_touches >= 3 and area_ratio >= 0.40):
            bg_candidates.append((area_ratio, m))

        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue

        if border_touches < 3:
            mx = x + bw / 2.0
            my = y + bh / 2.0
            norm_dist = math.hypot(mx - cx_img, my - cy_img) / max(max_dist, 1e-6)
            stability = float(m.get("stability_score", 1.0))
            score = area_ratio * (1.0 - 0.5 * norm_dist) * stability
            candidates.append((score, m))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    # Fallback: invert dominant background mask if SAM2 only masked the backdrop
    if bg_candidates:
        bg_candidates.sort(key=lambda item: item[0], reverse=True)
        bg_mask = bg_candidates[0][1]["segmentation"]
        inv_seg = np.logical_not(bg_mask)
        inv_area = int(inv_seg.sum())
        if inv_area > 0:
            ys, xs = np.where(inv_seg)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            return {
                "segmentation": inv_seg,
                "area": inv_area,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "stability_score": 1.0,
            }

    return max(masks, key=lambda m: m["area"])



def refine_nut_mask(mask: np.ndarray) -> dict | None:
    """Recover a central nut from a background mask and discard detached debris."""
    mask = mask.astype(bool)
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    inverted = border.mean() > 0.5
    foreground = ~mask if inverted else mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    if count < 2:
        return None
    index = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    x, y, width, height, area = map(int, stats[index])
    h, w = mask.shape
    suspect = (not 0.15 <= area / mask.size <= 0.85
               or not x <= w / 2 <= x + width or not y <= h / 2 <= y + height
               or min(width, height) < 0.45 * max(width, height)
               or x == 0 or y == 0 or x + width == w or y + height == h)
    return {"segmentation": labels == index, "bbox": [x, y, width, height],
            "area": area, "inverted": bool(inverted), "suspect": suspect}


class PartSegmenter:
    """Run SAM2 with the same mask selection and fallback policy across entry points."""

    def __init__(self, checkpoint, model_cfg, device, encoder_size, points_per_side, points_per_batch):
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self.device = device
        self.encoder_size = encoder_size
        self.generator = load_sam2_generator(
            checkpoint, model_cfg, device, points_per_side, points_per_batch, encoder_size
        )
        self.fallback_generator = None
        self.dense_generator = None

    def segment(self, rgb: np.ndarray, category: str):
        with torch.inference_mode():
            masks = self.generator.generate(rgb)
        used_encoder_size = self.encoder_size
        if self.encoder_size == 1024:
            selected = select_part_mask(masks, rgb.shape)
        else:
            # Prefer a full part over a fragment when the coarse pass provides both.
            min_area = {"screw": 0.075, "metal_nut": 0.30}.get(category, 0.05)
            max_area = 0.25 if category == "screw" else 0.75
            selected = select_part_mask(masks, rgb.shape, min_area, max_area)
            image_area = rgb.shape[0] * rgb.shape[1]
            if selected is None or not min_area <= selected["area"] / image_area <= max_area:
                if self.fallback_generator is None:
                    self.fallback_generator = load_sam2_generator(
                        self.checkpoint, self.model_cfg, self.device, points_per_side=8
                    )
                with torch.inference_mode():
                    masks = self.fallback_generator.generate(rgb)
                selected = select_part_mask(masks, rgb.shape)
                used_encoder_size = 1024
                if selected is None or not min_area <= selected["area"] / image_area <= max_area:
                    if self.dense_generator is None:
                        self.dense_generator = load_sam2_generator(self.checkpoint, self.model_cfg, self.device)
                    with torch.inference_mode():
                        masks = self.dense_generator.generate(rgb)
                    selected = select_part_mask(masks, rgb.shape)
        if category == "metal_nut" and selected is not None:
            selected = refine_nut_mask(selected["segmentation"])
        return selected, used_encoder_size, len(masks)


def _rotate_image_and_mask(
    image_rgb: np.ndarray, mask_u8: np.ndarray, angle_deg: float, bg_color: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image_rgb.shape[:2]
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cosine, sine = abs(mat[0, 0]), abs(mat[0, 1])
    rotated_w = math.ceil(w * cosine + h * sine)
    rotated_h = math.ceil(w * sine + h * cosine)
    mat[:, 2] += ((rotated_w - w) / 2, (rotated_h - h) / 2)
    size = (rotated_w, rotated_h)
    rot_img = cv2.warpAffine(
        image_rgb, mat, size, flags=cv2.INTER_LINEAR, borderValue=bg_color
    )
    rot_mask = cv2.warpAffine(
        mask_u8, mat, size, flags=cv2.INTER_NEAREST, borderValue=0
    )
    return rot_img, rot_mask


def crop_and_normalize(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    target_size: int = 256,
    pad_ratio: float = 0.10,
    bg_color: tuple[int, int, int] = (0, 0, 0),
    align_orientation: bool = False,
) -> tuple[np.ndarray, list[int], float]:
    """Remove background using mask, crop with padding, and resize to square."""
    h, w = image_rgb.shape[:2]
    mask_u8 = (mask.astype(np.uint8)) * 255
    area_ratio = float(mask.sum()) / float(h * w)

    if align_orientation:
        ys, xs = np.where(mask)
        if len(xs) > 10:
            pts = np.column_stack((xs, ys)).astype(np.float32)
            (_, _), (rw, rh), angle = cv2.minAreaRect(pts)
            if rw < rh:
                angle += 90.0
            image_rgb, mask_u8 = _rotate_image_and_mask(image_rgb, mask_u8, angle, bg_color)
            h, w = mask_u8.shape

    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        resized = cv2.resize(image_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
        return resized, [0, 0, w, h], 0.0

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    margin = int(round(max(bw, bh) * pad_ratio))

    cx0 = max(0, x0 - margin)
    cy0 = max(0, y0 - margin)
    cx1 = min(w, x1 + margin)
    cy1 = min(h, y1 + margin)

    fg = np.where(mask_u8[..., None] > 0, image_rgb, np.array(bg_color, dtype=np.uint8))
    crop = fg[cy0:cy1, cx0:cx1]

    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    square = np.full((side, side, 3), bg_color, dtype=np.uint8)
    y_off = (side - ch) // 2
    x_off = (side - cw) // 2
    square[y_off : y_off + ch, x_off : x_off + cw] = crop

    interp = cv2.INTER_AREA if side >= target_size else cv2.INTER_LINEAR
    normalized = cv2.resize(square, (target_size, target_size), interpolation=interp)
    return normalized, [cx0, cy0, cx1 - cx0, cy1 - cy0], area_ratio


def collect_balanced_images(input_dirs: list[str], num_samples: int) -> list[Path]:
    """Collect images balanced across input_dirs and their class subfolders."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    buckets: dict[str, list[Path]] = {}

    for root in input_dirs:
        root_path = Path(root)
        paths: list[Path] = []
        for ext in exts:
            paths.extend(Path(p) for p in glob.glob(str(root_path / "**" / ext), recursive=True))
        for p in sorted(paths):
            bucket_key = f"{root_path.parent.name}/{p.parent.name}"
            buckets.setdefault(bucket_key, []).append(p)

    selected: list[Path] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < num_samples and any(buckets.values()):
        key = keys[idx % len(keys)]
        if buckets[key]:
            selected.append(buckets[key].pop(0))
        idx += 1
        if idx > num_samples * max(len(keys), 1) + 100 and not any(buckets.values()):
            break
    return selected


def save_viz_comparison(
    out_path: Path,
    image_rgb: np.ndarray,
    mask: np.ndarray,
    crop_rgb: np.ndarray,
    title: str,
) -> None:
    overlay = image_rgb.copy()
    green = np.zeros_like(image_rgb)
    green[mask] = (40, 220, 120)
    overlay = np.where(
        mask[..., None],
        (0.45 * green + 0.55 * overlay).astype(np.uint8),
        overlay,
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Selected SAM2 Mask")
    axes[1].axis("off")

    axes[2].imshow(crop_rgb)
    axes[2].set_title("Normalized Crop")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dirs", nargs="+", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model_cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--output_dir", default="./stage1_seg/eval/phase1_validation")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--target_size", type=int, default=256)
    parser.add_argument("--points_per_side", type=int, default=16)
    parser.add_argument("--points_per_batch", type=int, default=32)
    parser.add_argument("--encoder_size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--align_orientation", action="store_true")
    parser.add_argument("--save_viz", action="store_true")
    parser.add_argument(
        "--preserve_structure",
        action="store_true",
        help="Save crops under <output_dir>/<category>/<split>/<class>/<filename> "
             "so Anomalib MVTecAD/Folder datamodules can load them directly.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    crops_dir = out_dir / "crops"
    viz_dir = out_dir / "viz"
    crops_dir.mkdir(parents=True, exist_ok=True)
    if args.save_viz:
        viz_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"[info] Loading SAM2 ({args.model_cfg}) on {device} ...")
    t0 = time.time()
    segmenter = PartSegmenter(
        args.checkpoint, args.model_cfg, device, args.encoder_size,
        args.points_per_side, args.points_per_batch,
    )
    print(f"[info] Model loaded in {time.time() - t0:.2f}s")

    image_paths = collect_balanced_images(args.input_dirs, args.num_samples)
    print(f"[info] Processing {len(image_paths)} balanced sample(s) ...")

    records = []
    for idx, img_path in enumerate(image_paths):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[warn] Could not read {img_path}, skipping")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        t_start = time.time()
        category = img_path.parent.parent.parent.name
        selected, used_encoder_size, candidate_count = segmenter.segment(rgb, category)
        if selected is None:
            print(f"[warn] No masks generated for {img_path}, skipping")
            continue

        crop_rgb, bbox, area_ratio = crop_and_normalize(
            rgb,
            selected["segmentation"],
            target_size=args.target_size,
            align_orientation=args.align_orientation,
        )
        latency_ms = (time.time() - t_start) * 1000.0

        defect_class = img_path.parent.name
        split_name = img_path.parent.parent.name
        stem = f"{idx:02d}_{category}_{defect_class}_{img_path.stem}"
        if args.preserve_structure:
            rel_dir = out_dir / category / split_name / defect_class
            rel_dir.mkdir(parents=True, exist_ok=True)
            crop_path = rel_dir / img_path.name
        else:
            crop_path = crops_dir / f"{stem}.png"
        if not cv2.imwrite(str(crop_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not write crop: {crop_path}")

        if args.save_viz:
            viz_path = viz_dir / f"{stem}_viz.png"
            save_viz_comparison(
                viz_path,
                rgb,
                selected["segmentation"],
                crop_rgb,
                title=f"{category}/{defect_class}/{img_path.name} | area={area_ratio:.2%} | {latency_ms:.0f}ms",
            )

        records.append(
            {
                "original_path": str(img_path),
                "category": category,
                "defect_class": defect_class,
                "crop_path": str(crop_path),
                "bbox_xywh": bbox,
                "area_ratio": round(area_ratio, 4),
                "num_candidate_masks": candidate_count,
                "encoder_size": used_encoder_size,
                "latency_ms": round(latency_ms, 1),
            }
        )
        print(
            f"  [{idx + 1:02d}/{len(image_paths)}] {category}/{defect_class}/{img_path.name} "
            f"area={area_ratio:.2%} masks={candidate_count} {latency_ms:.0f}ms"
        )

        del bgr, rgb, crop_rgb
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    meta_path = out_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    if records:
        latencies = [r["latency_ms"] for r in records]
        areas = [r["area_ratio"] for r in records]
        print("\n[summary]")
        print(f"  Processed : {len(records)} images")
        print(f"  Avg latency: {sum(latencies)/len(latencies):.1f} ms  "
              f"(min={min(latencies):.1f} ms, max={max(latencies):.1f} ms)")
        print(f"  Area ratio : min={min(areas):.2%}, max={max(areas):.2%}")
        print(f"  Metadata   : {meta_path}")


if __name__ == "__main__":
    main()
