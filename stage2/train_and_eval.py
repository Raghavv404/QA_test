"""
Phase 2 — Stage 2: Unsupervised Anomaly Detection & Threshold Calibration
------------------------------------------------------------------------
Fits PatchCore on clean-only Stage 1 crops (or raw MVTec images), scores the
held-out test split, evaluates Recall (>98% target) vs. Clean Referral Rate
(<10% target) across thresholds, and saves heatmap overlays and threshold metrics.

Usage:
    python stage2/train_and_eval.py \
        --data_root ./outputs/phase2_cropped/crops_512 \
        --category metal_nut \
        --output_dir ./outputs/phase2_cropped/metal_nut --cropped
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC without requiring sklearn."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Pairwise comparison: P(pos > neg) + 0.5 * P(pos == neg)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def sweep_thresholds(
    y_true: np.ndarray, y_score: np.ndarray, thresholds: list[float] | None = None
) -> list[dict]:
    """Sweep thresholds and compute Recall and Clean Referral Rate (FPR)."""
    if thresholds is None:
        thresholds = np.unique(np.concatenate([np.linspace(0.0, 1.0, 101), y_score]))
    rows = []
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    for thr in thresholds:
        preds = (y_score >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))

        recall = tp / max(n_pos, 1)
        referral_rate = fp / max(n_neg, 1)
        precision = tp / max(tp + fp, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-8)

        rows.append(
            {
                "threshold": float(thr),
                "recall": float(recall),
                "clean_referral_rate": float(referral_rate),
                "precision": float(precision),
                "f1": float(f1),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return rows


def pick_operating_points(sweep: list[dict]) -> dict:
    """Select key operating points from the threshold sweep."""
    # 1) Highest threshold (lowest referral rate) that still exceeds 98% recall
    high_recall = [r for r in sweep if r["recall"] > 0.98]
    if high_recall:
        best_98 = min(high_recall, key=lambda r: (r["clean_referral_rate"], -r["threshold"]))
    else:
        best_98 = max(sweep, key=lambda r: (r["recall"], -r["clean_referral_rate"]))

    # 2) Best F1
    best_f1 = max(sweep, key=lambda r: r["f1"])

    # 3) Default 0.5
    closest_05 = min(sweep, key=lambda r: abs(r["threshold"] - 0.5))

    return {
        "target_98_recall": best_98,
        "best_f1": best_f1,
        "default_0_5": closest_05,
    }


def save_tradeoff_plot(
    out_path: Path,
    sweep: list[dict],
    y_true: np.ndarray,
    y_score: np.ndarray,
    ops: dict,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    recalls = [r["recall"] * 100 for r in sweep]
    referrals = [r["clean_referral_rate"] * 100 for r in sweep]
    axes[0].plot(referrals, recalls, linewidth=2, color="#2563eb")
    axes[0].axvline(10.0, color="#dc2626", linestyle="--", alpha=0.7, label="Target <10% Referral")
    axes[0].axhline(98.0, color="#16a34a", linestyle="--", alpha=0.7, label="Target >98% Recall")
    op98 = ops["target_98_recall"]
    axes[0].scatter(
        [op98["clean_referral_rate"] * 100],
        [op98["recall"] * 100],
        color="#f59e0b",
        s=80,
        zorder=5,
        label=f"Op (thr={op98['threshold']:.3f})",
    )
    axes[0].set_xlabel("Clean Referral Rate / False Positive Rate (%)")
    axes[0].set_ylabel("Anomaly Detection Recall (%)")
    axes[0].set_title("Recall vs. Clean Referral Rate")
    axes[0].set_xlim(-2, 102)
    axes[0].set_ylim(0, 102)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].hist(y_score[y_true == 0], bins=20, alpha=0.65, label="Clean (good)", color="#16a34a")
    axes[1].hist(y_score[y_true == 1], bins=20, alpha=0.65, label="Defective", color="#dc2626")
    axes[1].axvline(op98["threshold"], color="#f59e0b", linestyle="--", linewidth=2, label=f"thr={op98['threshold']:.3f}")
    axes[1].set_xlabel("Anomaly Score")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Threshold Selection Score Distribution")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def normalized_heatmap(anomaly_map, width: int, height: int) -> np.ndarray:
    amap = (
        anomaly_map.squeeze().detach().cpu().numpy()
        if hasattr(anomaly_map, "detach")
        else np.array(anomaly_map)
    )
    resized = cv2.resize(amap, (width, height))
    return (resized - resized.min()) / (resized.max() - resized.min() + 1e-8)


def save_overlay(img_path: str, anomaly_map, out_path: Path, score: float, gt_cls: str) -> None:
    image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    amap_norm = normalized_heatmap(anomaly_map, image.shape[1], image.shape[0])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image); axes[0].set_title(f"Crop ({gt_cls})"); axes[0].axis("off")
    axes[1].imshow(amap_norm, cmap="jet"); axes[1].set_title("Anomaly Heatmap"); axes[1].axis("off")
    axes[2].imshow(image); axes[2].imshow(amap_norm, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Overlay | score={score:.3f}"); axes[2].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True, help="Root containing <category>/train and test")
    parser.add_argument("--category", default="metal_nut")
    parser.add_argument("--output_dir", default="./stage2/eval/phase2_patchcore")
    parser.add_argument("--backbone", default="wide_resnet50_2")
    parser.add_argument("--coreset_sampling_ratio", type=float, default=0.01)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--accelerator", default="auto", choices=["auto", "mps", "gpu", "cpu"])
    parser.add_argument("--num_overlays", type=int, default=8)
    parser.add_argument("--cropped", action="store_true", help="Load Stage 1 crops without pixel masks")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate an existing PatchCore checkpoint")
    parser.add_argument("--save_heatmaps", action="store_true",
                        help="Export unlabeled per-image heatmaps for Stage 3")
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Checkpoint file not found: {args.checkpoint}")

    out_dir = Path(args.output_dir)
    overlays_dir = out_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    from anomalib.data import Folder, MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    if args.accelerator == "auto":
        accelerator = (
            "mps" if torch.backends.mps.is_available()
            else "gpu" if torch.cuda.is_available()
            else "cpu"
        )
    else:
        accelerator = args.accelerator

    print(f"[info] Category={args.category} | Root={args.data_root} | Accelerator={accelerator}")
    loader_options = dict(
        train_batch_size=args.train_batch_size,
        eval_batch_size=1,
        num_workers=0,
    )
    if args.cropped:
        torch.manual_seed(42)
        category_root = Path(args.data_root) / args.category
        defect_dirs = sorted(
            path.relative_to(category_root)
            for path in (category_root / "test").iterdir()
            if path.is_dir() and path.name != "good"
        )
        if not defect_dirs:
            parser.error(f"No defective crop directories found in {category_root / 'test'}")
        datamodule = Folder(
            name=args.category,
            root=category_root,
            normal_dir="train/good",
            normal_test_dir="test/good",
            abnormal_dir=defect_dirs,
            val_split_mode="from_test",
            val_split_ratio=0.5,
            seed=42,
            **loader_options,
        )
    else:
        datamodule = MVTecAD(root=args.data_root, category=args.category, **loader_options)

    model = Patchcore(
        backbone=args.backbone,
        coreset_sampling_ratio=args.coreset_sampling_ratio,
        pre_trained=args.checkpoint is None,
    )
    engine = Engine(
        default_root_dir=str(out_dir),
        accelerator=accelerator,
        devices=1,
        enable_progress_bar=False,
    )

    fit_s = 0.0
    if args.checkpoint is None:
        t0 = time.time()
        print("[info] Fitting PatchCore memory bank on clean training images ...")
        engine.fit(model=model, datamodule=datamodule)
        fit_s = time.time() - t0
        print(f"[info] Memory bank built in {fit_s:.2f}s")

    t1 = time.time()
    predictions = engine.predict(model=model, datamodule=datamodule, ckpt_path=args.checkpoint)
    pred_s = time.time() - t1
    prediction_splits = {"test": predictions}
    if args.cropped:
        prediction_splits["validation"] = engine.trainer.predict(
            model, dataloaders=datamodule.val_dataloader()
        )

    rows = []
    saved_classes = set()
    n_overlays = 0

    for split, batches in prediction_splits.items():
        for batch in batches:
            image_paths = batch.image_path if isinstance(batch.image_path, list) else [batch.image_path]
            pred_scores = batch.pred_score.reshape(-1)
            anomaly_maps = batch.anomaly_map

            for i, img_path in enumerate(image_paths):
                score = float(pred_scores[i])
                gt_cls = Path(img_path).parent.name
                is_defect = 0 if gt_cls == "good" else 1
                rows.append(
                    {
                        "image_path": str(img_path),
                        "defect_class": gt_cls,
                        "is_defect": is_defect,
                        "score": score,
                        "split": split,
                    }
                )
                if args.save_heatmaps:
                    image = cv2.imread(img_path)
                    if image is None:
                        raise OSError(f"Could not read {img_path}")
                    heatmap = normalized_heatmap(anomaly_maps[i], image.shape[1], image.shape[0])
                    heatmap_path = out_dir / "heatmaps" / split / gt_cls / f"{Path(img_path).stem}.png"
                    heatmap_path.parent.mkdir(parents=True, exist_ok=True)
                    colored = cv2.applyColorMap(np.rint(heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    if not cv2.imwrite(str(heatmap_path), colored):
                        raise OSError(f"Could not write {heatmap_path}")
                if split == "test" and n_overlays < args.num_overlays and gt_cls not in saved_classes:
                    save_overlay(
                        img_path,
                        anomaly_maps[i],
                        overlays_dir / f"{gt_cls}_{Path(img_path).stem}.png",
                        score,
                        gt_cls,
                    )
                    saved_classes.add(gt_cls)
                    n_overlays += 1

    score_rows = rows
    rows = [row for row in score_rows if row["split"] == "test"]
    calibration_rows = (
        [row for row in score_rows if row["split"] == "validation"] if args.cropped else rows
    )
    y_true = np.array([r["is_defect"] for r in rows], dtype=int)
    y_score = np.array([r["score"] for r in rows], dtype=float)
    cal_true = np.array([r["is_defect"] for r in calibration_rows], dtype=int)
    cal_score = np.array([r["score"] for r in calibration_rows], dtype=float)
    if any(set(labels) != {0, 1} for labels in (y_true, cal_true)):
        raise ValueError("Threshold evaluation requires both clean and defective images in each split")
    if not np.isfinite(y_score).all() or not np.isfinite(cal_score).all():
        raise ValueError("Anomaly scores must be finite")
    if args.cropped and {row["image_path"] for row in rows}.intersection(
        row["image_path"] for row in calibration_rows
    ):
        raise ValueError("Validation and held-out test images overlap")
    auroc = compute_auroc(y_true, y_score)
    sweep = sweep_thresholds(cal_true, cal_score)
    ops = pick_operating_points(sweep)

    # Per-class stats
    by_class = {}
    op_thr = ops["target_98_recall"]["threshold"]
    for cls in sorted({r["defect_class"] for r in rows}):
        cls_scores = [r["score"] for r in rows if r["defect_class"] == cls]
        flagged = sum(1 for s in cls_scores if s >= op_thr)
        by_class[cls] = {
            "count": len(cls_scores),
            "mean_score": round(float(np.mean(cls_scores)), 4),
            "min_score": round(float(np.min(cls_scores)), 4),
            "max_score": round(float(np.max(cls_scores)), 4),
            "flagged_at_op_thr": flagged,
        }

    # Save CSV, JSON, and tradeoff plot
    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "defect_class", "is_defect", "score", "split"])
        writer.writeheader()
        writer.writerows(score_rows)

    metrics = {
        "category": args.category,
        "data_root": str(args.data_root),
        "input_type": "stage1_crop" if args.cropped else "raw_image",
        "backbone": args.backbone,
        "coreset_sampling_ratio": args.coreset_sampling_ratio,
        "num_test_images": len(rows),
        "fit_seconds": round(fit_s, 2),
        "predict_seconds": round(pred_s, 2),
        "avg_ms_per_image": round((pred_s / max(len(rows), 1)) * 1000, 1),
        "auroc": round(auroc, 4),
        "operating_points": ops,
        "threshold_selection_split": "validation" if args.cropped else "test",
        "num_threshold_selection_images": len(calibration_rows),
        "held_out_operating_points": {
            name: sweep_thresholds(y_true, y_score, [point["threshold"]])[0]
            for name, point in ops.items()
        } if args.cropped else None,
        "per_class": by_class,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_tradeoff_plot(out_dir / "tradeoff_curve.png", sweep, cal_true, cal_score, ops)

    op98 = ops["target_98_recall"]
    op_f1 = ops["best_f1"]
    print("\n[Phase 2 Summary]")
    print(f"  AUROC                  : {auroc:.4f}")
    print(f"  Avg inference time     : {metrics['avg_ms_per_image']} ms/image")
    print(f"  Selected High-Recall Point      : thr={op98['threshold']:.4f} | "
          f"Recall={op98['recall']:.2%} | Clean Referral={op98['clean_referral_rate']:.2%}")
    print(f"  Op @ Best F1           : thr={op_f1['threshold']:.4f} | "
          f"Recall={op_f1['recall']:.2%} | Clean Referral={op_f1['clean_referral_rate']:.2%} | F1={op_f1['f1']:.4f}")
    if args.cropped:
        held_out = metrics["held_out_operating_points"]["target_98_recall"]
        print(f"  Held-out @ selected threshold: Recall={held_out['recall']:.2%} | "
              f"Clean Referral={held_out['clean_referral_rate']:.2%}")
    print(f"  Artifacts              : {out_dir}")


if __name__ == "__main__":
    main()
