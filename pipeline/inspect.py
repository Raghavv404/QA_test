"""Inspect a raw image using SAM2, the category's PatchCore checkpoint, and Ollama."""

import argparse
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from pipeline.reviews import ReviewStore
from stage1_seg.segment_and_crop import PartSegmenter, crop_and_normalize, get_device
from stage2.train_and_eval import normalized_heatmap
from stage3_vlm.classify import LABELS, classify


DEFAULT_ROOT = Path("outputs/phase4")
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def route(classification: dict | None, threshold: float, enable_auto: bool) -> tuple[str, str]:
    if classification is None:
        return "review", "Classifier unavailable"
    if classification["label"] == "unknown":
        return "review", "Defect type is uncertain"
    if classification["confidence"] <= threshold:
        return "review", "Confidence did not exceed the threshold"
    if not enable_auto:
        return "review", "Automatic decisions are disabled"
    return ("pass" if classification["label"] == "good" else "fail"), "Confidence exceeded the threshold"


def decode_image(data: bytes) -> Image.Image:
    if not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ValueError("Image must be between 1 byte and 10 MiB")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"} or source.width * source.height > 16_000_000:
                raise ValueError("Use a PNG or JPEG image of at most 16 megapixels")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("The upload is not a readable PNG or JPEG") from exc


class Inspector:
    def __init__(self, root: Path, config: Path, checkpoints: Path, enable_auto: bool):
        self.config = yaml.safe_load(config.read_text())
        self.store = ReviewStore(root)
        self.checkpoints = checkpoints
        self.enable_auto = enable_auto
        self.threshold = float(self.config["stage4"]["confidence_threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Confidence threshold must be in [0, 1]")
        self.device = get_device()
        self.segmenter = None
        self.models = {}

    @torch.inference_mode()
    def score(self, crop_path: Path, category: str):
        from anomalib.data import ImageBatch
        from anomalib.data.utils import read_image
        from anomalib.models import Patchcore

        if category not in self.models:
            checkpoint = (self.checkpoints / category / "Patchcore" / category
                          / "v0/weights/lightning/model.ckpt")
            self.models[category] = Patchcore.load_from_checkpoint(
                checkpoint, map_location="cpu", pre_trained=False, weights_only=False
            ).eval().to(self.device)
        model = self.models[category]
        image = read_image(crop_path, as_tensor=True).unsqueeze(0)
        batch = ImageBatch(image=model.pre_processor.transform(image).to(self.device))
        batch = model.predict_step(batch, 0)
        model.post_processor.post_process_batch(batch)
        score = float(batch.pred_score.item())
        if not math.isfinite(score) or not torch.isfinite(batch.anomaly_map).all():
            raise RuntimeError("PatchCore returned non-finite predictions")
        return score, batch.anomaly_map[0]

    def inspect(self, data: bytes, category: str) -> dict:
        if category not in LABELS:
            raise ValueError(f"Category must be one of {', '.join(LABELS)}")
        original = decode_image(data)
        start = time.monotonic()
        inspection_id = uuid4().hex
        folder = self.store.root / inspection_id
        folder.mkdir()
        original.save(folder / "original.png")
        result = {"id": inspection_id, "category": category, "decision": "review",
                  "classification": None, "anomaly_score": None, "timing_ms": {},
                  "confidence_threshold": self.threshold}
        paths = self.config["paths"]
        stage1 = self.config["stage1"]
        stage3 = self.config["stage3"]
        stage = "segmentation"
        try:
            step = time.monotonic()
            if self.segmenter is None:
                self.segmenter = PartSegmenter(
                    paths["sam2_checkpoint"], paths["sam2_config"], self.device,
                    stage1.get("encoder_size", 512), stage1.get("inspection_points_per_side", 4),
                    stage1.get("inspection_points_per_batch", 16),
                )
            rgb = np.array(original)
            selected, _, _ = self.segmenter.segment(rgb, category)
            if selected is None:
                raise RuntimeError("SAM2 did not produce a part mask")
            crop, _, _ = crop_and_normalize(
                rgb, selected["segmentation"], target_size=stage1["target_size"],
                pad_ratio=stage1["pad_ratio"],
            )
            Image.fromarray(crop).save(folder / "crop.png")
            result["timing_ms"][stage] = round(1000 * (time.monotonic() - step), 1)

            stage = "anomaly detection"
            step = time.monotonic()
            score, anomaly_map = self.score(folder / "crop.png", category)
            heatmap = normalized_heatmap(anomaly_map, crop.shape[1], crop.shape[0])
            heatmap = cv2.applyColorMap(np.rint(heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
            Image.fromarray(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)).save(folder / "heatmap.png")
            result["anomaly_score"] = score
            result["timing_ms"][stage] = round(1000 * (time.monotonic() - step), 1)

            stage = "classification"
            step = time.monotonic()
            result["classification"] = classify(
                folder / "crop.png", folder / "heatmap.png", score, category,
                stage3["model"], stage3["ollama_url"], 180,
            )
            result["timing_ms"][stage] = round(1000 * (time.monotonic() - step), 1)
            result["decision"], result["reason"] = route(
                result["classification"], self.threshold, self.enable_auto
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logging.warning("Inspection %s failed during %s: %s", inspection_id, stage, exc)
            result["reason"] = f"Inspection needs review after a {stage} error"
            result["timing_ms"][stage] = round(1000 * (time.monotonic() - step), 1)
        result["timing_ms"]["total"] = round(1000 * (time.monotonic() - start), 1)
        self.store.add(result)
        return result


def add_options(parser: argparse.ArgumentParser):
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/phase2_cropped"))
    parser.add_argument("--enable-auto", action="store_true", help="Enable confidence-based auto decisions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--category", choices=LABELS, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    inspector = Inspector(args.root, args.config, args.checkpoints, args.enable_auto)
    with args.image.open("rb") as image:
        print(json.dumps(inspector.inspect(image.read(MAX_IMAGE_BYTES + 1), args.category), indent=2))


if __name__ == "__main__":
    main()
