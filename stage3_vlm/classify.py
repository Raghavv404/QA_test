"""Classify Stage 1 crops with Stage 2 heatmaps using a local Ollama model."""

import argparse
import base64
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request

from PIL import Image


LABELS = {
    "metal_nut": ("good", "bent", "color", "flip", "scratch"),
    "screw": ("good", "manipulated_front", "scratch_head", "scratch_neck",
              "thread_side", "thread_top"),
}
DESCRIPTIONS = {
    "good": "no visible defect",
    "bent": "bent edge or tab",
    "color": "discoloration",
    "flip": "upside-down nut",
    "scratch": "surface scratch",
    "manipulated_front": "deformed screw tip",
    "scratch_head": "scratch on the screw head",
    "scratch_neck": "scratch on the unthreaded neck",
    "thread_side": "damage along the side of the threads",
    "thread_top": "damage at the tip of the threaded section",
    "unknown": "defect type is unclear",
}


def classify(crop: Path, heatmap: Path, score: float, category: str, model: str,
             url: str, timeout: int, *, num_gpu: int | None = None, crop_only: bool = False) -> dict:
    """Return a validated label and the model's self-reported confidence."""
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("PatchCore score must be between 0 and 1")
    labels = (*LABELS[category], "unknown")
    schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": labels},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["label", "confidence"],
        "additionalProperties": False,
    }
    with Image.open(crop) as source, Image.open(heatmap) as anomaly:
        source = source.convert("RGB")
        if anomaly.size != source.size:
            raise ValueError(f"Heatmap does not match crop dimensions: {heatmap}")
        panel = Image.new("RGB", (source.width * 2, source.height))
        panel.paste(source, (0, 0))
        panel.paste(anomaly.convert("RGB"), (source.width, 0))
        buffer = BytesIO()
        (source if crop_only else panel).save(buffer, format="PNG")
    choices = ", ".join(f"{label} ({DESCRIPTIONS[label]})" for label in labels)
    payload = {
        "model": model,
        "prompt": (
            f"Inspect one {category.replace('_', ' ')}. The left panel is the actual crop. "
            "The right panel is in the same coordinates and highlights relative anomaly intensity "
            "from blue (low) to red (high). Heatmap colors are artificial. "
            f"The PatchCore anomaly score is {score:.4f} on a 0 to 1 scale. "
            f"Pick exactly one label: {choices}. Prefer visible evidence in the left panel. "
            "Use unknown if the type cannot be determined. Return only JSON with label and "
            "confidence, where confidence is your estimated probability that the label is correct."
        ),
        "images": [base64.b64encode(buffer.getvalue()).decode("ascii")],
        "format": schema,
        "options": {"temperature": 0, "num_predict": 128},
        "stream": False,
    }
    if crop_only:
        payload["prompt"] = (
            f"Inspect this {category.replace('_', ' ')} for visible damage. "
            f"Choose one label: {choices}. Check the outline, opening and surface. "
            "A crack, break or distorted opening rules out good. Use unknown for "
            "unlisted damage, incomplete views or uncertain evidence. Return JSON "
            "with label and confidence between 0 and 1."
        )
    if num_gpu is not None:
        payload["options"]["num_gpu"] = num_gpu
    request = urllib.request.Request(url, json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    try:
        result = json.loads(body["response"])
        if not isinstance(result, dict) or set(result) != {"label", "confidence"}:
            raise ValueError("Expected exactly label and confidence")
        confidence = result["confidence"]
        if result["label"] not in labels or type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError("Unsupported label or confidence outside [0, 1]")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid structured response from {model}: {exc}") from exc
    return {**result, "model": model, "elapsed_ms": round((time.monotonic() - started) * 1000, 1)}


def summarize(rows: list[dict], labels: tuple[str, ...]) -> dict:
    predictions = (*labels, "unknown")
    confusion = {actual: dict.fromkeys(predictions, 0) for actual in labels}
    for row in rows:
        confusion[row["actual"]][row["label"]] += 1
    accepted = [row for row in rows if row["confidence"] > 0.95 and row["label"] != "unknown"]
    bins = []
    for lower, upper in zip((0, 0.5, 0.8, 0.95), (0.5, 0.8, 0.95, 1)):
        group = [
            row for row in rows
            if (row["confidence"] >= lower if lower == 0 else row["confidence"] > lower)
            and row["confidence"] <= upper
        ]
        if group:
            bins.append({
                "upper_confidence": upper, "count": len(group),
                "mean_confidence": sum(row["confidence"] for row in group) / len(group),
                "accuracy": sum(row["label"] == row["actual"] for row in group) / len(group),
            })
    return {
        "count": len(rows),
        "accuracy": sum(row["label"] == row["actual"] for row in rows) / len(rows),
        "confusion_matrix": confusion,
        "confidence_bins": bins,
        "above_95_percent": {
            "count": len(accepted),
            "coverage": len(accepted) / len(rows),
            "accuracy": sum(row["label"] == row["actual"] for row in accepted) / len(accepted)
            if accepted else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True, choices=LABELS)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Stage 2 output directory containing scores.csv and heatmaps/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="llava-phi3")
    parser.add_argument("--url", default="http://127.0.0.1:11434/api/generate")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--num-gpu", type=int, help="Number of GPU layers; use 0 for CPU inference")
    parser.add_argument("--per_class", type=int, default=2,
                        help="Examples per class per split, or 0 for all available images")
    parser.add_argument("--crop-only", action="store_true")
    args = parser.parse_args()
    if args.per_class < 0 or args.timeout <= 0:
        parser.error("--per_class must be nonnegative and --timeout must be positive")
    with (args.inputs / "scores.csv").open(newline="", encoding="utf-8") as file:
        candidates = sorted(csv.DictReader(file), key=lambda row: row["image_path"])
    output = {"category": args.category, "model": args.model, "predictions": [], "metrics": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        for label in LABELS[args.category]:
            group = [row for row in candidates if row["split"] == split and row["defect_class"] == label]
            if not group:
                parser.error(f"No {label} images in {split} for {args.category}")
            for row in group[:args.per_class or None]:
                crop = Path(row["image_path"])
                heatmap = args.inputs / "heatmaps" / split / label / f"{crop.stem}.png"
                try:
                    result = classify(crop, heatmap, float(row["score"]), args.category,
                                      args.model, args.url, args.timeout, num_gpu=args.num_gpu, crop_only=args.crop_only)
                except urllib.error.HTTPError as exc:
                    parser.exit(1, f"Ollama rejected the request (HTTP {exc.code}): {exc.read().decode(errors='replace')}\n")
                except (OSError, ValueError) as exc:
                    parser.exit(1, f"Phase 3 failed for {crop}: {exc}\n")
                output["predictions"].append({
                    **result, "actual": label, "split": split, "crop": str(crop),
                    "anomaly_score": float(row["score"]),
                })
        output["metrics"][split] = summarize(
            [row for row in output["predictions"] if row["split"] == split], LABELS[args.category]
        )
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(output['predictions'])} predictions and metrics to {args.output}")


if __name__ == "__main__":
    main()
