"""Learn size and shape tolerances from good parts, and check new parts against them.

A spec is a YAML file. It can be learned from photos of good parts with `fit`, or
written by hand from the engineering drawing (e.g. length: {min: 24.5, max: 25.5}).
Only the features listed in a spec are checked, so a hand-written spec can be partial.

Usage:
    python -m geometry.tolerance fit --category screw \
        --images data/screw/train/good --out configs/geometry/screw.yaml [--mm-per-px 0.05]
    python -m geometry.tolerance check --spec configs/geometry/screw.yaml --image part.png
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from geometry.measure import FEATURE_KIND, UPPER_ONLY, load_rgb, measure_part, threshold_mask


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def fit_spec(measurements: list[dict], category: str, k: float = 4.0,
             min_relative: float = 0.02) -> dict:
    """Learn a band of median ± k robust sigmas (MAD) for each feature.

    The band is never narrower than the measurement resolution (1.5 px, or 1 degree),
    nor than min_relative of the median, so identical good parts do not produce a
    zero-width tolerance.
    """
    if len(measurements) < 5:
        raise ValueError("Fit a spec from at least 5 good parts")
    units = {m["unit"] for m in measurements}
    scales = {m["mm_per_px"] for m in measurements}
    if len(units) != 1 or len(scales) != 1:
        raise ValueError("All measurements must share one unit and calibration")
    unit, mm_per_px = units.pop(), scales.pop()
    names = set.intersection(*(set(m["features"]) for m in measurements))
    resolution = mm_per_px or 1.0
    features = {}
    for name in sorted(names):
        values = np.array([m["features"][name] for m in measurements], dtype=float)
        median = float(np.median(values))
        sigma = float(1.4826 * np.median(np.abs(values - median)))
        kind = FEATURE_KIND.get(name, "ratio")
        floor = {"length": 1.5 * resolution, "area": 1.5 * resolution * math.sqrt(max(median, 0)),
                 "angle": 1.0, "count": 0.5}.get(kind, 0.0)
        half = max(k * sigma, min_relative * abs(median), floor)
        band = {} if name in UPPER_ONLY else {"min": round(median - half, 4)}
        band.update({"max": round(median + half, 4), "median": round(median, 4),
                     "sigma": round(sigma, 4), "n": len(values)})
        features[name] = band
    return {"category": category, "unit": unit, "mm_per_px": mm_per_px, "k": k,
            "features": features}


def feature_unit(name: str, unit: str) -> str:
    kind = FEATURE_KIND.get(name)
    return {"length": f" {unit}", "area": f" {unit}²", "angle": "°"}.get(kind, "")


def check(measurement: dict, spec: dict) -> list[dict]:
    """Return one violation per feature outside its band (an empty list means in spec)."""
    if measurement["unit"] != spec["unit"]:
        raise ValueError(f"Measured in {measurement['unit']} but the spec is in {spec['unit']}")
    violations = []
    for name, band in spec["features"].items():
        value = measurement["features"].get(name)
        if value is None:
            violations.append({"feature": name, "value": None, "message": f"{name} could not be measured"})
            continue
        low, high = band.get("min"), band.get("max")
        if low is not None and value < low:
            violations.append({"feature": name, "value": value, "limit": low,
                               "message": f"{name} {value:g}{feature_unit(name, spec['unit'])} < min {low:g}"})
        elif high is not None and value > high:
            violations.append({"feature": name, "value": value, "limit": high,
                               "message": f"{name} {value:g}{feature_unit(name, spec['unit'])} > max {high:g}"})
    return violations


def borderline(measurement: dict, spec: dict, uncertainty: float) -> list[dict]:
    """Lengths too close to a limit, on either side, to call given the measuring uncertainty."""
    close = []
    for name, band in spec["features"].items():
        value = measurement["features"].get(name)
        # Pitch is averaged over many threads, so the single-edge uncertainty does not apply.
        if value is None or name == "thread_pitch" or FEATURE_KIND.get(name) != "length":
            continue
        limit = min((band[k] for k in ("min", "max") if k in band), key=lambda x: abs(value - x))
        if abs(value - limit) < uncertainty:
            unit = feature_unit(name, spec["unit"])
            close.append({"feature": name, "value": value, "limit": limit,
                          "message": f"{name} {value:g}{unit} is within {uncertainty:g}{unit} "
                                     f"of the limit {limit:g}"})
    return close


def inspect_geometry(mask, category: str, spec: dict | None, mm_per_px: float | None,
                     uncertainty: float = 0.0) -> dict:
    """Measure a mask and check it. Failures are returned as an error, never as a pass."""
    try:
        geometry = {**measure_part(mask, category, mm_per_px), "violations": [], "borderline": []}
        if spec:
            fitted = spec.get("mm_per_px")
            if fitted is not None and fitted != mm_per_px:
                raise ValueError(f"The spec was fitted at {fitted} mm per pixel, not {mm_per_px}")
            close = borderline(geometry, spec, uncertainty)
            unsure = {item["feature"] for item in close}
            geometry["borderline"] = close
            geometry["violations"] = [v for v in check(geometry, spec) if v["feature"] not in unsure]
        return geometry
    except ValueError as exc:
        return {"error": str(exc), "violations": [], "borderline": []}


def load_spec(path: Path) -> dict:
    spec = yaml.safe_load(Path(path).read_text())
    if not isinstance(spec, dict) or not isinstance(spec.get("features"), dict) or "unit" not in spec:
        raise ValueError(f"{path} is not a geometry spec")
    for name, band in spec["features"].items():
        if not isinstance(band, dict) or not ({"min", "max"} & set(band)):
            raise ValueError(f"Feature {name} in {path} needs a min or max")
    return spec


def geometry_decision(geometry: dict | None, enable_auto: bool) -> tuple[str, str] | None:
    """Routing from the geometry result; None when it gives no reason to stop.

    A part that could not be measured, or is too close to call, always goes to a person.
    """
    if not geometry:
        return None
    if geometry.get("error"):
        return "review", f"Size could not be measured: {geometry['error']}"
    violations = geometry.get("violations")
    if violations:
        reason = "Out of tolerance: " + "; ".join(v["message"] for v in violations[:3])
        unmeasured = any(v["value"] is None for v in violations)
        return ("fail" if enable_auto and not unmeasured else "review"), reason
    if geometry.get("borderline"):
        return "review", "Too close to call: " + "; ".join(
            b["message"] for b in geometry["borderline"][:3])
    return None


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Learn a spec from a folder of good-part photos")
    fit.add_argument("--category", required=True)
    fit.add_argument("--images", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--mm-per-px", type=float)
    fit.add_argument("--k", type=float, default=4.0)
    run = commands.add_parser("check", help="Check one photo against a spec")
    run.add_argument("--spec", type=Path, required=True)
    run.add_argument("--image", type=Path, required=True)
    run.add_argument("--mm-per-px", type=float, help="Calibration; defaults to the spec's own")
    run.add_argument("--uncertainty", type=float, default=0.0,
                     help="Measuring uncertainty in the spec's unit")
    args = parser.parse_args()

    if args.command == "fit":
        paths = _images(args.images)
        measurements, skipped = [], []
        for path in paths:
            try:
                measurements.append(measure_part(threshold_mask(load_rgb(path)), args.category,
                                                 args.mm_per_px))
            except ValueError as exc:
                skipped.append(f"{path}: {exc}")
        spec = fit_spec(measurements, args.category, args.k)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(yaml.safe_dump(spec, sort_keys=False))
        print(f"Fitted {len(spec['features'])} features from {len(measurements)} images -> {args.out}")
        for line in skipped:
            print(f"Skipped {line}")
    else:
        spec = load_spec(args.spec)
        try:
            mask = threshold_mask(load_rgb(args.image))
        except ValueError as exc:
            parser.exit(2, f"Not measured: {exc}\n")
        geometry = inspect_geometry(mask, spec["category"], spec,
                                    args.mm_per_px or spec.get("mm_per_px"), args.uncertainty)
        decision = geometry_decision(geometry, enable_auto=True) or ("pass", "Within every limit")
        print(json.dumps({"decision": decision[0], "reason": decision[1], **geometry}, indent=2))


if __name__ == "__main__":
    main()
