"""Build a tolerance spec from a standard fastener size, with no sample parts needed.

    python -m geometry.standards bolt --size M8 --length 40 --out configs/geometry/screw.yaml
    python -m geometry.standards nut --size M8 --out configs/geometry/metal_nut.yaml

Covers ISO 4017 fully threaded hex screws and ISO 4032 hex nuts, product grade A,
coarse thread, uncoated (6g / 6H). The Indian equivalents are in the IS 1364 series.

SOURCES. Head and across-flats limits were read from fasteners.eu (ISO 4017, ISO 4032)
and agree with wermac.org except M10/M12, where wermac lists the older DIN widths.
Thread and length limits follow the ISO 965-1 and ISO 286-1 formulas and were not read
from the standards themselves. Check every number against a purchased copy of the
standard, or the customer's drawing, before accepting or rejecting real parts.
"""

import argparse
import math
from pathlib import Path

import yaml


# size: pitch, across flats min/max, head height min/max, external major diameter 6g min/max,
#       internal minor diameter 6H min/max, nominal diameter   (mm)
SIZES = {
    "M5": (0.8, 7.78, 8.0, 3.35, 3.65, 4.826, 4.976, 4.134, 4.334, 5),
    "M6": (1.0, 9.78, 10.0, 3.85, 4.15, 5.794, 5.974, 4.917, 5.153, 6),
    "M8": (1.25, 12.73, 13.0, 5.15, 5.45, 7.760, 7.972, 6.647, 6.912, 8),
    "M10": (1.5, 15.73, 16.0, 6.22, 6.58, 9.732, 9.968, 8.376, 8.676, 10),
    "M12": (1.75, 17.73, 18.0, 7.32, 7.68, 11.701, 11.966, 10.106, 10.441, 12),
    "M16": (2.0, 23.67, 24.0, 9.82, 10.18, 15.682, 15.962, 13.835, 14.210, 16),
}
# js15 is plus or minus half of the ISO 286-1 IT15 value: (length up to, IT15)
IT15 = ((10, 0.58), (18, 0.70), (30, 0.84), (50, 1.00), (80, 1.20), (120, 1.40), (150, 1.60))


def _size(size: str):
    if size not in SIZES:
        raise ValueError(f"Unknown size {size}: choose from {', '.join(SIZES)}")
    return SIZES[size]


def _spec(category: str, standard: str, features: dict) -> dict:
    return {"category": category, "unit": "mm", "standard": standard,
            "features": {name: {k: round(v, 3) for k, v in band.items()}
                         for name, band in features.items()}}


def bolt_spec(size: str, length: float) -> dict:
    """Side view of a hex screw. The head may show any width from flats to corners."""
    pitch, s_min, s_max, k_min, k_max, d_min, d_max, _, _, d = _size(size)
    if not 2 * d <= length <= min(10 * d, 150):
        raise ValueError(f"Length must be {2 * d} to {min(10 * d, 150)} mm for {size} grade A")
    half = next(it for limit, it in IT15 if length <= limit) / 2
    return _spec("screw", f"ISO 4017 {size}x{length:g} grade A", {
        "shank_length": {"min": length - half, "max": length + half},
        "head_length": {"min": k_min, "max": k_max},
        "head_diameter": {"min": s_min, "max": s_max / math.cos(math.pi / 6)},
        "shank_diameter": {"min": d_min, "max": d_max},
        # Tells M8x1.25 from M8x1. The standard limits pitch diameter, not visible pitch.
        "thread_pitch": {"min": 0.95 * pitch, "max": 1.05 * pitch},
        # Screening limit chosen by us, not a value from the standard.
        "bend_angle_deg": {"max": 1.0},
    })


def nut_spec(size: str) -> dict:
    """Top view of a hex nut. Nut height cannot be seen from above."""
    _, s_min, s_max, _, _, _, _, hole_min, hole_max, _ = _size(size)
    return _spec("metal_nut", f"ISO 4032 {size} grade A", {
        "across_flats": {"min": s_min, "max": s_max},
        "hole_count": {"min": 1, "max": 1},
        "hole_diameter": {"min": hole_min, "max": hole_max},
        # Screening limit chosen by us, not a value from the standard.
        "hole_offset": {"max": 0.2},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("bolt", "nut"))
    parser.add_argument("--size", required=True, choices=SIZES)
    parser.add_argument("--length", type=float, help="Length under the head in mm (bolts)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "bolt" and args.length is None:
        parser.error("bolt needs --length")
    try:
        spec = bolt_spec(args.size, args.length) if args.kind == "bolt" else nut_spec(args.size)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(spec, sort_keys=False))
    print(f"{spec['standard']} -> {args.out}")


if __name__ == "__main__":
    main()
