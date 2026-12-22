"""Score the size and shape checks on simulated bolts with exactly known dimensions.

    python -m benchmarks.run

"steady process" bolts vary the way a controlled machine does (Cp 1.33, centred). "good,
any size in band" bolts are spread evenly over the ISO band, so many sit right at a limit. Each defect is just outside the band, to find where detection starts.
Results describe the software only. A real camera, lens and panel will add error.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import zlib

import numpy as np

from benchmarks.render import render_bolt
from geometry.measure import threshold_mask
from geometry.standards import bolt_spec
from geometry.tolerance import geometry_decision, inspect_geometry

GOOD = "good, any size in band"
LENGTH, VIEW_MM = 40.0, 60.0
DEFECTS = {
    "0.1 mm too long": lambda p, s: p.update(length=s["shank_length"]["max"] + 0.1),
    "0.5 mm too short": lambda p, s: p.update(length=s["shank_length"]["min"] - 0.5),
    "shank 0.1 mm thin": lambda p, s: p.update(d=s["shank_diameter"]["min"] - 0.1),
    "head 0.2 mm low": lambda p, s: p.update(head_height=s["head_length"]["min"] - 0.2),
    "wrong thread pitch": lambda p, s: p.update(pitch=0.8 * p["pitch"]),
    "bent 1.5 degrees": lambda p, s: p.update(bend_deg=1.5),
    "bent 3 degrees": lambda p, s: p.update(bend_deg=3.0),
}
TRUTH = {"shank_length": "length", "shank_diameter": "d", "head_length": "head_height",
         "head_diameter": "head_width", "thread_pitch": "pitch"}


def run_case(job):
    size, name, count, mm_per_px, uncertainty = job
    rng = np.random.default_rng(zlib.crc32(f"{size}{name}".encode()))
    spec = bolt_spec(size, LENGTH)
    limits = spec["features"]
    pixels = round(VIEW_MM / mm_per_px)
    outcomes, errors = Counter(), defaultdict(list)
    for _ in range(count):
        def draw(feature):
            low, high = limits[feature]["min"], limits[feature]["max"]
            if name == "steady process":
                return float(np.clip(rng.normal((low + high) / 2, (high - low) / 8), low, high))
            return rng.uniform(low, high)
        part = {"length": draw("shank_length"), "d": draw("shank_diameter"),
                "head_height": draw("head_length"), "head_width": draw("head_diameter"),
                "pitch": limits["thread_pitch"]["min"] / 0.95}
        if name in DEFECTS:
            DEFECTS[name](part, limits)
        image = render_bolt(rng, **part, mm_per_px=mm_per_px, angle=rng.choice([0, 90, rng.uniform(0, 360)]),
                            light="toplight" if name == "ordinary lighting" else "backlight",
                            blur=rng.uniform(0.7, 1.5), shape=(pixels, pixels))
        try:
            geometry = inspect_geometry(threshold_mask(image), "screw", spec, mm_per_px, uncertainty)
        except ValueError as exc:
            geometry = {"error": str(exc)}
        decision = geometry_decision(geometry, enable_auto=True)
        outcomes[decision[0] if decision else "pass"] += 1
        if name == GOOD and "features" in geometry:
            for feature, key in TRUTH.items():
                if feature in geometry["features"]:
                    errors[feature].append(geometry["features"][feature] - part[key])
    return name, outcomes, dict(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mm-per-px", type=float, default=0.05)
    parser.add_argument("--uncertainty", type=float, help="mm; default is 1.5 pixels")
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark.json"))
    args = parser.parse_args()
    if args.uncertainty is None:
        args.uncertainty = 1.5 * args.mm_per_px
    jobs = [(size, name, count, args.mm_per_px, args.uncertainty)
            for size in ("M6", "M8", "M10", "M12")
            for name, count in [("steady process", 25), (GOOD, 25), ("ordinary lighting", 5)]
            + [(defect, 10) for defect in DEFECTS]]
    totals, errors = defaultdict(Counter), defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, outcomes, case_errors in pool.map(run_case, jobs):
            totals[name] += outcomes
            for feature, values in case_errors.items():
                errors[feature] += values
    print(f"{'case':30}{'parts':>7}{'pass':>7}{'review':>8}{'fail':>7}")
    for name, c in totals.items():
        print(f"{name:30}{sum(c.values()):7}{c['pass']:7}{c['review']:8}{c['fail']:7}")
    print(f"\n{'error on good parts, mm':26}{'mean':>8}{'worst':>8}")
    summary = {}
    for feature, values in errors.items():
        summary[feature] = {"mean": float(np.mean(values)), "worst": float(np.abs(values).max())}
        print(f"{feature:26}{summary[feature]['mean']:8.3f}{summary[feature]['worst']:8.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"mm_per_px": args.mm_per_px, "uncertainty": args.uncertainty, "outcomes": totals,
                                    "errors_mm": summary}, indent=2))


if __name__ == "__main__":
    main()
