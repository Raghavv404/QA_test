"""Measure the size and shape of a part from its full-resolution segmentation mask.

PatchCore sees a crop that has been resized to a fixed square, so it cannot tell
a 20 mm screw from a 30 mm one. These measurements are taken on the original
mask, before any resizing, and are reported in pixels or, when a calibration is
given, in millimetres.

All measurements are rotation invariant: the part's long axis is found with PCA
and every pixel is projected onto that axis (u) and the axis across it (v).

Usage:
    python -m geometry.measure --category screw --image part.png [--mm-per-px 0.05]
    python -m geometry.measure --calibrate --image gauge_pin.png --known-length-mm 25
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


# How each feature behaves, used when tolerances are learned and scaled.
#   length: scales with mm_per_px      area: scales with mm_per_px squared
#   angle:  degrees                    ratio/count: dimensionless
FEATURE_KIND = {
    "length": "length", "width": "length", "area": "area",
    "solidity": "ratio", "aspect_ratio": "ratio",
    "head_diameter": "length", "head_length": "length",
    "shank_diameter": "length", "shank_length": "length",
    "straightness": "length", "bend_angle_deg": "angle", "thread_pitch": "length",
    "across_flats": "length", "across_corners": "length",
    "outer_diameter": "length", "radius_min": "length", "radius_max": "length",
    "hole_count": "count", "hole_diameter": "length",
    "hole_circularity": "ratio", "hole_offset": "length",
}
MIN_CONTRAST = 100   # grey levels between part and background
MAX_EDGE_BLUR = 1.5  # in-between pixels per outline pixel
# Features where only a maximum makes sense: a straighter screw is never a defect.
UPPER_ONLY = {"straightness", "bend_angle_deg", "hole_offset"}


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected foreground region, holes included."""
    mask = np.asarray(mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        raise ValueError("The mask is empty")
    index = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    return labels == index


def check_silhouette(gray: np.ndarray, part: np.ndarray):
    """Refuse photos whose outline cannot be trusted, instead of measuring them wrongly.

    Glare and shadows leave pixels between the part's and the background's brightness.
    Under a backlight only the thin edge does.
    """
    dark, bright = sorted((float(np.median(gray[part])), float(np.median(gray[~part]))))
    contrast = bright - dark
    if contrast < MIN_CONTRAST:
        raise ValueError(f"Contrast is too low to measure ({contrast:.0f}, need {MIN_CONTRAST}): "
                         "use a backlight")
    between = (gray > dark + 0.25 * contrast) & (gray < bright - 0.25 * contrast)
    edge = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    ratio = float(between.sum()) / max(1, int(edge.sum()))
    if ratio > MAX_EDGE_BLUR:
        raise ValueError(f"The outline is blurred or shadowed ({ratio:.1f}, limit {MAX_EDGE_BLUR}): "
                         "refocus, clean the panel or use a backlight")


def threshold_mask(rgb: np.ndarray, strict: bool = True) -> np.ndarray:
    """Segment a part on a plain, evenly lit backdrop with Otsu thresholding.

    Polarity is chosen so the image border is background. With strict, a photo that is
    not a clean silhouette raises ValueError.
    """
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate((binary[0], binary[-1], binary[:, 0], binary[:, -1]))
    if border.mean() > 127:
        binary = 255 - binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    part = largest_component(binary > 0)
    if strict:
        check_silhouette(gray, part)
    return part


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(int(window), len(values)))
    if window <= 1:
        return values.astype(float)
    padded = np.pad(values.astype(float), (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def axis_profile(mask: np.ndarray) -> dict:
    """Project the mask onto its principal axes and return per-slice width and centre."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        raise ValueError("The mask is too small to measure")
    points = np.column_stack((xs, ys)).astype(float)
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    major, minor = vectors[:, 1], vectors[:, 0]
    u = (points - centre) @ major
    v = (points - centre) @ minor
    bins = np.floor(u - u.min()).astype(int)
    size = bins.max() + 1
    low = np.full(size, np.inf)
    high = np.full(size, -np.inf)
    np.minimum.at(low, bins, v)
    np.maximum.at(high, bins, v)
    filled = np.isfinite(low)
    # Slices without pixels (rare, from rotation rounding) take their neighbours' values.
    index = np.arange(size)
    low = np.interp(index, index[filled], low[filled])
    high = np.interp(index, index[filled], high[filled])
    return {
        "length": float(u.max() - u.min() + 1),
        "low": low - 0.5, "high": high + 0.5, "u": u - u.min(), "v": v,
        "minor_extent": float(v.max() - v.min() + 1),
    }


def _contour_stats(mask: np.ndarray):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_NONE)
    outer_index = max((i for i in range(len(contours)) if hierarchy[0][i][3] == -1),
                      key=lambda i: cv2.contourArea(contours[i]))
    holes = [contours[i] for i in range(len(contours)) if hierarchy[0][i][3] == outer_index]
    return contours[outer_index], holes


def _rolling(values: np.ndarray, window: int, largest: bool) -> np.ndarray:
    kernel = np.ones((max(1, int(window)), 1), np.uint8)
    operation = cv2.dilate if largest else cv2.erode
    return operation(values.astype(np.float32).reshape(-1, 1), kernel).ravel()


def _strip_length(v: np.ndarray, half_width: float) -> float:
    """Length of a strip of pixels centred on v = 0: its weighted area over its width.

    The strip's soft (raised cosine) sides stop whole pixel rows from dropping in or out
    when the part lies parallel to the pixel grid.
    """
    weights = 0.5 * (1 + np.cos(np.pi * v[np.abs(v) < half_width] / half_width))
    return float(weights.sum() / half_width)


def thread_pitch(edge: np.ndarray) -> float | None:
    """Pitch in slices from one shank edge, or None when no clear thread is visible."""
    n = len(edge)
    if n < 40:
        return None
    t = np.arange(n)
    ripple = edge - np.polyval(np.polyfit(t, edge, 2), t)
    size = 16 * n
    power = np.abs(np.fft.rfft(ripple * np.hanning(n), size)) ** 2
    frequency = np.fft.rfftfreq(size)
    band = (frequency >= 5 / n) & (frequency <= 0.25)  # at least 5 threads, 4 px each
    if not band.any() or ripple.std() < 0.5:
        return None
    peak = int(np.flatnonzero(band)[power[band].argmax()])
    near = np.abs(frequency - frequency[peak]) < 2 / n
    if power[near & band].sum() < 0.5 * power[band].sum():
        return None
    return float(1 / frequency[peak])


def screw_features(profile: dict) -> dict:
    low, high = profile["low"], profile["high"]
    n = len(low)
    smooth = _smooth(high - low, n / 50)
    end = max(1, int(0.15 * n))
    u = profile["u"]
    if smooth[-end:].mean() > smooth[:end].mean():  # put the head at t = 0
        low, high, smooth, u = low[::-1], high[::-1], smooth[::-1], u.max() - u
    width = high - low
    rough_head = float(smooth[: max(1, int(0.4 * n))].max())
    rough_shank = float(np.median(smooth[int(0.5 * n): max(int(0.5 * n) + 1, int(0.9 * n))]))
    peak = int(np.argmax(smooth[: max(1, int(0.4 * n))]))
    below = np.nonzero(width[peak:] <= (rough_head + rough_shank) / 2)[0]
    head_length = float(peak + below[0]) if len(below) else float(n)
    head = width[int(0.2 * head_length): max(int(0.2 * head_length) + 1, int(0.8 * head_length))]
    # Pixel area over strip width gives lengths to a fraction of a pixel. Taking the
    # outermost pixels instead would always read about one pixel too long.
    inside = slice(int(0.2 * head_length), max(int(0.2 * head_length) + 1, int(0.8 * head_length)))
    axis = float(np.median((low[inside] + high[inside]) / 2))
    offset = np.abs(profile["v"] - axis)
    inner, outer = 0.575 * rough_shank, 0.4 * rough_head  # overhang, clear of the threads
    overall = _strip_length(profile["v"] - axis, 0.4 * rough_shank)
    if outer - inner >= 4:
        near_head = offset[u < 1.5 * head_length]
        height = _strip_length(near_head - (inner + outer) / 2, (outer - inner) / 2) / 2
    else:
        height = head_length
    features = {"head_diameter": float(np.median(head)), "head_length": height,
                "shank_length": overall - height}

    start, stop = int(head_length + 0.05 * n), int(0.95 * n)
    if stop - start < 20:
        raise ValueError("The shank is too short to measure")
    t = np.arange(start, stop, dtype=float)
    low, high = low[start:stop], high[start:stop]
    pitch = thread_pitch(high)
    # Crests on the two sides are half a pitch apart, so the major diameter is the gap
    # between the crest envelopes. The averaged width would be too small.
    window = int(round(1.5 * pitch)) if pitch else max(3, n // 50)
    top, bottom = _rolling(high, window, True), _rolling(low, window, False)
    centre = _smooth((top + bottom) / 2, window)
    trim = min(window, len(t) // 5)
    t, centre = t[trim:-trim], centre[trim:-trim]
    half = len(t) // 2
    first, second = np.polyfit(t[:half], centre[:half], 1), np.polyfit(t[half:], centre[half:], 1)
    line = np.polyfit(t, centre, 1)
    features.update({
        "shank_diameter": float(np.median((top - bottom)[trim:-trim])) * math.cos(math.atan(line[0])),
        "straightness": float(np.abs(centre - np.polyval(line, t)).max()),
        "bend_angle_deg": abs(math.degrees(math.atan(first[0]) - math.atan(second[0]))),
    })
    if pitch:
        features["thread_pitch"] = pitch
    return features


def caliper_widths(contour: np.ndarray) -> tuple[float, float]:
    """Smallest and largest width between parallel jaws: across flats and across corners."""
    hull = cv2.convexHull(contour)[:, 0, :].astype(float)
    angles = np.radians(np.arange(0, 180, 0.25))
    reach = hull @ np.vstack((np.cos(angles), np.sin(angles)))
    widths = reach.max(axis=0) - reach.min(axis=0) + 1
    return float(widths.min()), float(widths.max())


def nut_features(mask: np.ndarray) -> dict:
    outer, holes = _contour_stats(mask)
    moments = cv2.moments(outer)
    if moments["m00"] <= 0:
        raise ValueError("The nut outline has no area")
    cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    radii = np.hypot(outer[:, 0, 0] - cx, outer[:, 0, 1] - cy)
    (_, _), radius = cv2.minEnclosingCircle(outer)
    across_flats, across_corners = caliper_widths(outer)
    features = {
        "across_flats": across_flats, "across_corners": across_corners,
        "outer_diameter": float(2 * radius),
        "radius_min": float(radii.min()), "radius_max": float(radii.max()),
        "hole_count": float(len(holes)),
    }
    if holes:
        hole = max(holes, key=cv2.contourArea)
        area = cv2.contourArea(hole)
        perimeter = cv2.arcLength(hole, True)
        hm = cv2.moments(hole)
        if area > 0 and perimeter > 0 and hm["m00"] > 0:
            features.update({
                "hole_diameter": float(math.sqrt(4 * area / math.pi)),
                "hole_circularity": float(4 * math.pi * area / perimeter ** 2),
                "hole_offset": float(math.hypot(hm["m10"] / hm["m00"] - cx,
                                                hm["m01"] / hm["m00"] - cy)),
            })
    return features


def measure_part(mask: np.ndarray, category: str, mm_per_px: float | None = None) -> dict:
    """Return {"unit", "mm_per_px", "features"} for the largest part in the mask."""
    if mm_per_px is not None and not (math.isfinite(mm_per_px) and mm_per_px > 0):
        raise ValueError("mm_per_px must be a positive number")
    mask = largest_component(mask)
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("The part touches the edge of the photo, so it may be cut off")
    profile = axis_profile(mask)
    outer, _ = _contour_stats(mask)
    hull_area = cv2.contourArea(cv2.convexHull(outer))
    features = {
        "length": profile["length"], "width": profile["minor_extent"],
        "area": float(mask.sum()),
        "solidity": float(cv2.contourArea(outer) / hull_area) if hull_area > 0 else 0.0,
        "aspect_ratio": profile["length"] / profile["minor_extent"],
    }
    if category == "screw":
        features.update(screw_features(profile))
    elif category == "metal_nut":
        features.update(nut_features(mask))
    scale = mm_per_px or 1.0
    for name, value in features.items():
        kind = FEATURE_KIND.get(name)
        if kind == "length":
            features[name] = value * scale
        elif kind == "area":
            features[name] = value * scale ** 2
    features = {name: round(float(value), 4) for name, value in features.items()}
    if not all(math.isfinite(value) for value in features.values()):
        raise ValueError("Measurement produced a non-finite value")
    return {"unit": "mm" if mm_per_px else "px", "mm_per_px": mm_per_px, "features": features}


def load_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--category", default="generic")
    parser.add_argument("--mm-per-px", type=float)
    parser.add_argument("--calibrate", action="store_true",
                        help="Print mm_per_px from a photo of a reference part of known length")
    parser.add_argument("--known-length-mm", type=float)
    args = parser.parse_args()
    mask = threshold_mask(load_rgb(args.image))
    if args.calibrate:
        if not args.known_length_mm or args.known_length_mm <= 0:
            parser.error("--calibrate needs a positive --known-length-mm")
        length_px = measure_part(mask, "generic")["features"]["length"]
        print(json.dumps({"length_px": length_px,
                          "mm_per_px": round(args.known_length_mm / length_px, 6)}, indent=2))
        return
    print(json.dumps(measure_part(mask, args.category, args.mm_per_px), indent=2))


if __name__ == "__main__":
    main()
