"""Where to draw the outline and dimension lines on a photo. The numbers come from geometry/."""

import math

import cv2
import numpy as np

from geometry.measure import _contour_stats


def outline(mask: np.ndarray) -> list[list[list[int]]]:
    outer, holes = _contour_stats(mask)
    return [cv2.approxPolyDP(c, 0.8, True)[:, 0, :].tolist() for c in (outer, *holes)
            if cv2.contourArea(c) > 50]


def _line(feature, start, end, anchors=()):
    """A dimension line, with thin lines from each anchor on the part to its end."""
    return {"feature": feature, "points": [np.round(p, 1).tolist() for p in (start, end)],
            "anchors": [np.round(p, 1).tolist() for p in anchors]}


def bolt_lines(mask: np.ndarray, px: dict) -> list[dict]:
    """px holds the measured features in pixels."""
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(float)
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    along, across = vectors[:, 1], vectors[:, 0]
    u, v = (points - centre) @ along, (points - centre) @ across
    span = u.max() - u.min()
    if np.ptp(v[u > u.max() - 0.1 * span]) > np.ptp(v[u < u.min() + 0.1 * span]):
        along, u = -along, -u  # the head is at the low end
    start, end = u.min(), u.max()
    head, shank, height = px["head_diameter"] / 2, px["shank_diameter"] / 2, px["head_length"]
    in_head = u < start + 0.8 * height
    axis = (v[in_head].min() + v[in_head].max()) / 2
    gap = 0.35 * head

    def at(du, dv):
        return centre + du * along + (axis + dv) * across

    under = start + height
    lines = [
        _line("shank_length", at(under, head + gap), at(end, head + gap),
              (at(under, head), at(end, shank))),
        _line("head_length", at(start, -head - gap), at(under, -head - gap),
              (at(start, -head), at(under, -head))),
        _line("head_diameter", at(start - gap, -head), at(start - gap, head),
              (at(start, -head), at(start, head))),
    ]
    middle = under + 0.3 * (end - under)
    near = np.abs(u - middle) < 0.03 * span
    shift = (v[near].min() + v[near].max()) / 2 - axis
    lines.append(_line("shank_diameter", at(middle, shift - shank), at(middle, shift + shank)))
    # Centre line of the first half of the shank, carried on to the tip: a bent bolt leaves it.
    stations = np.linspace(under + 0.08 * span, under + 0.42 * (end - under), 12)
    window = max(4.0, 0.03 * span)
    centres = [np.mean([v[np.abs(u - s) < window].min(), v[np.abs(u - s) < window].max()]) - axis
               for s in stations]
    slope, base = np.polyfit(stations, centres, 1)
    lines.append(_line("bend_angle_deg", at(under, slope * under + base), at(end, slope * end + base)))
    return lines


def nut_lines(mask: np.ndarray, px: dict) -> list[dict]:
    outer, holes = _contour_stats(mask)
    hull = cv2.convexHull(outer)[:, 0, :].astype(float)
    angles = np.radians(np.arange(0, 180, 0.25))
    reach = hull @ np.vstack((np.cos(angles), np.sin(angles)))
    angle = angles[int(np.argmin(reach.max(axis=0) - reach.min(axis=0)))]
    direction = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-direction[1], direction[0]])
    if side[1] < 0:
        side = -side  # keep the line below the nut
    low, high = (hull @ direction).min(), (hull @ direction).max()
    edge = (hull @ side).max()
    middle = float(np.mean([(hull @ side).min(), edge]))
    offset = edge + 0.08 * (high - low)
    lines = [_line("across_flats", low * direction + offset * side, high * direction + offset * side,
                   (low * direction + middle * side, high * direction + middle * side))]
    if holes and "hole_diameter" in px:
        moments = cv2.moments(max(holes, key=cv2.contourArea))
        centre = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        radius = px["hole_diameter"] / 2 * direction
        lines.append(_line("hole_diameter", centre - radius, centre + radius))
    return lines
