"""Decide pass, fail or review from the size check and the PatchCore score."""

from geometry.tolerance import geometry_decision

CATEGORIES = ("metal_nut", "screw")


def route(score: float, limits: tuple[float, float] | None, enable_auto: bool,
          suspect: bool = False, geometry: dict | None = None) -> tuple[str, str]:
    """A part passes by itself only if its size was checked and its surface score is clear."""
    if suspect:
        return "review", "Check part coverage in the crop"
    stop = geometry_decision(geometry, enable_auto)
    if stop is not None:
        return stop
    if limits is None:
        return "review", "Validation scores unavailable"
    low, high = limits
    if low <= score <= high:
        return "review", "PatchCore score is in the validation uncertainty range"
    if score > high:
        return ("fail" if enable_auto else "review"), "PatchCore found an unusual surface"
    if not geometry or not geometry.get("spec"):
        return "review", "No size spec for this part type"
    if not enable_auto:
        return "review", "Automatic decisions are disabled"
    return "pass", "Size is within limits and the surface looks normal"
