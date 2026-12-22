"""Geometry checks on synthetic parts with known dimensions."""

import math

import cv2
import numpy as np
import pytest

from geometry.measure import measure_part, threshold_mask
from benchmarks.render import render_bolt, render_nut
from geometry.standards import bolt_spec, nut_spec
from geometry.tolerance import check, fit_spec, geometry_decision, inspect_geometry


def _rotate(points, angle, centre):
    a = math.radians(angle)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (np.asarray(points, float) - centre) @ rotation.T + centre


def draw_screw(angle=0.0, length=300, head_len=40, head_d=60, shank_d=30,
               bend_deg=0.0, size=600):
    """A screw lying along +x from its head, rotated by angle; bend tilts the far half."""
    mask = np.zeros((size, size), np.uint8)
    centre = np.array([size / 2, size / 2])
    x0 = size / 2 - length / 2
    head = [(x0, -head_d / 2), (x0 + head_len, -head_d / 2),
            (x0 + head_len, head_d / 2), (x0, head_d / 2)]
    shank_len = length - head_len
    kink = np.array([x0 + head_len + shank_len / 2, 0.0])
    first = [(x0 + head_len - 1, -shank_d / 2), (kink[0], -shank_d / 2),
             (kink[0], shank_d / 2), (x0 + head_len - 1, shank_d / 2)]
    rest = shank_len / 2
    second = [(kink[0], -shank_d / 2), (kink[0] + rest, -shank_d / 2),
              (kink[0] + rest, shank_d / 2), (kink[0], shank_d / 2)]
    second = _rotate(second, bend_deg, kink)
    for polygon in (head, first, second):
        pts = _rotate(np.asarray(polygon) + [0, size / 2], angle, centre)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    if bend_deg:
        cv2.circle(mask, tuple(np.round(_rotate([kink + [0, size / 2]], angle, centre)[0]).astype(int)),
                   shank_d // 2, 1, -1)
    return mask.astype(bool)


def draw_nut(outer=200, hole=90, hole_shift=0, size=400):
    mask = np.zeros((size, size), np.uint8)
    c = size // 2
    cv2.circle(mask, (c, c), outer // 2, 1, -1)
    cv2.circle(mask, (c + hole_shift, c), hole // 2, 0, -1)
    return mask.astype(bool)


@pytest.mark.parametrize("angle", [0, 30, 77, 135, 180, 251])
def test_screw_dimensions_do_not_depend_on_rotation(angle):
    f = measure_part(draw_screw(angle), "screw")["features"]
    assert f["length"] == pytest.approx(300, abs=3)
    assert f["head_diameter"] == pytest.approx(60, abs=3)
    assert f["shank_diameter"] == pytest.approx(30, abs=3)
    assert f["head_length"] == pytest.approx(40, abs=4)
    assert f["bend_angle_deg"] < 1.0
    assert f["straightness"] < 1.5


def test_bent_screw_is_measured_as_bent():
    straight = measure_part(draw_screw(20), "screw")["features"]
    bent = measure_part(draw_screw(20, bend_deg=8), "screw")["features"]
    assert bent["bend_angle_deg"] == pytest.approx(8, abs=2)
    assert bent["straightness"] > straight["straightness"] + 3


def test_calibration_converts_to_millimetres():
    result = measure_part(draw_screw(45), "screw", mm_per_px=0.05)
    assert result["unit"] == "mm"
    assert result["features"]["length"] == pytest.approx(15.0, abs=0.15)
    assert result["features"]["bend_angle_deg"] < 1.0  # angles are not scaled


def test_nut_hole_size_and_offset():
    centred = measure_part(draw_nut(), "metal_nut")["features"]
    assert centred["outer_diameter"] == pytest.approx(200, abs=3)
    assert centred["hole_diameter"] == pytest.approx(90, abs=3)
    assert centred["hole_count"] == 1
    assert centred["hole_offset"] < 1.5
    shifted = measure_part(draw_nut(hole_shift=15), "metal_nut")["features"]
    assert shifted["hole_offset"] == pytest.approx(15, abs=2)


def test_threshold_mask_finds_dark_part_on_light_background():
    image = np.full((600, 600, 3), 210, np.uint8)
    image[draw_screw(30)] = 60
    mask = threshold_mask(image)
    assert measure_part(mask, "screw")["features"]["length"] == pytest.approx(300, abs=4)


@pytest.fixture(scope="module")
def screw_spec():
    rng = np.random.default_rng(0)
    goods = [measure_part(draw_screw(rng.uniform(0, 360), length=300 + int(rng.integers(-2, 3))),
                          "screw") for _ in range(20)]
    return fit_spec(goods, "screw")


def test_good_screws_pass_the_learned_spec(screw_spec):
    for angle in (10, 200):
        assert check(measure_part(draw_screw(angle), "screw"), screw_spec) == []


@pytest.mark.parametrize("variant, feature", [
    (dict(length=330), "length"),
    (dict(head_d=72), "head_diameter"),
    (dict(shank_d=36), "shank_diameter"),
    (dict(bend_deg=10), "bend_angle_deg"),
])
def test_defective_screws_fail_the_learned_spec(screw_spec, variant, feature):
    violations = check(measure_part(draw_screw(33, **variant), "screw"), screw_spec)
    assert feature in {v["feature"] for v in violations}


def test_hand_written_partial_spec_and_unit_mismatch():
    spec = {"category": "screw", "unit": "mm", "features": {"length": {"min": 14.5, "max": 15.5}}}
    assert check(measure_part(draw_screw(), "screw", mm_per_px=0.05), spec) == []
    long_one = measure_part(draw_screw(length=340), "screw", mm_per_px=0.05)
    assert [v["feature"] for v in check(long_one, spec)] == ["length"]
    with pytest.raises(ValueError, match="spec is in mm"):
        check(measure_part(draw_screw(), "screw"), spec)


def test_routing_for_out_of_tolerance_parts():
    bad = {"violations": [{"feature": "length", "value": 33, "message": "length 33 > max 31"}]}
    assert geometry_decision(None, True) is None
    assert geometry_decision({"violations": [], "borderline": []}, True) is None
    assert geometry_decision(bad, enable_auto=False)[0] == "review"
    decision, reason = geometry_decision(bad, enable_auto=True)
    assert decision == "fail" and "length 33 > max 31" in reason


def test_a_part_that_cannot_be_measured_is_never_passed():
    cut_off = draw_screw()[:, 200:]
    result = inspect_geometry(cut_off, "screw", bolt_spec("M8", 40), 0.05)
    assert "edge of the photo" in result["error"]
    assert geometry_decision(result, enable_auto=True)[0] == "review"
    missing = {"violations": [{"feature": "hole", "value": None, "message": "not measured"}]}
    assert geometry_decision(missing, enable_auto=True)[0] == "review"


@pytest.mark.parametrize("angle", [0, 40, 95, 200])
def test_threaded_bolt_is_measured_in_millimetres(angle):
    image = render_bolt(np.random.default_rng(1), angle=angle)
    f = measure_part(threshold_mask(image), "screw", 0.05)["features"]
    assert f["shank_length"] == pytest.approx(40.0, abs=0.08)
    assert f["shank_diameter"] == pytest.approx(7.9, abs=0.05)  # crests, not the average
    assert f["head_length"] == pytest.approx(5.3, abs=0.08)
    assert f["thread_pitch"] == pytest.approx(1.25, abs=0.02)


def test_photo_with_glare_and_shadow_is_refused():
    image = render_bolt(np.random.default_rng(1), light="toplight")
    with pytest.raises(ValueError, match="backlight"):
        threshold_mask(image)


def test_standard_specs_pass_good_parts_and_catch_the_wrong_size():
    rng = np.random.default_rng(2)
    bolt = threshold_mask(render_bolt(rng, angle=15))
    assert not inspect_geometry(bolt, "screw", bolt_spec("M8", 40), 0.05)["violations"]
    assert inspect_geometry(bolt, "screw", bolt_spec("M8", 45), 0.05)["violations"]
    nut = threshold_mask(render_nut(rng, angle=15))
    assert not inspect_geometry(nut, "metal_nut", nut_spec("M8"), 0.02)["violations"]
    off_centre = threshold_mask(render_nut(rng, hole_shift=0.4))
    violations = inspect_geometry(off_centre, "metal_nut", nut_spec("M8"), 0.02)["violations"]
    assert [v["feature"] for v in violations] == ["hole_offset"]


def test_part_near_a_limit_goes_to_a_person():
    bolt = threshold_mask(render_bolt(np.random.default_rng(3), length=40.42))
    result = inspect_geometry(bolt, "screw", bolt_spec("M8", 40), 0.05, uncertainty=0.1)
    assert not result["violations"]
    assert "shank_length" in {b["feature"] for b in result["borderline"]}
    assert geometry_decision(result, enable_auto=True)[0] == "review"


def test_pixel_measurements_cannot_be_checked_against_millimetres():
    result = inspect_geometry(draw_screw(), "screw", bolt_spec("M8", 40), None)
    assert "spec is in mm" in result["error"]
