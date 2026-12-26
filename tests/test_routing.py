"""Pass, fail and review rules for the whole pipeline."""

import pytest

from pipeline.routing import route

LIMITS = (0.4, 0.5)
IN_SPEC = {"spec": "screw.yaml", "violations": [], "borderline": []}
TOO_LONG = {**IN_SPEC, "violations": [{"feature": "length", "value": 41, "message": "length 41 > 40.5"}]}


@pytest.mark.parametrize("score, limits, geometry, expected", [
    (0.1, LIMITS, IN_SPEC, "pass"),
    (0.9, LIMITS, IN_SPEC, "fail"),
    (0.45, LIMITS, IN_SPEC, "review"),
    (0.1, None, IN_SPEC, "review"),
    (0.1, LIMITS, TOO_LONG, "fail"),
    (0.1, LIMITS, {"error": "blurred"}, "review"),
    (0.1, LIMITS, {**IN_SPEC, "spec": None}, "review"),
    (0.1, LIMITS, None, "review"),
])
def test_automatic_decisions(score, limits, geometry, expected):
    assert route(score, limits, True, False, geometry)[0] == expected


def test_a_person_decides_everything_unless_automatic_mode_is_on():
    for score in (0.1, 0.9):
        for geometry in (IN_SPEC, TOO_LONG):
            assert route(score, LIMITS, False, False, geometry)[0] == "review"
    assert route(0.1, LIMITS, True, True, IN_SPEC)[0] == "review"
