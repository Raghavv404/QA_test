"""Sample parts for the demo: simulated M8 bolts and nuts, and real photos of M2 screw heads."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from benchmarks.render import render_bolt, render_nut

SCALE = 0.025        # mm per pixel of the simulated camera
UNCERTAINTY = 0.04   # mm; the worst simulated error at this scale was 0.032


@dataclass(frozen=True)
class Sample:
    id: str
    title: str
    kind: str                      # "bolt", "nut" or "head"
    part: dict = field(default_factory=dict)
    photo: str = ""                # for heads: path inside data/m2_screw/images/HEAD


SAMPLES = (
    Sample("bolt-good", "Good bolt", "bolt", {"angle": 4}),
    Sample("bolt-long", "Too long", "bolt", {"length": 41.2, "angle": -3}),
    Sample("bolt-bent", "Bent", "bolt", {"bend_deg": 2.5, "angle": 2}),
    Sample("bolt-thread", "Wrong thread", "bolt", {"pitch": 1.0, "angle": -5}),
    Sample("bolt-thin", "Thin shank", "bolt", {"d": 7.62, "angle": 3}),
    Sample("bolt-close", "Close to the limit", "bolt", {"length": 40.48, "angle": 0}),
    Sample("bolt-glare", "Ordinary light", "bolt", {"light": "toplight", "angle": 5}),
    Sample("nut-good", "Good nut", "nut", {"angle": 10}),
    Sample("nut-hole", "Hole off centre", "nut", {"hole_shift": 0.45, "angle": 20}),
    Sample("nut-size", "Wrong hole size", "nut", {"hole": 7.3, "angle": 5}),
    Sample("head-1", "Screw head 1", "head", photo="Test/OK/OK-1.png"),
    Sample("head-2", "Screw head 2", "head", photo="Test/NG/NG-1.png"),
    Sample("head-3", "Screw head 3", "head", photo="Test/OK/OK-2.png"),
    Sample("head-4", "Screw head 4", "head", photo="Test/NG/NG-2.png"),
    Sample("head-5", "Screw head 5", "head", photo="Test/OK/OK-153.png"),
    Sample("head-6", "Screw head 6", "head", photo="Test/NG/NG-93.png"),
)
BY_ID = {sample.id: sample for sample in SAMPLES}


def render(sample: Sample) -> np.ndarray:
    """The simulated photo of a bolt or nut, always the same for the same sample."""
    rng = np.random.default_rng(7)
    if sample.kind == "bolt":
        good = {"length": 40.05, "d": 7.87, "head_width": 14.2, "head_height": 5.3}
        return render_bolt(rng, **{**good, **sample.part}, mm_per_px=SCALE, shape=(1000, 2200))
    return render_nut(rng, **sample.part, mm_per_px=SCALE, shape=(800, 1000))


def encode(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()
