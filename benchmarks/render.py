"""Render hex bolts and nuts with exactly known dimensions, as a camera would see them.

`backlight` is a dark silhouette on a bright panel. `toplight` adds glare that matches
the background along one edge, plus a soft shadow: the conditions of an ordinary photo.
These are simulations. They bound the software's error, not a real camera's.
"""

import math

import cv2
import numpy as np


def _bolt_outline(length, d, pitch, head_width, head_height, bend_deg, step=0.02):
    x = np.arange(0, length + step, step)
    depth = 0.6134 * pitch

    def thread(phase):  # ISO 68-1: crest flat P/8, root flat P/4; 1 at a crest, 0 at a root
        distance = np.abs(((x / pitch + phase) % 1) - 0.5)
        return np.clip((0.375 - distance) / 0.3125, 0, 1)

    crest, other = thread(0), thread(0.5)  # helix: the far side is half a pitch away
    top = d / 2 - depth * (1 - crest)
    bottom = -(d / 2 - depth * (1 - other))
    slope = math.radians(bend_deg)
    past = np.clip(x - length / 2, 0, None)
    centre, along = past * math.sin(slope), np.minimum(x, length / 2) + past * math.cos(slope)
    normal = np.where(x > length / 2, slope, 0.0)

    def side(offset):
        return np.column_stack((along - offset * np.sin(normal), centre + offset * np.cos(normal)))

    head = [(-head_height, -head_width / 2), (-head_height, head_width / 2), (0, head_width / 2)]
    return np.vstack((head, side(top), side(bottom)[::-1], [(0, -head_width / 2)]))


def _rasterise(polygons, shape, mm_per_px, angle, offset, oversample=4):
    h, w = shape
    a = math.radians(angle)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    canvas = np.zeros((h * oversample, w * oversample), np.uint8)
    for polygon, value in polygons:
        points = (np.asarray(polygon) @ rotation.T / mm_per_px + [w / 2, h / 2] + offset) * oversample
        cv2.fillPoly(canvas, [np.round(points).astype(np.int32)], value)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _photograph(cover, light, rng, blur, noise):
    h, w = cover.shape
    if light == "backlight":
        image = 235 - 210 * cover
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        background = 150 + 25 * xx / w - 15 * yy / h
        shadow = cv2.GaussianBlur(np.roll(cover, (h // 40, w // 30), (0, 1)), (0, 0), w / 60)
        background = background - 45 * shadow
        inner = cv2.GaussianBlur(cover, (0, 0), w / 150)
        lit = np.roll(inner, (0, w // 120), (0, 1)) < 0.55
        metal = np.where(lit, 150, 75)
        image = background * (1 - cover) + metal * cover
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), blur)
    image = np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def render_bolt(rng, length=40.0, d=7.9, pitch=1.25, head_width=14.6, head_height=5.3,
                bend_deg=0.0, mm_per_px=0.05, angle=0.0, light="backlight", shape=(1200, 1200),
                blur=1.0, noise=4.0):
    outline = _bolt_outline(length, d, pitch, head_width, head_height, bend_deg)
    outline = outline - [(length - head_height) / 2, 0]
    cover = _rasterise([(outline, 255)], shape, mm_per_px, angle, rng.uniform(-10, 10, 2))
    return _photograph(cover, light, rng, blur, noise)


def render_nut(rng, across_flats=12.9, hole=6.8, hole_shift=0.0, mm_per_px=0.02, angle=0.0,
               light="backlight", shape=(1000, 1000), blur=1.0, noise=4.0):
    r = across_flats / math.sqrt(3)
    hexagon = [(r * math.cos(math.radians(60 * i)), r * math.sin(math.radians(60 * i))) for i in range(6)]
    t = np.linspace(0, 2 * np.pi, 361)
    circle = np.column_stack((hole / 2 * np.cos(t) + hole_shift, hole / 2 * np.sin(t)))
    cover = _rasterise([(hexagon, 255), (circle, 0)], shape, mm_per_px, angle, rng.uniform(-10, 10, 2))
    return _photograph(cover, light, rng, blur, noise)
