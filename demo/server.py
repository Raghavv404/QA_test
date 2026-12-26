"""Demo screen for factory visits. Runs offline on one laptop.

    python -m demo.server        then open http://127.0.0.1:8090

It runs the same size checks as the main pipeline. The screw-head samples appear only when
the trained model and its photos are on this computer (see README.md). Nothing is uploaded
or stored: decisions stay in the browser tab until it is closed or saved as CSV.
"""

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from demo import drawing, samples
from geometry.measure import FEATURE_KIND, measure_part, threshold_mask
from geometry.standards import SIZES, bolt_spec, nut_spec
from geometry.tolerance import feature_unit, geometry_decision, inspect_geometry

ROOT = Path(__file__).resolve().parents[1]
HEADS = ROOT / "data/m2_screw/images/HEAD"
MODEL = ROOT / "outputs/surface/m2_head/model.pt"
MAX_BYTES = 40_000_000
CATEGORY = {"bolt": "screw", "nut": "metal_nut"}


def measure(rgb: np.ndarray, kind: str, size: str, length: float, scale: float | None,
            uncertainty: float) -> dict:
    """Check one photo. Without a scale the sizes are only in pixels, so a person must decide."""
    spec = bolt_spec(size, length) if kind == "bolt" else nut_spec(size)
    result = {"standard": spec["standard"], "width": rgb.shape[1], "height": rgb.shape[0],
              "rows": [], "lines": [], "outline": [], "uncertainty": uncertainty if scale else None}
    try:
        mask = threshold_mask(rgb)
    except ValueError as exc:
        return {**result, "decision": "review", "measured": False, "reason": str(exc)}
    geometry = inspect_geometry(mask, CATEGORY[kind], spec if scale else None, scale, uncertainty)
    if geometry.get("error"):
        return {**result, "decision": "review", "measured": False, "reason": geometry["error"]}
    decision = geometry_decision(geometry, enable_auto=True)
    if not scale:
        decision = "review", "Set the scale first, so pixels can be turned into millimetres"
    result["decision"], result["reason"] = decision or ("pass", "Every measured size is within limits")
    bad = {v["feature"] for v in geometry["violations"]}
    close = {b["feature"] for b in geometry["borderline"]}
    for name, band in spec["features"].items():
        value = geometry["features"].get(name)
        status = ("unknown" if not scale or value is None else "bad" if name in bad
                  else "close" if name in close else "ok")
        result["rows"].append({"feature": name, "value": value, "status": status,
                               "unit": feature_unit(name, geometry["unit"]).strip(),
                               "min": band.get("min"), "max": band.get("max")})
    factor = scale or 1.0
    pixels = {n: v / factor for n, v in geometry["features"].items() if FEATURE_KIND.get(n) == "length"}
    draw = drawing.bolt_lines if kind == "bolt" else drawing.nut_lines
    return {**result, "measured": True, "lines": draw(mask, pixels), "outline": drawing.outline(mask)}


def decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This file is not a photo the demo can read. Use JPEG or PNG")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class Surface:
    """The screw-head model, loaded on first use because PyTorch is slow to start."""

    def __init__(self):
        self.lock, self.model = threading.Lock(), None

    @staticmethod
    def available() -> bool:
        return MODEL.is_file() and all((HEADS / s.photo).is_file() for s in samples.SAMPLES if s.photo)

    def inspect(self, sample: samples.Sample) -> dict:
        with self.lock:
            if self.model is None:
                from surface.model import SurfaceModel
                self.model = SurfaceModel(MODEL)
            found = self.model.inspect(HEADS / sample.photo)
            x, y, w, h = self.model.crop
        reason = {"pass": "The surface looks like the good screws it learned from",
                  "fail": "The surface looks like the bad screws it learned from",
                  "review": "The model is not sure about this one"}[found["decision"]]
        return {"decision": found["decision"], "reason": reason, "measured": True, "surface": True,
                "score": found["defect_score"], "band": found["review_band"], "rows": [], "lines": [],
                "outline": [], "width": 640, "height": 640, "view": [x, y, w, h],
                "label": sample.photo.split("/")[1]}


SURFACE = Surface()


@lru_cache(maxsize=None)
def sample_photo(sample_id: str) -> bytes:
    sample = samples.BY_ID[sample_id]
    if sample.kind == "head":
        return (HEADS / sample.photo).read_bytes()
    return samples.encode(samples.render(sample))


@lru_cache(maxsize=None)
def sample_result(sample_id: str) -> dict:
    sample = samples.BY_ID[sample_id]
    if sample.kind == "head":
        return SURFACE.inspect(sample)
    return measure(decode(sample_photo(sample_id)), sample.kind, "M8", 40,
                   samples.SCALE, samples.UNCERTAINTY)


def positive(query: dict, name: str, required: bool = True) -> float | None:
    text = query.get(name, "")
    if not text and not required:
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name.replace('_', ' ').capitalize()} must be a number above zero")
    return value


class DemoHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def log_message(self, *args):
        pass

    def send(self, status: int, body: bytes, kind: str):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, payload: dict, status: int = 200):
        self.send(status, json.dumps(payload, allow_nan=False).encode(), "application/json")

    def local(self) -> bool:
        """Refuse requests made by other websites open in the same browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in {f"http://{host}" for host in hosts})

    def answer(self, action):
        if not self.local():
            self.json({"error": "Open the demo from this computer"}, 403)
            return
        try:
            action()
        except ValueError as exc:
            self.json({"error": str(exc)}, 400)
        except Exception:
            logging.exception("Demo request failed")
            self.json({"error": "Something went wrong. See the terminal window"}, 500)

    def do_GET(self):
        self.answer(self.get)

    def do_POST(self):
        self.answer(self.post)

    def get(self):
        path = urlsplit(self.path).path
        parts = path.strip("/").split("/")
        if path == "/":
            self.send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/setup":
            heads = Surface.available()
            self.json({"sizes": list(SIZES), "heads": heads,
                       "samples": [{"id": s.id, "title": s.title, "kind": s.kind}
                                   for s in samples.SAMPLES if heads or s.kind != "head"]})
        elif len(parts) == 3 and parts[:2] == ["api", "sample"] and parts[2] in samples.BY_ID:
            self.json(sample_result(parts[2]))
        elif len(parts) == 2 and parts[0] == "photo" and parts[1] in samples.BY_ID:
            self.send(200, sample_photo(parts[1]), "image/png")
        else:
            self.json({"error": "Not found"}, 404)

    def post(self):
        target = urlsplit(self.path)
        query = {name: values[-1] for name, values in parse_qs(target.query).items()}
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BYTES:
            self.close_connection = True
            raise ValueError("The photo is empty or larger than 40 MB")
        rgb = decode(self.rfile.read(size))
        if target.path == "/api/scale":
            known = positive(query, "known_length")
            pixels = measure_part(threshold_mask(rgb), "generic")["features"]["length"]
            self.json({"scale": round(known / pixels, 6), "pixels": pixels})
        elif target.path == "/api/measure":
            if query.get("kind") not in CATEGORY:
                raise ValueError("Choose bolt or nut")
            scale = positive(query, "scale", required=False)
            length = positive(query, "length") if query["kind"] == "bolt" else 0
            # Not yet measured on a real camera: two pixels, and never better than 0.1 mm.
            uncertainty = round(max(0.1, 2 * scale), 3) if scale else 0.0
            self.json(measure(rgb, query["kind"], query.get("size", ""), length, scale, uncertainty))
        else:
            self.json({"error": "Not found"}, 404)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        server.daemon_threads = True
        print(f"Demo ready: open http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
        if not Surface.available():
            print("Screw-head samples are hidden: the trained model or its photos are missing.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
