"""Local conveyor-belt mock. POST raw PNG or JPEG bytes to /inspect?category=..."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import socket
from urllib.parse import parse_qs, urlsplit

from pipeline.inspect import Inspector, MAX_IMAGE_BYTES, add_options
from pipeline.routing import CATEGORIES


class InspectionHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def respond(self, status: int, payload: dict):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        target = urlsplit(self.path)
        if target.path != "/inspect":
            self.respond(404, {"error": "Unknown endpoint"})
            return
        categories = parse_qs(target.query).get("category", [])
        if len(categories) != 1 or categories[0] not in CATEGORIES:
            self.respond(400, {"error": f"Specify one category from {', '.join(CATEGORIES)}"})
            return
        if self.headers.get_content_type() not in {"image/png", "image/jpeg"}:
            self.respond(415, {"error": "Send raw PNG or JPEG bytes"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_IMAGE_BYTES:
            self.respond(413 if length > MAX_IMAGE_BYTES else 400, {"error": "Invalid upload size"})
            return
        try:
            image = self.rfile.read(length)
        except socket.timeout:
            self.respond(408, {"error": "Timed out reading the image"})
            return
        if len(image) != length:
            self.respond(400, {"error": "Incomplete image upload"})
            return
        try:
            result = self.server.inspector.inspect(image, categories[0])
        except ValueError as exc:
            self.respond(400, {"error": str(exc)})
            return
        except Exception:
            logging.exception("Inspection could not be persisted")
            self.respond(500, {"error": "Could not complete inspection"})
            return
        self.respond(201, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    inspector = Inspector(args.root, args.config, args.checkpoints, args.enable_auto)
    with HTTPServer(("127.0.0.1", args.port), InspectionHandler) as server:
        server.inspector = inspector
        print(f"Inspection API listening on http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
