"""The demo must show the real checks' answers and never pass what it could not measure."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading

import numpy as np
import pytest

from benchmarks.render import render_bolt
from demo import samples, server

EXPECTED = {
    "bolt-good": ("pass", set()), "bolt-long": ("fail", {"shank_length"}),
    "bolt-bent": ("fail", {"bend_angle_deg"}), "bolt-thread": ("fail", {"thread_pitch"}),
    "bolt-thin": ("fail", {"shank_diameter"}), "bolt-close": ("review", set()),
    "bolt-glare": ("review", set()), "nut-good": ("pass", set()),
    "nut-hole": ("fail", {"hole_offset"}), "nut-size": ("fail", {"hole_diameter"}),
}


@pytest.mark.parametrize("sample_id", EXPECTED)
def test_each_sample_shows_the_fault_it_is_named_after(sample_id):
    result = server.sample_result(sample_id)
    bad = {row["feature"] for row in result["rows"] if row["status"] == "bad"}
    assert (result["decision"], bad) == EXPECTED[sample_id]


def bolt(angle=30, scale=0.04):
    return render_bolt(np.random.default_rng(1), d=7.87, head_width=14.2, mm_per_px=scale,
                       angle=angle, shape=(1500, 1500))


@pytest.mark.parametrize("angle", [0, 30, 90, 200])
def test_dimension_lines_are_as_long_as_the_measured_sizes(angle):
    result = server.measure(bolt(angle), "bolt", "M8", 40, 0.04, 0.1)
    values = {row["feature"]: row["value"] for row in result["rows"]}
    for line in result["lines"]:
        if line["feature"] != "bend_angle_deg":
            start, end = np.array(line["points"])
            assert np.linalg.norm(end - start) * 0.04 == pytest.approx(values[line["feature"]], abs=0.12)


def test_without_a_scale_a_person_decides():
    result = server.measure(bolt(), "bolt", "M8", 40, None, 0)
    assert result["decision"] == "review"
    assert {row["status"] for row in result["rows"]} == {"unknown"}


@pytest.fixture
def ask():
    with ThreadingHTTPServer(("127.0.0.1", 0), server.DemoHandler) as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()

        def request(method, path, body=None, **headers):
            connection = HTTPConnection("127.0.0.1", running.server_port, timeout=20)
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            data = response.read()
            connection.close()
            return response.status, data
        yield request
        running.shutdown()


def test_scale_from_a_known_part_then_measure(ask):
    photo = samples.encode(bolt())
    status, data = ask("POST", "/api/scale?known_length=45.3", photo)
    scale = json.loads(data)["scale"]
    assert status == 200 and scale == pytest.approx(0.04, rel=0.005)
    status, data = ask("POST", f"/api/measure?kind=bolt&size=M8&length=40&scale={scale}", photo)
    length = json.loads(data)["rows"][0]
    assert status == 200 and length["value"] == pytest.approx(40, abs=0.2)


@pytest.mark.parametrize("query", [
    "kind=bolt&size=M8&length=40&scale=0", "kind=bolt&size=M8&length=40&scale=nan",
    "kind=bolt&size=M99&length=40", "kind=bolt&size=M8", "kind=other&size=M8"])
def test_bad_settings_are_refused(ask, query):
    assert ask("POST", f"/api/measure?{query}", samples.encode(bolt()))[0] == 400


def test_bad_files_and_other_websites_are_refused(ask):
    assert ask("POST", "/api/measure?kind=nut&size=M8", b"not a photo")[0] == 400
    assert ask("GET", "/photo/..%2f..%2fPLAN.md")[0] == 404
    assert ask("GET", "/api/setup", Origin="http://example.com")[0] == 403
    assert ask("GET", "/api/setup", Host="example.com")[0] == 403
    assert ask("GET", "/")[0] == 200
