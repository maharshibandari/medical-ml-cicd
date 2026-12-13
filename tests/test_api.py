import json
import threading
import urllib.error
import urllib.request

from medml import report
from medml.api import serve
from medml.data import load


def _start():
    result = report.run(epochs=200)
    httpd = serve(result["model"], port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(url, payload):
    req = urllib.request.Request(url + "/predict", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return resp.status, json.loads(resp.read())


def test_health_and_schema():
    httpd, base = _start()
    try:
        with urllib.request.urlopen(base + "/health") as resp:
            assert json.loads(resp.read())["status"] == "ok"
        with urllib.request.urlopen(base + "/schema") as resp:
            assert len(json.loads(resp.read())["features"]) == 30
    finally:
        httpd.shutdown()


def test_predict_scores_a_real_row():
    httpd, base = _start()
    try:
        malignant = next(r for r in load() if r["label"] == 1)
        status, body = _post(base, {"features": malignant["features"]})
        assert status == 200
        assert 0.0 <= body["probability"] <= 1.0
        assert body["label"] in (0, 1)
    finally:
        httpd.shutdown()


def test_predict_rejects_bad_input():
    httpd, base = _start()
    try:
        for payload in ({"features": [1, 2, 3]}, {"features": ["x"] * 30}, {}):
            try:
                _post(base, payload)
            except urllib.error.HTTPError as exc:
                assert exc.code == 400
            else:
                raise AssertionError(f"{payload} should be a 400")
    finally:
        httpd.shutdown()


def test_unknown_route_is_404():
    httpd, base = _start()
    try:
        try:
            urllib.request.urlopen(base + "/nope")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
        else:
            raise AssertionError("unknown route should be a 404")
    finally:
        httpd.shutdown()
