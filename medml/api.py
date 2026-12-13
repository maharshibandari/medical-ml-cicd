"""A small HTTP inference API on the standard library, so the repo needs nothing installed.

    python -m medml.cli serve --model model.json --port 8000

    GET  /health          -> {"status": "ok", "model": "..."}
    POST /predict         -> {"probability": 0.93, "label": 1, "threshold": 0.5}
         body: {"features": [30 numbers]}
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .data import FEATURES


def make_handler(model, threshold=0.5):
    class Handler(BaseHTTPRequestHandler):
        server_version = "medml/1.0"

        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "features": len(FEATURES)})
            elif self.path == "/schema":
                self._send(200, {"features": FEATURES})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, TypeError):
                self._send(400, {"error": "body must be JSON"})
                return
            features = payload.get("features")
            if not isinstance(features, list) or len(features) != len(FEATURES):
                self._send(400, {"error": f"features must be a list of {len(FEATURES)} numbers"})
                return
            try:
                features = [float(v) for v in features]
            except (TypeError, ValueError):
                self._send(400, {"error": "every feature must be a number"})
                return
            probability = model.predict_proba([features])[0]
            self._send(200, {
                "probability": round(probability, 4),
                "label": 1 if probability >= threshold else 0,
                "threshold": threshold,
                "meaning": "malignant" if probability >= threshold else "benign",
            })

        def log_message(self, fmt, *args):
            return

    return Handler


def serve(model, port=8000, threshold=0.5, host="127.0.0.1"):
    httpd = ThreadingHTTPServer((host, port), make_handler(model, threshold))
    return httpd
