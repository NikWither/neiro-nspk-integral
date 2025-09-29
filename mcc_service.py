from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Tuple
from urllib.parse import parse_qs, urlparse

from mcc_classifier import DATA_FILE, MCCClassifier, NOTHING_FOUND_MESSAGE


class MCCRequestHandler(BaseHTTPRequestHandler):
    classifier: MCCClassifier | None = None
    max_top_k: int = 10

    def log_message(self, format: str, *args) -> None:  # noqa: A003 - match BaseHTTPRequestHandler signature
        sys.stderr.write(
            "%s - - [%s] %s\n"
            % (self.client_address[0], self.log_date_time_string(), format % args)
        )

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.classifier is None:
            self._send_json(500, {"error": "Classifier is not initialized."})
            return

        parsed = urlparse(self.path)
        if parsed.path.rstrip("/") != "/classify":
            self._send_json(404, {"error": "Not Found"})
            return

        params = parse_qs(parsed.query)
        text = params.get("text", [""])[0].strip()
        if not text:
            self._send_json(400, {"error": "Query parameter 'text' is required."})
            return

        top_k_raw = params.get("top_k", ["5"])[0]
        try:
            top_k = int(top_k_raw)
        except ValueError:
            self._send_json(400, {"error": "Parameter 'top_k' must be an integer."})
            return

        if top_k <= 0:
            top_k = 1
        top_k = min(top_k, self.max_top_k)

        try:
            results = self.classifier.predict(text, top_k=top_k)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - safety net
            self._send_json(500, {"error": f"Failed to classify text: {exc}"})
            return

        payload = {
            "query": text,
            "top_k": top_k,
            "results": [
                {"mcc": item.mcc, "category": item.category, "score": item.score, "examples": item.examples}
                for item in results
            ],
        }
        if not results:
            payload["message"] = NOTHING_FOUND_MESSAGE
        self._send_json(200, payload)


class MCCServer:
    def __init__(self, host: str, port: int, data_file: Path) -> None:
        self.host = host
        self.port = port
        self.data_file = data_file
        self.handler_cls = MCCRequestHandler
        self.httpd: ThreadingHTTPServer | None = None

    def start(self) -> None:
        classifier = MCCClassifier(data_path=self.data_file)
        classifier.fit()

        self.handler_cls.classifier = classifier
        address: Tuple[str, int] = (self.host, self.port)
        self.httpd = ThreadingHTTPServer(address, self.handler_cls)

        host, port = self.httpd.server_address
        print(f"Serving MCC classifier on http://{host}:{port}/classify")
        print("Press Ctrl+C to stop.")

        try:
            self.httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.stop()

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MCC classifier HTTP service")
    parser.add_argument("--host", default="127.0.0.1", help="Host/IP to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_FILE,
        help="Path to MCC CSV file (default: alongside mcc_classifier.py).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    server = MCCServer(host=args.host, port=args.port, data_file=args.data)
    server.start()


if __name__ == "__main__":
    main()


