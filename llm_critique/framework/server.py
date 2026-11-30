"""Local web server for the flow builder UI. Standard library only.

Security posture: binds to 127.0.0.1 by default, accepts only requests whose Host header names
the loopback address (blocks DNS rebinding), requires same-origin JSON for writes (blocks
cross-site requests from other pages in your browser), caps request bodies at 1 MB, serves only
the files in ui/, and saves flows only under the flows directory with a validated id.
API keys are read from the environment by the providers and never pass through the UI.
"""

from __future__ import annotations

import json
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import yaml

from .engine import run_flow_sync
from .models import ModelRegistry
from .personas import PersonaLibrary
from .primitives import REGISTRY
from .record import Event
from .spec import FLOW_ID_PATTERN, FlowStore, estimate, to_yaml, validate_flow

UI_DIR = Path(__file__).parent / "ui"
UI_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_BODY = 1_000_000
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
MAX_RUNS_KEPT = 50


def primitive_catalog() -> List[Dict[str, Any]]:
    """Describe each primitive's arguments so the UI can draw its editor."""
    catalog = []
    for definition in REGISTRY.values():
        schema = definition.args_model.model_json_schema(by_alias=True)
        fields = []
        required = set(schema.get("required", []))
        for name, prop in schema.get("properties", {}).items():
            fields.append(
                {
                    "name": name,
                    "kind": prop.get("kind", "text"),
                    "choices": prop.get("choices"),
                    "required": name in required,
                    "default": prop.get("default"),
                }
            )
        catalog.append(
            {
                "name": definition.name,
                "description": definition.description,
                "fields": fields,
                "nests_steps": definition.nests_steps,
                "shorthand": definition.shorthand,
            }
        )
    return catalog


class RunTracker:
    """Runs flows in background threads and keeps their events for the UI to poll."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: Dict[str, Dict[str, Any]] = {}

    def start(self, target, run_id: str) -> None:
        with self._lock:
            if len(self._runs) >= MAX_RUNS_KEPT:
                oldest = next(iter(self._runs))
                del self._runs[oldest]
            self._runs[run_id] = {"status": "running", "events": [], "record": None, "error": None}
        threading.Thread(target=target, daemon=True).start()

    def add_event(self, run_id: str, event: Event) -> None:
        with self._lock:
            if run_id in self._runs:
                self._runs[run_id]["events"].append(json.loads(event.model_dump_json()))

    def finish(self, run_id: str, record: Optional[Dict[str, Any]], error: Optional[str]) -> None:
        with self._lock:
            if run_id in self._runs:
                self._runs[run_id].update(
                    status="error" if error else "done", record=record, error=error
                )

    def get(self, run_id: str, since: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            return {
                "status": run["status"],
                "events": run["events"][since:],
                "next": len(run["events"]),
                "record": run["record"],
                "error": run["error"],
            }


def make_handler(store: FlowStore, registry: ModelRegistry, personas: PersonaLibrary):
    tracker = RunTracker()

    class Handler(BaseHTTPRequestHandler):
        server_version = "critique-flow"

        def log_message(self, fmt: str, *args: Any) -> None:  # quieter console
            pass

        # ── helpers ──
        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host.startswith("["):
                name = host.split("]")[0] + "]"
            else:
                name = host.split(":")[0]
            return name in LOOPBACK_HOSTS

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True  # non-browser clients such as curl
            parsed = urlparse(origin)
            return parsed.netloc.lower() == (self.headers.get("Host") or "").lower()

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _bad(self, errors: List[str]) -> None:
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "errors": errors})

        def _body(self) -> Any:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ValueError("request too large")
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                raise ValueError("expected application/json")
            return json.loads(self.rfile.read(length) or b"{}")

        def _validate(self, raw: Any):
            report = validate_flow(raw, registry, personas)
            info = estimate(report.flow, registry) if report.ok else None
            return report, info

        # ── routes ──
        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
            path = urlparse(self.path).path
            if path in UI_FILES:
                name, content_type = UI_FILES[path]
                return self._send(HTTPStatus.OK, (UI_DIR / name).read_bytes(), content_type)
            if path == "/api/meta":
                return self._json(
                    HTTPStatus.OK,
                    {
                        "personas": [
                            {"key": key, "name": personas.get(key).name,
                             "description": personas.get(key).description}
                            for key in personas.keys()
                        ],
                        "models": [
                            {
                                "alias": m.alias,
                                "provider": m.provider,
                                "available": m.is_available(),
                                "description": m.description,
                                "key_env": m.api_key_env,
                            }
                            for m in registry.all()
                        ],
                        "primitives": primitive_catalog(),
                        "flows": store.list(),
                        "user_flows_dir": str(store.user_dir) if store.user_dir else None,
                    },
                )
            if path.startswith("/api/flows/"):
                flow_id = path.rsplit("/", 1)[-1]
                if not FLOW_ID_PATTERN.match(flow_id):
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "bad flow id"})
                try:
                    raw, source = store.load_raw(flow_id)
                except KeyError:
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown flow"})
                return self._json(HTTPStatus.OK, {"flow": raw, "source": source})
            if path.startswith("/api/runs/"):
                run_id = path.rsplit("/", 1)[-1]
                query = urlparse(self.path).query
                since = 0
                for part in query.split("&"):
                    if part.startswith("since="):
                        since = int(part[6:] or 0)
                run = tracker.get(run_id, since)
                if run is None:
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown run"})
                return self._json(HTTPStatus.OK, run)
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok() or not self._origin_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "cross-origin request refused"})
            path = urlparse(self.path).path
            try:
                body = self._body()
            except (ValueError, json.JSONDecodeError) as exc:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/validate":
                report, info = self._validate(body.get("flow"))
                return self._json(
                    HTTPStatus.OK,
                    {"ok": report.ok, "errors": report.errors, "estimate": info,
                     "yaml": to_yaml(body.get("flow") or {})},
                )
            if path == "/api/parse-yaml":
                try:
                    raw = yaml.safe_load(body.get("yaml") or "")
                except yaml.YAMLError as exc:
                    return self._json(HTTPStatus.OK, {"ok": False, "errors": [str(exc)]})
                report, info = self._validate(raw)
                return self._json(
                    HTTPStatus.OK,
                    {"ok": report.ok, "errors": report.errors, "flow": raw, "estimate": info},
                )
            if path == "/api/flows":
                report, _ = self._validate(body.get("flow"))
                if not report.ok:
                    return self._bad(report.errors)
                saved = store.save(body["flow"])
                return self._json(HTTPStatus.OK, {"ok": True, "path": str(saved)})
            if path == "/api/run":
                report, _ = self._validate(body.get("flow"))
                if not report.ok:
                    return self._bad(report.errors)
                question = str(body.get("question") or "").strip()
                if not question:
                    return self._bad(["question is empty"])
                override = "fake" if body.get("fake") else None
                run_id = f"run_{uuid.uuid4().hex[:12]}"

                def work() -> None:
                    try:
                        result = run_flow_sync(
                            report.flow, question, registry, personas,
                            model_override=override,
                            on_event=lambda event: tracker.add_event(run_id, event),
                            run_id=run_id,
                        )
                        tracker.finish(run_id, json.loads(result.record.model_dump_json()), None)
                    except Exception as exc:  # surfaced to the UI
                        tracker.finish(run_id, None, f"{type(exc).__name__}: {exc}")

                tracker.start(work, run_id)
                return self._json(HTTPStatus.OK, {"ok": True, "run_id": run_id})
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def make_server(store, registry, personas, host="127.0.0.1", port=8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(store, registry, personas))


def serve(store, registry, personas, host="127.0.0.1", port=8765, open_browser=True) -> None:
    server = make_server(store, registry, personas, host, port)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{server.server_port}/"
    print(f"Flow builder running at {url}  (Ctrl+C to stop)")
    if store.user_dir:
        print(f"Saving flows to {store.user_dir.resolve()}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
