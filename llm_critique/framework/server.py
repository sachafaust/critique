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
from .providers import FakeProvider, default_providers
from .record import Event, utc_now
from .runstore import RUN_ID_PATTERN, RunStore, _decision_view
from .spec import (
    FLOW_ID_PATTERN,
    FlowStore,
    estimate,
    explain_errors,
    to_yaml,
    validate_flow,
)
from .suggest import draft_flow_sync, pick_draft_model, suggest_flows

UI_DIR = Path(__file__).parent / "ui"
APP_ACTOR = {"via": "app"}
UI_SCRIPTS = (
    "util.js",
    "layout.js",
    "canvas.js",
    "view-ask.js",
    "view-library.js",
    "view-editor.js",
    "view-replay.js",
    "view-notebook.js",
    "view-runs.js",
    "view-sessions.js",
    "app.js",
)
UI_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    **{f"/{name}": (name, "text/javascript; charset=utf-8") for name in UI_SCRIPTS},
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
    """Runs flows in background threads and keeps their events for the UI to poll live.

    Finished runs are saved to the RunStore; the tracker only serves runs still in memory.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: Dict[str, Dict[str, Any]] = {}

    def start(self, target, run_id: str, meta: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            if len(self._runs) >= MAX_RUNS_KEPT:
                oldest = next(iter(self._runs))
                del self._runs[oldest]
            self._runs[run_id] = {
                "status": "running", "events": [], "record": None, "error": None,
                "meta": meta or {},
            }
        threading.Thread(target=target, daemon=True).start()

    def meta(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            return dict(run["meta"]) if run else {}

    def all_events(self, run_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            run = self._runs.get(run_id)
            return list(run["events"]) if run else []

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

    def forget(self, run_id: str) -> None:
        with self._lock:
            self._runs.pop(run_id, None)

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


def _flow_summaries(store: FlowStore, runs: RunStore, registry, personas) -> List[Dict[str, Any]]:
    history: Dict[str, List[Dict[str, Any]]] = {}
    for summary in runs.list(limit=10_000):
        history.setdefault(summary.get("flow_id") or "", []).append(summary)
    out = []
    for item in store.list():
        raw = item.get("raw") or {}
        report = validate_flow(raw, registry, personas)
        past = history.get(item["id"], [])
        out.append(
            {
                **item,
                "valid": report.ok,
                "estimate": estimate(report.flow, registry) if report.ok else None,
                "runs": len(past),
                "last_run": past[0] if past else None,
            }
        )
    return out


def make_handler(
    store: FlowStore,
    registry: ModelRegistry,
    personas: PersonaLibrary,
    runs: Optional[RunStore] = None,
    providers: Optional[Dict[str, Any]] = None,
):
    tracker = RunTracker()
    runs = runs or RunStore()
    providers = providers or default_providers()

    def app_session() -> Dict[str, Any]:
        """Runs started in the app group by day, as one session each."""
        import getpass

        try:
            user = getpass.getuser()
        except Exception:
            user = None
        day = utc_now()[:10]
        return {"harness": "app", "session_id": f"app-{day}", "label": f"Critique app, {day}",
                "detected_by": "app", "actor": user}

    def _auto_otel(run_id: str) -> None:
        from . import otel

        if not otel.auto_export_target():
            return
        try:
            otel.auto_export(runs.get(run_id), registry)
        except Exception:  # telemetry must never break a run
            pass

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

        def _send(self, status: int, body: bytes, content_type: str,
                  extra: Optional[Dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            for key, value in (extra or {}).items():
                self.send_header(key, value)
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

        def _query(self) -> Dict[str, str]:
            out = {}
            for part in urlparse(self.path).query.split("&"):
                if "=" in part:
                    key, value = part.split("=", 1)
                    out[key] = value
            return out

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
                                "route": m.route(),
                                "description": m.description,
                                "key_env": m.api_key_env,
                                "input_per_mtok": m.input_per_mtok,
                                "output_per_mtok": m.output_per_mtok,
                            }
                            for m in registry.all()
                        ],
                        "primitives": primitive_catalog(),
                        "flows": _flow_summaries(store, runs, registry, personas),
                        "user_flows_dir": str(store.user_dir) if store.user_dir else None,
                        "runs_dir": str(runs.dir),
                        "draft_model": pick_draft_model(registry),
                        "styles": _styles_listing(runs),
                        "profile": _profile_summary(runs),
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
            if path == "/api/runs":
                flow_id = self._query().get("flow")
                return self._json(HTTPStatus.OK, {"runs": runs.list(flow_id=flow_id)})
            if path == "/api/decisions":
                return self._json(HTTPStatus.OK, {"decisions": runs.decisions()})
            if path == "/api/sessions":
                return self._json(HTTPStatus.OK, {"sessions": runs.sessions(),
                                                  "due": runs.due_for_review()})
            if path == "/api/audit":
                query = self._query()
                run_id = query.get("run")
                if run_id and not RUN_ID_PATTERN.match(run_id):
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "bad run id"})
                limit = max(1, min(int(query.get("n") or 200), 5000))
                entries = (list(runs.audit.entries(run_id))[-limit:] if run_id
                           else runs.audit.tail(limit))
                return self._json(HTTPStatus.OK, {"entries": entries})
            if path == "/api/audit/verify":
                report = runs.audit.verify()
                changed, unhashed, checked = [], 0, 0
                for summary in runs.list(limit=10_000_000):
                    verdict = runs.verify_record(summary["run_id"])
                    checked += 1
                    if verdict is None:
                        unhashed += 1
                    elif not verdict:
                        changed.append(summary["run_id"])
                report["records"] = {"checked": checked, "changed": changed,
                                     "unhashed": unhashed}
                return self._json(HTTPStatus.OK, report)
            if path == "/api/export":
                from .backup import build_zip

                query = self._query()
                body = build_zip(runs, store.user_dir,
                                 include_rehearsals=query.get("rehearsals") != "0")
                runs.audit.append("export.created", None, "backup downloaded from the app",
                                  actor=APP_ACTOR, data={"bytes": len(body)})
                name = f"critique-backup-{utc_now()[:10]}.zip"
                return self._send(HTTPStatus.OK, body, "application/zip",
                                  {"Content-Disposition": f'attachment; filename="{name}"'})
            if path.startswith("/api/runs/") and path.endswith("/otel") and path.count("/") == 4:
                from .otel import to_otlp

                run_id = path.split("/")[3]
                if not RUN_ID_PATTERN.match(run_id) or not runs.exists(run_id):
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown run"})
                payload = to_otlp([runs.get(run_id)], registry,
                                  content=self._query().get("content") == "1" or None)
                return self._send(
                    HTTPStatus.OK, json.dumps(payload, indent=2).encode(), "application/json",
                    {"Content-Disposition": f'attachment; filename="{run_id}-otel.json"'})
            if path == "/api/stats":
                real_only = self._query().get("real") in ("1", "true")
                return self._json(HTTPStatus.OK, runs.stats(include_rehearsals=not real_only))
            if path.startswith("/api/runs/"):
                run_id = path.rsplit("/", 1)[-1]
                if not RUN_ID_PATTERN.match(run_id):
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "bad run id"})
                since = int(self._query().get("since") or 0)
                live = tracker.get(run_id, since)
                if live is not None and live["status"] == "running":
                    return self._json(HTTPStatus.OK, {**live, **tracker.meta(run_id)})
                try:
                    data = runs.get(run_id)
                except KeyError:
                    if live is not None:  # finished but not saved (save failed)
                        return self._json(HTTPStatus.OK, {**live, **tracker.meta(run_id)})
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown run"})
                events = data.get("events") or []
                return self._json(
                    HTTPStatus.OK,
                    {
                        "status": "done",
                        "events": events[since:],
                        "next": len(events),
                        "record": data.get("record"),
                        "error": None,
                        "flow": data.get("flow"),
                        "question": data.get("question"),
                        "feedback": data.get("feedback") or {},
                        "source": data.get("source"),
                        "rehearsal": data.get("rehearsal"),
                        "decision": _decision_view(data),
                        "session": data.get("session") or {},
                        "record_sha256": data.get("record_sha256"),
                        "saved": True,
                    },
                )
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
                    {"ok": report.ok, "errors": report.errors,
                     "problems": explain_errors(report.errors), "estimate": info,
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
                    {"ok": report.ok, "errors": report.errors,
                     "problems": explain_errors(report.errors), "flow": raw, "estimate": info},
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
                rehearsal = bool(body.get("fake"))
                override = "fake" if rehearsal else None
                run_id = f"run_{uuid.uuid4().hex[:12]}"
                raw_flow = body["flow"]

                profile = _app_profile(runs) if body.get("use_profile", True) else None
                style_name = None
                if body.get("style"):
                    from .styles import StyleError, resolve as resolve_style
                    try:
                        style_name = resolve_style(str(body["style"]))["style"]
                    except StyleError as exc:
                        return self._bad([str(exc).strip("'\"")])

                def work() -> None:
                    try:
                        result = run_flow_sync(
                            report.flow, question, registry, personas,
                            providers=providers,
                            model_override=override,
                            on_event=lambda event: tracker.add_event(run_id, event),
                            run_id=run_id,
                            profile=profile,
                        )
                        if style_name:
                            result.record.style = style_name
                        record = json.loads(result.record.model_dump_json())
                        try:
                            runs.save(
                                run_id, raw_flow, question, record,
                                [json.loads(e.model_dump_json()) for e in result.events],
                                source="builder", rehearsal=rehearsal, session=app_session(),
                            )
                            _auto_otel(run_id)
                        except OSError:
                            pass  # still served from memory
                        tracker.finish(run_id, record, None)
                    except Exception as exc:  # surfaced to the UI
                        tracker.finish(run_id, None, f"{type(exc).__name__}: {exc}")

                tracker.start(
                    work, run_id,
                    {"flow": raw_flow, "question": question, "rehearsal": rehearsal,
                     "source": "builder", "feedback": {}, "saved": False},
                )
                return self._json(HTTPStatus.OK, {"ok": True, "run_id": run_id})
            if path == "/api/suggest":
                question = str(body.get("question") or "").strip()
                if not question:
                    return self._bad(["question is empty"])
                return self._json(
                    HTTPStatus.OK,
                    {"ok": True,
                     "suggestions": suggest_flows(question, store, registry, personas)},
                )
            if path == "/api/draft":
                question = str(body.get("question") or "").strip()
                if not question:
                    return self._bad(["question is empty"])
                current = body.get("flow") if isinstance(body.get("flow"), dict) else None
                try:
                    result = draft_flow_sync(
                        question, str(body.get("message") or ""), current,
                        registry, personas, providers,
                        model_alias=body.get("model") or None,
                    )
                except Exception as exc:  # provider failure, shown in the chat
                    result = {"ok": False, "reason": "error",
                              "errors": [f"{type(exc).__name__}: {exc}"]}
                if not result.get("ok") and result.get("errors"):
                    result["problems"] = explain_errors(result["errors"])
                return self._json(HTTPStatus.OK, result)
            if path.startswith("/api/runs/") and path.count("/") == 4:
                _, _, _, run_id, action = path.split("/")
                if not RUN_ID_PATTERN.match(run_id) or not runs.exists(run_id):
                    return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown run"})
                if action == "feedback":
                    try:
                        feedback = runs.set_feedback(run_id, body)
                    except (ValueError, TypeError) as exc:
                        return self._bad([str(exc)])
                    return self._json(HTTPStatus.OK, {"ok": True, "feedback": feedback})
                if action == "decision":
                    try:
                        decision = runs.set_decision(run_id, body, actor=APP_ACTOR)
                    except (ValueError, TypeError) as exc:
                        return self._bad([str(exc)])
                    return self._json(HTTPStatus.OK, {"ok": True, "decision": decision})
                if action == "delete":
                    runs.delete(run_id, actor=APP_ACTOR)
                    tracker.forget(run_id)
                    return self._json(HTTPStatus.OK, {"ok": True})
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def make_server(
    store, registry, personas, host="127.0.0.1", port=8765, runs=None, providers=None
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(
        (host, port), make_handler(store, registry, personas, runs=runs, providers=providers)
    )


REHEARSAL_LATENCY_S = 0.7  # simulated thinking time per call in UI rehearsals


def _app_profile(runs):
    """The default decision profile (HOME/profile.yaml or $CRITIQUE_PROFILE), if it loads."""
    from .profile import ProfileError, load_profile

    try:
        return load_profile(None, runs.home)
    except ProfileError:
        return None


def _profile_summary(runs):
    profile = _app_profile(runs)
    if profile is None:
        return None
    return {**profile.summary(), "path": profile.source}


def _styles_listing(runs):
    from .styles import listing

    return listing(_app_profile(runs))


def serve(
    store, registry, personas, host="127.0.0.1", port=8765, open_browser=True, runs=None
) -> None:
    runs = runs or RunStore()
    providers = default_providers()
    providers["fake"] = FakeProvider(latency=REHEARSAL_LATENCY_S)
    server = make_server(store, registry, personas, host, port, runs=runs, providers=providers)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{server.server_port}/"
    print(f"Flow builder running at {url}  (Ctrl+C to stop)")
    if store.user_dir:
        print(f"Saving flows to {store.user_dir.resolve()}")
    print(f"Saving run history to {runs.dir}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
