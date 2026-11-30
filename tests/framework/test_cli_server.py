"""The command line and the local flow builder server."""

import json
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from llm_critique.framework.cli import main
from llm_critique.framework.models import ModelRegistry
from llm_critique.framework.server import make_server
from llm_critique.framework.spec import FlowStore

from .helpers import PERSONAS

UI_DIR = Path(__file__).resolve().parents[2] / "llm_critique" / "framework" / "ui"


def test_cli_list_validate_run(capsys, tmp_path):
    assert main(["--flows-dir", str(tmp_path), "list"]) == 0
    out = capsys.readouterr().out
    assert "design-debate" in out and "Primitives" in out

    assert main(["--flows-dir", str(tmp_path), "validate", "panel-vote"]) == 0
    assert "valid" in capsys.readouterr().out

    events = tmp_path / "events.jsonl"
    code = main(
        [
            "--flows-dir", str(tmp_path), "run", "design-debate", "--fake", "--json",
            "-q", "Should we?", "--events", str(events),
        ]
    )
    assert code == 0
    record = json.loads(capsys.readouterr().out)
    assert record["stop_reason"] == "completed"
    assert events.read_text().count("\n") == len(events.read_text().splitlines())


def test_cli_compare(capsys, tmp_path):
    code = main(
        ["--flows-dir", str(tmp_path), "compare", "design-debate,creator-critic", "--fake",
         "-q", "Should we?"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "design-debate" in out and "creator-critic" in out


@pytest.fixture
def server(tmp_path):
    httpd = make_server(FlowStore(tmp_path), ModelRegistry.load(), PERSONAS, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, tmp_path
    httpd.shutdown()
    httpd.server_close()


def request(base, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    all_headers = {"Content-Type": "application/json", "Origin": base} if body is not None else {}
    all_headers.update(headers or {})
    req = urllib.request.Request(base + path, data=data, headers=all_headers)
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, json.loads(response.read() or b"{}"), response.headers
    except urllib.error.HTTPError as error:
        payload = error.read()
        try:
            parsed = json.loads(payload)
        except ValueError:
            parsed = {}
        return error.code, parsed, error.headers


def test_static_files_and_security_headers(server):
    base, _ = server
    for path in ("/", "/app.js", "/style.css"):
        with urllib.request.urlopen(base + path) as response:
            assert response.status == 200
            csp = response.headers["Content-Security-Policy"]
            assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
            assert response.headers["X-Content-Type-Options"] == "nosniff"
    status, _, _ = request(base, "/../spec.py")
    assert status == 404


def test_meta_and_flow_endpoints(server):
    base, _ = server
    status, meta, _ = request(base, "/api/meta")
    assert status == 200
    assert {p["name"] for p in meta["primitives"]} >= {"single", "vote", "iterate_until"}
    assert any(m["alias"] == "fake" and m["available"] for m in meta["models"])
    status, data, _ = request(base, "/api/flows/design-debate")
    assert status == 200 and data["flow"]["id"] == "design-debate"
    assert request(base, "/api/flows/..%2Fx")[0] == 400
    assert request(base, "/api/flows/missing-flow")[0] == 404


def test_validate_save_and_run(server):
    base, tmp_path = server
    _, data, _ = request(base, "/api/flows/panel-vote")
    flow = data["flow"]

    status, result, _ = request(base, "/api/validate", {"flow": flow})
    assert status == 200 and result["ok"] and result["estimate"]["max_calls"] > 0
    assert "panel-vote" in result["yaml"]

    bad = dict(flow, steps=[{"nope": {}}])
    _, result, _ = request(base, "/api/validate", {"flow": bad})
    assert not result["ok"] and "unknown primitive" in result["errors"][0]

    mine = dict(flow, id="my-vote")
    status, result, _ = request(base, "/api/flows", {"flow": mine})
    assert status == 200 and (tmp_path / "my-vote.yaml").exists()

    status, result, _ = request(base, "/api/run", {"flow": flow, "question": "Ship?", "fake": True})
    assert status == 200
    run_id = result["run_id"]
    for _ in range(100):
        _, polled, _ = request(base, f"/api/runs/{run_id}?since=0")
        if polled["status"] != "running":
            break
        time.sleep(0.05)
    assert polled["status"] == "done"
    assert polled["record"]["stop_reason"] == "completed"
    assert polled["events"][-1]["type"] == "run_completed"

    status, result, _ = request(base, "/api/run", {"flow": flow, "question": "  ", "fake": True})
    assert status == 400


def test_rejects_foreign_host_origin_and_content_type(server):
    base, _ = server
    assert request(base, "/api/meta", headers={"Host": "evil.example"})[0] == 403
    status, _, _ = request(base, "/api/validate", {"flow": {}}, {"Origin": "http://evil.example"})
    assert status == 403
    req = urllib.request.Request(
        base + "/api/validate", data=b"{}", headers={"Content-Type": "text/plain"}
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(req)
    assert caught.value.code in (400, 415)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_builder_ui_smoke(server):
    """Drive app.js in Node against a tiny DOM stand-in: load, edit, round-trip, run."""
    base, _ = server
    script = Path(__file__).parent / "ui_smoke" / "run.js"
    completed = subprocess.run(
        ["node", str(script), str(UI_DIR / "index.html"), str(UI_DIR / "app.js"), base],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
