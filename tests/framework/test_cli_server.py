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
from llm_critique.framework.providers import FakeProvider, default_providers
from llm_critique.framework.runstore import RunStore
from llm_critique.framework.server import UI_SCRIPTS, make_server
from llm_critique.framework.spec import FlowStore

from .helpers import PERSONAS, ScriptedProvider, isolate_accounts

UI_DIR = Path(__file__).resolve().parents[2] / "llm_critique" / "framework" / "ui"
SMOKE_DIR = Path(__file__).parent / "ui_smoke"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Runs are saved under CRITIQUE_HOME; keep them out of the real home directory."""
    home = tmp_path / "critique-home"
    monkeypatch.setenv("CRITIQUE_HOME", str(home))
    isolate_accounts(monkeypatch)
    return home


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

    assert main(["history", "--json"]) == 0
    runs = json.loads(capsys.readouterr().out)
    assert len(runs) == 1 and runs[0]["flow_id"] == "design-debate" and runs[0]["rehearsal"]

    assert main(["--flows-dir", str(tmp_path), "run", "panel-vote", "--fake", "--no-save",
                 "-q", "Should we?"]) == 0
    capsys.readouterr()
    assert main(["history"]) == 0
    assert capsys.readouterr().out.count("design-debate") == 1


def test_cli_compare(capsys, tmp_path):
    code = main(
        ["--flows-dir", str(tmp_path), "compare", "design-debate,creator-critic", "--fake",
         "-q", "Should we?"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "design-debate" in out and "creator-critic" in out


def _start(tmp_path, providers=None):
    runs = RunStore(tmp_path / "home")
    httpd = make_server(
        FlowStore(tmp_path), ModelRegistry.load(), PERSONAS, port=0, runs=runs, providers=providers
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture
def server(tmp_path):
    httpd, base = _start(tmp_path)
    yield base, tmp_path
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def slow_server(tmp_path):
    """Rehearsals take a moment per call, so a UI can watch a run while it is live."""
    providers = default_providers()
    providers["fake"] = FakeProvider(latency=0.3)
    httpd, base = _start(tmp_path, providers)
    yield base, tmp_path
    httpd.shutdown()
    httpd.server_close()


def wait_for_run(base, run_id):
    for _ in range(200):
        _, polled, _ = request(base, f"/api/runs/{run_id}?since=0")
        if polled["status"] != "running":
            return polled
        time.sleep(0.05)
    raise AssertionError("run did not finish")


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
    for path in ("/", "/style.css", *(f"/{name}" for name in UI_SCRIPTS)):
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
    polled = wait_for_run(base, run_id)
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


def test_run_history_feedback_and_stats(server):
    base, tmp_path = server
    _, data, _ = request(base, "/api/flows/panel-vote")
    flow = data["flow"]
    ids = []
    for question in ("Ship it?", "  ship IT? ", "Hire now?"):
        _, result, _ = request(base, "/api/run", {"flow": flow, "question": question, "fake": True})
        ids.append(result["run_id"])
        wait_for_run(base, result["run_id"])

    # a finished run is served from the saved history, with what the replay needs
    _, saved, _ = request(base, f"/api/runs/{ids[0]}")
    assert saved["saved"] and saved["rehearsal"] and saved["flow"]["id"] == "panel-vote"
    first = saved["record"]["contributions"][0]
    assert first["call_index"] == 1 and first["prompt"] and first["system_prompt"]
    started = [e for e in saved["events"] if e["type"] == "agent_started"]
    assert started and "context_from" in started[0]["data"] and started[0]["t_ms"] is not None
    assert (tmp_path / "home" / "runs" / f"{ids[0]}.json").exists()

    _, listing, _ = request(base, "/api/runs?flow=panel-vote")
    assert {r["run_id"] for r in listing["runs"]} == set(ids)
    _, grouped, _ = request(base, "/api/decisions")
    counts = sorted(d["count"] for d in grouped["decisions"])
    assert counts == [1, 2]  # the two spellings of "ship it?" are one decision

    status, result, _ = request(base, f"/api/runs/{ids[0]}/feedback",
                                {"rating": 4, "note": "worked", "outcome_good": True})
    assert status == 200 and result["feedback"]["rating"] == 4
    assert request(base, f"/api/runs/{ids[0]}/feedback", {"rating": 9})[0] == 400

    _, stats, _ = request(base, "/api/stats")
    assert stats["totals"]["runs"] == 3 and stats["by_flow"]["panel-vote"]["avg_rating"] == 4
    assert stats["by_model"]["fake"]["calls"] == stats["totals"]["calls"]
    _, real, _ = request(base, "/api/stats?real=1")
    assert real["totals"]["runs"] == 0  # rehearsals left out

    _, flows, _ = request(base, "/api/meta")
    pv = next(f for f in flows["flows"] if f["id"] == "panel-vote")
    assert pv["runs"] == 3 and pv["last_run"]["run_id"] in ids

    assert request(base, f"/api/runs/{ids[2]}/delete", {})[0] == 200
    assert request(base, f"/api/runs/{ids[2]}")[0] == 404
    assert request(base, "/api/runs/run_nothex")[0] == 400
    assert request(base, "/api/runs/run_000000000000/feedback", {"rating": 3})[0] == 404


def test_suggest_and_validate_problems(server):
    base, _ = server
    status, result, _ = request(base, "/api/suggest",
                                {"question": "Which of three vendors should we pick? Let them vote."})
    assert status == 200 and len(result["suggestions"]) == 3
    top = result["suggestions"][0]
    assert top["reason"].startswith("Fits because") and top["estimate"]["max_calls"] > 0
    assert "vote" in json.dumps(top["flow"])
    assert request(base, "/api/suggest", {"question": " "})[0] == 400

    _, data, _ = request(base, "/api/flows/panel-vote")
    flow = data["flow"]
    flow["steps"][-1] = {"vote": {"agents": ["nobody"], "options": ["only one"]}}
    _, result, _ = request(base, "/api/validate", {"flow": flow})
    problem = result["problems"][0]
    assert problem["message"] == "A vote needs at least two options to choose between."
    assert problem["step"] == "steps[1]" and problem["label"] == "Step 2"
    flow["steps"][-1] = {"vote": {"agents": ["nobody"], "options": ["yes", "no"]}}
    _, result, _ = request(base, "/api/validate", {"flow": flow})
    assert any("isn't defined" in p["message"] for p in result["problems"])


def test_draft_repairs_an_invalid_answer(tmp_path):
    good = """```yaml
id: hire-check
name: Hire check
agents:
  pro: {model: sonnet, role: Argue for hiring now.}
  con: {model: sonnet, role: Argue for waiting.}
  chair: {model: sonnet, role: Decide.}
steps:
  - parallel: [pro, con]
  - synthesize: chair
stop: {max_cost_usd: 1.0, max_calls: 10}
```
WHY: Two sides then a decider is enough for a yes/no hire."""
    answers = iter(["```yaml\nid: Bad Id\nagents: {}\nsteps: []\n```", good])
    scripted = ScriptedProvider(lambda system, prompt: next(answers))
    providers = default_providers()
    providers["anthropic"] = scripted
    httpd, base = _start(tmp_path, providers)
    try:
        status, result, _ = request(base, "/api/draft",
                                    {"question": "Should we hire now?", "model": "sonnet"})
        assert status == 200 and result["ok"], result
        assert result["attempts"] == 2 and result["flow"]["id"] == "hire-check"
        assert result["why"].startswith("Two sides")
        assert "not valid" in scripted.calls[1]["prompt"]

        answers = iter(["no yaml here"] * 3)
        status, result, _ = request(base, "/api/draft",
                                    {"question": "Should we hire now?", "model": "sonnet",
                                     "flow": {"id": "x"}, "message": "add a CFO"})
        assert status == 200 and not result["ok"] and result["reason"] == "invalid"
        assert result["problems"]
        assert "add a CFO" in scripted.calls[-1]["prompt"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def _node(*args, timeout=90):
    return subprocess.run(["node", *map(str, args)], capture_output=True, text=True,
                          timeout=timeout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_ui_flow_model_round_trips_every_flow(server):
    """layout.js: every flow converts to the editor model and back unchanged, and lays out."""
    base, _ = server
    completed = _node(SMOKE_DIR / "model.js", UI_DIR, base)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _has_jsdom() -> bool:
    if shutil.which("node") is None:
        return False
    return _node(SMOKE_DIR / "dom_smoke.js", "--check", timeout=20).returncode == 0


@pytest.mark.skipif(not _has_jsdom(), reason="jsdom is not installed (npm install jsdom)")
def test_ui_dom_smoke(slow_server):
    """Drive every view in jsdom: ask, library, editor, live and saved replays, notebook."""
    base, tmp_path = slow_server
    from llm_critique.framework.profile import write_starter

    write_starter(tmp_path / "home")  # so the replay can show the delegation label
    completed = _node(SMOKE_DIR / "dom_smoke.js", base + "/", timeout=240)
    assert completed.returncode == 0, completed.stdout + completed.stderr
