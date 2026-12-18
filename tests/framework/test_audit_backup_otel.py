"""Sessions, the decision lifecycle, the audit log, OpenTelemetry export and backups."""

import io
import json
import threading
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from llm_critique.framework import backup, otel, skillpkg
from llm_critique.framework.audit import AuditLog
from llm_critique.framework.cli import main
from llm_critique.framework.models import ModelRegistry
from llm_critique.framework.runstore import RunStore
from llm_critique.framework.session import _harness_of, detect_session

from .helpers import isolate_accounts


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    home = tmp_path / "critique-home"
    monkeypatch.setenv("CRITIQUE_HOME", str(home))
    monkeypatch.setenv("CRITIQUE_SESSION_DETECT", "off")
    for name in ("CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CRITIQUE_HARNESS", "CRITIQUE_SESSION_ID",
                 "CRITIQUE_OTEL", "CRITIQUE_OTEL_FILE", "OTEL_EXPORTER_OTLP_ENDPOINT",
                 "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    isolate_accounts(monkeypatch)
    return home


def _run(capsys, *args):
    capsys.readouterr()
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def _fake_run(capsys, flow="eigenquestion-explode", question="Should we ship the beta now?",
              *extra):
    code, out, _ = _run(capsys, "run", flow, "-q", question, "--fake", "--json", *extra)
    assert code == 0
    return json.loads(out)["run_id"]


# ── sessions ──────────────────────────────────────────────────────────────────


def test_detect_session_from_flags_env_and_command_names():
    assert detect_session(harness="pi", session_id="s1", env={}, process_tree=False)["harness"] == "pi"
    block = detect_session(env={"CLAUDECODE": "1", "CLAUDE_CODE_SESSION_ID": "abc"},
                           process_tree=False)
    assert (block["harness"], block["session_id"], block["detected_by"]) == ("claude", "abc", "env")
    block = detect_session(env={"CRITIQUE_HARNESS": "opencode", "CRITIQUE_SESSION_ID": "x"},
                           process_tree=False)
    assert (block["harness"], block["detected_by"]) == ("opencode", "explicit")
    assert "harness" not in detect_session(env={}, process_tree=False)
    assert _harness_of("/usr/local/bin/claude --resume") == "claude"
    assert _harness_of("node /opt/homebrew/bin/codex exec") == "codex"
    assert _harness_of("bun /Users/me/.bun/bin/opencode") == "opencode"
    assert _harness_of("/usr/bin/python3 -m pytest") is None


def test_runs_carry_their_session_and_group_by_it(capsys):
    _fake_run(capsys, "eigenquestion-explode", "Q one", "--harness", "claude", "--session", "s-1",
              "--label", "Pricing review")
    _fake_run(capsys, "eigenquestion-explode", "Q two", "--harness", "claude", "--session", "s-1")
    _fake_run(capsys, "eigenquestion-explode", "Q three", "--harness", "pi", "--session", "p-9")
    _fake_run(capsys, "eigenquestion-explode", "Q four")
    sessions = {s["key"]: s for s in RunStore().sessions()}
    assert sessions["s-1"]["count"] == 2 and sessions["s-1"]["label"] == "Pricing review"
    assert sessions["p-9"]["harness"] == "pi"
    assert sessions["source:cli"]["count"] == 1
    code, out, _ = _run(capsys, "sessions", "--json")
    assert {s["key"] for s in json.loads(out)} == {"s-1", "p-9", "source:cli"}


# ── decisions and the audit log ─────────────────────────────────────────────────


def test_decision_lifecycle_is_validated_and_audited(capsys):
    run_id = _fake_run(capsys)
    store = RunStore()
    with pytest.raises(ValueError):
        store.set_decision(run_id, {"status": "maybe"})
    with pytest.raises(ValueError):
        store.set_decision(run_id, {"review_by": "next week"})
    with pytest.raises(ValueError):
        store.set_decision(run_id, {"outcome": {"result": "great"}})
    with pytest.raises(ValueError):
        store.set_decision(run_id, {})

    code, out, _ = _run(capsys, "decision", run_id, "--status", "accepted", "--expect",
                        "signups double", "--review-by", "2020-01-01", "--json")
    assert code == 0 and json.loads(out)["status"] == "accepted"
    code, out, _ = _run(capsys, "review", "--json")
    assert [r["run_id"] for r in json.loads(out)] == [run_id]
    code, out, _ = _run(capsys, "decision", run_id, "--outcome", "partly", "--outcome-note",
                        "up 40%", "--json")
    decision = json.loads(out)
    assert decision["outcome"]["result"] == "partly" and decision["outcome"]["source"] == "human"
    code, out, _ = _run(capsys, "review", "--json")
    assert json.loads(out) == []  # an outcome closes the review

    actions = [e["action"] for e in store.audit.entries(run_id)]
    assert actions == ["run.saved", "decision.updated", "outcome.recorded"]
    assert RunStore().stats()["by_flow"]["eigenquestion-explode"]["right_rate"] == 0.5
    code, out, _ = _run(capsys, "audit", "--verify", "--json")
    report = json.loads(out)
    assert code == 0 and report["ok"] and report["entries"] == 3
    assert report["records"]["ok"] == 1


def test_audit_verify_catches_edits_and_changed_records(capsys, isolated):
    run_id = _fake_run(capsys)
    _run(capsys, "decision", run_id, "--status", "rejected")
    log = isolated / "audit.jsonl"
    lines = log.read_text().splitlines()

    # Editing an entry breaks its hash.
    tampered = json.loads(lines[1])
    tampered["summary"] = "accepted all along"
    log.write_text("\n".join([lines[0], json.dumps(tampered)]) + "\n")
    report = AuditLog(isolated).verify()
    assert not report["ok"] and report["line"] == 2

    # Removing an entry breaks the chain.
    log.write_text(lines[1] + "\n")
    assert not AuditLog(isolated).verify()["ok"]
    log.write_text("\n".join(lines) + "\n")
    assert AuditLog(isolated).verify()["ok"]

    # Changing a saved record shows up too.
    path = isolated / "runs" / f"{run_id}.json"
    data = json.loads(path.read_text())
    data["record"]["recommendation"] = "something else"
    path.write_text(json.dumps(data))
    code, out, _ = _run(capsys, "audit", "--verify", "--json")
    assert code != 0 and json.loads(out)["records"]["changed"] == [run_id]


def test_delete_is_audited(capsys):
    run_id = _fake_run(capsys)
    store = RunStore()
    store.delete(run_id, actor={"via": "test"})
    last = store.audit.tail(1)[0]
    assert last["action"] == "run.deleted" and last["data"]["record_sha256"]


# ── OpenTelemetry ─────────────────────────────────────────────────────────────


def test_otel_span_tree_follows_the_genai_conventions(capsys):
    run_id = _fake_run(capsys, "eigenquestion-gated", "Is this the right framing?")
    data = RunStore().get(run_id)
    payload = otel.to_otlp([data], ModelRegistry.load())
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    by_id = {s["spanId"]: s for s in spans}
    attrs = lambda s: {a["key"]: next(iter(a["value"].values())) for a in s["attributes"]}
    root = spans[0]
    assert root["name"] == "invoke_workflow eigenquestion-gated" and "parentSpanId" not in root
    assert attrs(root)["gen_ai.operation.name"] == "invoke_workflow"
    assert attrs(root)["gen_ai.conversation.id"] == run_id
    agents = [s for s in spans if s["name"].startswith("invoke_agent ")]
    assert len(agents) == data["record"]["calls"]
    for span in agents:
        a = attrs(span)
        assert a["gen_ai.operation.name"] == "invoke_agent"
        assert a["gen_ai.conversation.id"] == run_id
        assert a["gen_ai.provider.name"] == "critique.fake"
        step = by_id[span["parentSpanId"]]
        assert by_id[step["parentSpanId"]] is root
        assert int(span["startTimeUnixNano"]) <= int(span["endTimeUnixNano"])
    rounds = {attrs(s).get("critique.iteration") for s in spans if " round " in s["name"]}
    assert rounds == {"1", "2", "3"} or rounds == {1, 2, 3} or len(rounds) >= 2
    assert len({s["traceId"] for s in spans}) == 1 and len(by_id) == len(spans)
    # Same run, same ids, so a backend can de-duplicate.
    again = otel.to_otlp([data], ModelRegistry.load())
    assert again == payload

    # Content stays out unless asked for.
    text = json.dumps(payload)
    assert "Is this the right framing" not in text and "gen_ai.input.messages" not in text
    with_content = json.dumps(otel.to_otlp([data], content=True))
    assert "Is this the right framing" in with_content and "gen_ai.output.messages" in with_content
    assert otel.capture_content(env={"OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "SPAN_ONLY"})
    assert not otel.capture_content(env={"OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "EVENT_ONLY"})
    assert "actor" not in text and data["session"].get("actor", "@@") not in text


def test_otel_headers_and_endpoints():
    env = {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318/",
           "OTEL_EXPORTER_OTLP_HEADERS": "Authorization=Basic%20abc,x-team=decisions"}
    assert otel.endpoint_from_env(env) == "http://collector:4318/v1/traces"
    assert otel.headers_from_env(env) == {"Authorization": "Basic abc", "x-team": "decisions"}
    assert otel.auto_export_target(env) is None  # sending each run needs CRITIQUE_OTEL=1
    assert otel.auto_export_target({**env, "CRITIQUE_OTEL": "1"}) == {
        "endpoint": "http://collector:4318/v1/traces"}
    with pytest.raises(ValueError):
        otel.send({}, "file:///etc/passwd")


def test_otel_sends_to_a_collector_and_auto_exports(capsys, monkeypatch, tmp_path):
    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers.get("x-key"), json.loads(body)))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        run_id = _fake_run(capsys)
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-key=secret")
        code, out, _ = _run(capsys, "otel", run_id, "--endpoint", endpoint)
        assert code == 0 and "Sent 1 run(s)" in out
        assert received[0][0] == "/v1/traces" and received[0][1] == "secret"

        monkeypatch.setenv("CRITIQUE_OTEL", "1")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", endpoint)
        _fake_run(capsys)
        assert len(received) == 2  # sent as it was saved
    finally:
        httpd.shutdown()
        httpd.server_close()

    monkeypatch.delenv("CRITIQUE_OTEL")
    monkeypatch.setenv("CRITIQUE_OTEL_FILE", str(tmp_path / "traces.jsonl"))
    _fake_run(capsys)
    lines = (tmp_path / "traces.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["resourceSpans"]


# ── backups ───────────────────────────────────────────────────────────────────


def test_backup_round_trip_verifies_and_never_overwrites(capsys, tmp_path, monkeypatch):
    first = _fake_run(capsys, "eigenquestion-explode", "Q one")
    _fake_run(capsys, "eigenquestion-explode", "Q two")
    _run(capsys, "decision", first, "--status", "accepted", "--outcome", "right")
    flows = tmp_path / "flows"
    flows.mkdir()
    (flows / "mine.yaml").write_text("id: mine\n")
    code, out, _ = _run(capsys, "--flows-dir", str(flows), "export", "--out", str(tmp_path / "bk"),
                        "--json")
    result = json.loads(out)
    assert code == 0 and result["runs"] == 2
    zip_path = Path(result["path"])
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        madr = archive.read(f"madr/{first}.md").decode()
    assert {"manifest.json", "audit.jsonl", "decisions.jsonl", "flows/mine.yaml",
            f"runs/{first}.json"} <= names
    assert manifest["format"] == "critique-backup" and manifest["audit"]["ok"]
    assert "status: accepted" in madr and "## Decision Outcome" in madr
    assert "EIGENQUESTION:" not in madr  # label lines are stripped from the prose

    # Restore into an empty home: everything comes back and checks out.
    monkeypatch.setenv("CRITIQUE_HOME", str(tmp_path / "restored"))
    new_flows = tmp_path / "restored-flows"
    code, out, _ = _run(capsys, "--flows-dir", str(new_flows), "import", str(zip_path), "--json")
    report = json.loads(out)
    assert code == 0 and len(report["added"]) == 2 and report["flows_added"] == ["mine"]
    assert report["audit_imported"]["ok"]
    restored = RunStore()
    assert restored.get(first)["decision"]["status"] == "accepted"
    assert restored.verify_record(first) is True
    code, out, _ = _run(capsys, "import", str(zip_path), "--json")
    assert json.loads(out)["same"] and not json.loads(out)["added"]

    # A file that doesn't match the manifest is refused.
    raw = zip_path.read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buffer, "w") as dst:
        for name in src.namelist():
            body = src.read(name)
            if name == f"runs/{first}.json":
                data = json.loads(body)
                data["record"]["recommendation"] = "tampered"
                body = json.dumps(data).encode()
            dst.writestr(name, body)
    monkeypatch.setenv("CRITIQUE_HOME", str(tmp_path / "third"))
    report = backup.import_zip(RunStore(), buffer.getvalue())
    assert [b["path"] for b in report["bad"]] == [f"runs/{first}.json"]
    with pytest.raises(backup.BackupError):
        backup.import_zip(RunStore(), b"not a zip")


def test_jsonl_and_madr_exports(capsys, tmp_path):
    _fake_run(capsys)
    code, out, _ = _run(capsys, "export", "--format", "jsonl", "--out",
                        str(tmp_path / "runs.jsonl"), "--json")
    line = json.loads((tmp_path / "runs.jsonl").read_text().splitlines()[0])
    assert line["decision"]["status"] == "proposed" and "record_sha256" in line
    code, out, _ = _run(capsys, "export", "--format", "madr", "--out", str(tmp_path / "md"),
                        "--json")
    assert len(list((tmp_path / "md").glob("run_*.md"))) == 1


# ── skill targets ─────────────────────────────────────────────────────────────


def test_install_for_every_harness_writes_each_folder_once(tmp_path):
    results = skillpkg.install(skillpkg.expand_targets("all"), scope="project", cwd=tmp_path,
                               backups=tmp_path / "backups", skills=skillpkg.SKILLS)
    assert (tmp_path / ".claude/skills/decision/SKILL.md").exists()
    results = [r for r in results if r["skill"] == "decision-flow"]
    by_target = {r["target"]: r for r in results}
    assert by_target["claude"]["mode"] == "copy"
    assert by_target["codex"]["mode"] == "copy"
    assert by_target["pi"]["shared_with"] == "codex"
    assert by_target["opencode"]["covered_by"] == "claude"
    assert (tmp_path / ".claude/skills/decision-flow/SKILL.md").exists()
    assert (tmp_path / ".agents/skills/decision-flow/SKILL.md").exists()
    assert not (tmp_path / ".opencode").exists()  # it reads .claude/skills already

    alone = skillpkg.install(["opencode"], scope="project", cwd=tmp_path,
                             backups=tmp_path / "backups")
    assert Path(alone[0]["path"]) == tmp_path / ".opencode/skills/decision-flow"
    assert (tmp_path / ".opencode/skills/decision-flow/SKILL.md").exists()
    with pytest.raises(ValueError):
        skillpkg.expand_targets("cursor")


# ── server ────────────────────────────────────────────────────────────────────


def test_server_decision_sessions_audit_export(tmp_path):
    from .test_cli_server import _start

    httpd, base = _start(tmp_path)
    try:
        def call(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base + path, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                return resp.headers, resp.read()

        flows = json.loads(call("/api/meta")[1])["flows"]
        raw = next(f for f in flows if f["id"] == "eigenquestion-explode")["raw"]
        run_id = json.loads(call("/api/run", {"flow": raw, "question": "Q?", "fake": True})[1])["run_id"]
        for _ in range(100):
            if json.loads(call(f"/api/runs/{run_id}")[1]).get("saved"):
                break
            threading.Event().wait(0.1)
        got = json.loads(call(f"/api/runs/{run_id}")[1])
        assert got["decision"]["status"] == "proposed" and got["session"]["harness"] == "app"
        res = json.loads(call(f"/api/runs/{run_id}/decision", {"status": "accepted"})[1])
        assert res["decision"]["status"] == "accepted"
        sessions = json.loads(call("/api/sessions")[1])
        assert sessions["sessions"][0]["harness"] == "app"
        trail = json.loads(call(f"/api/audit?run={run_id}")[1])["entries"]
        assert {e["action"] for e in trail} == {"run.saved", "decision.updated"}
        assert json.loads(call("/api/audit/verify")[1])["ok"]
        headers, body = call(f"/api/runs/{run_id}/otel")
        assert "attachment" in headers["Content-Disposition"]
        assert json.loads(body)["resourceSpans"]
        headers, body = call("/api/export")
        assert headers["Content-Type"] == "application/zip"
        assert f"runs/{run_id}.json" in zipfile.ZipFile(io.BytesIO(body)).namelist()
    finally:
        httpd.shutdown()
        httpd.server_close()
