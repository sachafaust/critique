"""The decision-flow skill: its files, the install command, host mode and the agent-facing CLI."""

import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml

from llm_critique.framework import skillpkg

from llm_critique.framework.cli import main
from llm_critique.framework.host import AnswerError, parse_answers, plan_calls, record_from_answers
from llm_critique.framework.models import ModelRegistry
from llm_critique.framework.personas import PersonaLibrary
from llm_critique.framework.primitives import REGISTRY
from llm_critique.framework.spec import FlowStore, validate_flow

from .helpers import isolate_accounts

SKILL = skillpkg.SKILL_SOURCE
QUESTION = "Should we migrate the billing service to Postgres this quarter or wait?"
# Fields every Agent Skills surface accepts; claude.ai and the API reject anything else.
PORTABLE_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CRITIQUE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    isolate_accounts(monkeypatch)


@pytest.fixture(scope="module")
def env():
    return ModelRegistry.load(), PersonaLibrary(), FlowStore()


def _frontmatter(path: Path):
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    assert match, "SKILL.md must start with YAML frontmatter"
    return yaml.safe_load(match.group(1)), match.group(2)


def _run_cli(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def _answer(call, confidence=0.9):
    option = call["options"][0] if call["options"] else "Wait one quarter"
    lines = [f"As {call['agent']}: the risk is the data migration window.",
             f"RECOMMENDATION: {option}", f"CONFIDENCE: {confidence}", f"SCORE: {confidence}"]
    if call["options"]:
        lines.append(f"VOTE: {option}")
    return "\n".join(lines)


# ── the skill files ───────────────────────────────────────────────────────────


def test_skill_md_follows_the_agent_skills_format():
    meta, body = _frontmatter(SKILL / "SKILL.md")
    assert set(meta) <= PORTABLE_FIELDS
    assert meta["name"] == SKILL.name == "decision-flow"
    assert re.match(r"^[a-z0-9-]{1,64}$", meta["name"])
    assert "claude" not in meta["name"] and "anthropic" not in meta["name"]
    assert 50 < len(meta["description"]) <= 1024
    assert len(body.splitlines()) < 500
    for ref in re.findall(r"references/[\w./-]+\.md", body):
        assert (SKILL / ref).exists(), ref


def test_skill_mentions_only_real_commands():
    _, body = _frontmatter(SKILL / "SKILL.md")
    text = body + (SKILL / "references" / "host-mode.md").read_text(encoding="utf-8")
    parser_commands = set(
        main.__globals__["build_parser"]()._subparsers._group_actions[0].choices
    )
    used = set(re.findall(r"critique-flow ([a-z-]+)", text))
    assert used and used <= parser_commands, used - parser_commands


def test_codex_settings_file():
    data = yaml.safe_load((SKILL / "agents" / "openai.yaml").read_text(encoding="utf-8"))
    assert data["interface"]["display_name"]
    assert data["policy"]["allow_implicit_invocation"] is True


def test_flow_format_reference_covers_every_primitive_and_its_examples_validate(env):
    registry, personas, _ = env
    text = (SKILL / "references" / "flow-format.md").read_text(encoding="utf-8")
    for name in REGISTRY:
        assert f"`{name}`" in text, name
    examples = re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)
    assert len(examples) >= 2
    for example in examples:
        report = validate_flow(yaml.safe_load(example), registry, personas)
        assert report.ok, report.errors


# ── install ───────────────────────────────────────────────────────────────────


def test_install_both_targets_then_reinstall_backs_up(tmp_path, capsys):
    code, out, _ = _run_cli(capsys, "install-skill", "--json")
    assert code == 0
    results = json.loads(out)
    assert {r["skill"] for r in results} == {"decision", "decision-flow"}
    assert (tmp_path / "user/.claude/skills/decision/SKILL.md").exists()
    assert (tmp_path / "user/.claude/skills/decision/references/flows/frame-then-council.yaml").exists()
    results = [r for r in results if r["skill"] == "decision-flow"]
    paths = {r["target"]: Path(r["path"]) for r in results}
    assert paths["claude"] == tmp_path / "user/.claude/skills/decision-flow"
    assert paths["codex"] == tmp_path / "user/.agents/skills/decision-flow"
    for path in paths.values():
        assert (path / "SKILL.md").read_text() == (SKILL / "SKILL.md").read_text()
        assert (path / "references/flows/panel-vote.yaml").exists()
        assert "## richard_feynman" in (path / "references/personas.md").read_text()

    launcher = paths["claude"] / "scripts" / "critique-flow"
    if os.name != "nt":
        done = subprocess.run([str(launcher), "list", "--json"], capture_output=True, text=True,
                              cwd=str(tmp_path), env={**os.environ, "PYTHONPATH": ""})
        assert done.returncode == 0, done.stderr
        assert "panel-vote" in [f["id"] for f in json.loads(done.stdout)["flows"]]

    code, out, _ = _run_cli(capsys, "install-skill", "--target", "claude", "--json")
    backups = [Path(r["backup"]) for r in json.loads(out)]
    assert all((backup / "SKILL.md").exists() for backup in backups)
    # Backups stay out of the skills folder, so the old copy isn't loaded as a second skill.
    assert sorted(p.name for p in paths["claude"].parent.iterdir()) == ["decision", "decision-flow"]


def test_install_project_scope_link_and_dest(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, _ = _run_cli(capsys, "install-skill", "--target", "codex", "--scope", "project",
                            "--link", "--skill", "decision-flow", "--json")
    path = Path(json.loads(out)[0]["path"])
    assert path == tmp_path / ".agents/skills/decision-flow"
    assert path.is_symlink() and path.resolve() == SKILL.resolve()

    code, out, _ = _run_cli(capsys, "install-skill", "--target", "codex", "--dest",
                            str(tmp_path / "codex-home/skills"), "--json")
    assert (tmp_path / "codex-home/skills/decision-flow/SKILL.md").exists()

    code, out, _ = _run_cli(capsys, "install-skill", "--dry-run", "--json")
    for item in json.loads(out):
        assert not Path(item["path"]).exists()


def test_zip_for_claude_ai(tmp_path, capsys):
    code, out, _ = _run_cli(capsys, "install-skill", "--zip", str(tmp_path / "dist"), "--json")
    path = Path(json.loads(out)["zip"])
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        meta, _ = (
            yaml.safe_load(archive.read("decision-flow/SKILL.md").decode().split("---")[1]),
            None,
        )
    assert all(name.startswith("decision-flow/") for name in names)
    assert not any("/scripts/" in name for name in names)  # no local paths in the upload
    assert "decision-flow/references/host-mode.md" in names
    assert set(meta) <= PORTABLE_FIELDS


# ── host mode ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("flow_id", [item["id"] for item in FlowStore().list()])
def test_host_mode_completes_every_builtin_flow(env, flow_id):
    registry, personas, store = env
    raw, _ = store.load_raw(flow_id)
    flow = validate_flow(raw, registry, personas).flow
    answers, inputs = {}, {}
    for _ in range(60):
        plan = plan_calls(flow, QUESTION, registry, personas, answers, inputs=inputs)
        if plan["status"] == "complete":
            break
        if plan["status"] == "needs_input":
            inputs[plan["checkpoint"]["checkpoint_index"]] = "continue"
            continue
        assert plan["calls"], plan
        indexes = [c["call_index"] for c in plan["calls"]]
        assert indexes == list(range(len(answers) + 1, len(answers) + 1 + len(indexes)))
        for call in plan["calls"]:
            assert call["system"] and call["prompt"].startswith("Question: " + QUESTION)
            assert "RECOMMENDATION:" in call["prompt"]
            answers[call["call_index"]] = {"agent": call["agent"], "text": _answer(call)}
    else:
        pytest.fail("host mode did not finish")
    result = record_from_answers(flow, QUESTION, registry, personas, answers, inputs=inputs)
    record = result.record
    assert record.mode == "host"
    assert len(record.checkpoints) == len(inputs)
    assert record.calls == len(answers) and record.cost_usd == 0
    assert record.recommendation and "host mode" in record.decided_by
    assert record.stop_reason.startswith("completed")


def test_host_mode_parallel_calls_come_together_and_vote_is_tallied(env):
    registry, personas, store = env
    raw, _ = store.load_raw("panel-vote")
    flow = validate_flow(raw, registry, personas).flow
    first = plan_calls(flow, QUESTION, registry, personas)
    assert [c["agent"] for c in first["calls"]] == ["feynman", "nadella", "voss", "conrad"]
    # Parallel agents see the same empty snapshot, not each other.
    assert all("Contributions so far" not in c["prompt"] for c in first["calls"])
    answers = {c["call_index"]: {"agent": c["agent"], "text": _answer(c)} for c in first["calls"]}
    second = plan_calls(flow, QUESTION, registry, personas, answers)
    assert all(c["options"] == ["go", "no-go", "defer"] for c in second["calls"])
    assert all("### feynman" in c["prompt"] for c in second["calls"])
    for i, call in enumerate(second["calls"]):
        text = _answer(call).replace("VOTE: go", "VOTE: " + ("defer" if i else "go"))
        answers[call["call_index"]] = {"agent": call["agent"], "text": text}
    record = record_from_answers(flow, QUESTION, registry, personas, answers).record
    assert record.vote.winner == "defer"
    assert [p.agent for p in record.dissent] == ["feynman"]


def test_host_mode_loop_keeps_going_while_scores_are_low(env):
    registry, personas, store = env
    raw, _ = store.load_raw("creator-critic")
    flow = validate_flow(raw, registry, personas).flow
    answers = {}
    while True:
        plan = plan_calls(flow, QUESTION, registry, personas, answers)
        if plan["status"] == "complete":
            break
        for call in plan["calls"]:
            answers[call["call_index"]] = {"agent": call["agent"], "text": _answer(call, 0.3)}
    record = record_from_answers(flow, QUESTION, registry, personas, answers).record
    assert "did not converge" in record.stop_reason or record.iterations == raw["steps"][0][
        "iterate_until"]["max"]


def test_answers_parsing_and_mismatch():
    text = "notes before\n=== call 1 · skeptic ===\nfirst\n\n=== call 2 ===\nsecond\n"
    parsed = parse_answers(text)
    assert parsed == {1: {"agent": "skeptic", "text": "first"}, 2: {"agent": None, "text": "second"}}
    jsonl = '{"call_index": 1, "agent": "a", "text": "x"}\n{"call_index": 2, "text": "y"}'
    assert parse_answers(jsonl)[2]["text"] == "y"
    with pytest.raises(AnswerError):
        parse_answers("=== call 1 ===\na\n=== call 1 ===\nb")
    with pytest.raises(AnswerError):
        parse_answers("just text")


def test_host_mode_cli_round_trip(tmp_path, capsys):
    question = tmp_path / "q.txt"
    question.write_text(QUESTION)
    answers = tmp_path / "answers.md"
    answers.write_text("")
    for _ in range(10):
        code, out, _ = _run_cli(capsys, "plan", "design-debate", "-f", str(question),
                                "--answers", str(answers), "--json")
        plan = json.loads(out)
        if plan["status"] == "complete":
            break
        with open(answers, "a") as handle:
            for call in plan["calls"]:
                handle.write(f"=== call {call['call_index']} · {call['agent']} ===\n"
                             f"{_answer(call)}\n\n")
    code, out, _ = _run_cli(capsys, "record", "design-debate", "-f", str(question),
                            "--answers", str(answers), "--json")
    assert code == 0
    data = json.loads(out)
    assert data["mode"] == "host" and Path(data["saved_to"]).exists()
    code, out, _ = _run_cli(capsys, "history", "--json")
    assert json.loads(out)[0]["mode"] == "host"

    # Recording with missing answers saves nothing and says what's left.
    answers.write_text("")
    code, out, err = _run_cli(capsys, "record", "design-debate", "-f", str(question),
                              "--answers", str(answers), "--json")
    assert code == 5 and json.loads(out)["status"] == "needs_answers"

    answers.write_text("=== call 1 · nobody ===\nhi\n")
    code, out, _ = _run_cli(capsys, "plan", "design-debate", "-f", str(question),
                            "--answers", str(answers), "--json")
    assert code == 2 and "belongs to" in json.loads(out)["error"]


# ── agent-facing CLI ──────────────────────────────────────────────────────────


def test_doctor_and_schema(capsys, monkeypatch):
    code, out, _ = _run_cli(capsys, "doctor", "--json")
    report = json.loads(out)
    assert code == 0 and report["engine_ready"] is False and report["host_mode_ready"] is True
    assert {"claude", "codex"} <= set(report["skill"])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    code, out, _ = _run_cli(capsys, "doctor", "--json")
    assert "sk-test-not-real" not in out
    sonnet = next(m for m in json.loads(out)["models"] if m["alias"] == "sonnet")
    assert sonnet["key_present"] is True

    code, out, _ = _run_cli(capsys, "schema")
    schema = json.loads(out)
    assert {p["name"] for p in schema["primitives"]} == set(REGISTRY)
    assert "agents" in schema["flow_schema"]["properties"]


def test_list_suggest_estimate_validate_json(tmp_path, capsys):
    code, out, _ = _run_cli(capsys, "list", "--json")
    listing = json.loads(out)
    assert {"flows", "personas", "models", "primitives"} <= set(listing)

    question = tmp_path / "q.txt"
    question.write_text(QUESTION)
    code, out, _ = _run_cli(capsys, "suggest", "-f", str(question), "--json")
    rows = json.loads(out)
    assert len(rows) == 3 and rows[0]["reason"].startswith("Fits because")
    assert "panel-vote" in [r["id"] for r in rows]  # "should ... or wait" is a choice

    code, out, _ = _run_cli(capsys, "estimate", "panel-vote", "--json", "--budget", "0.5")
    info = json.loads(out)
    assert info["missing_keys"] == ["ANTHROPIC_API_KEY"] and info["budget_usd"] == 0.5
    assert info["sends_question_to"] == ["anthropic"]
    code, out, _ = _run_cli(capsys, "estimate", "panel-vote", "--fake", "--json")
    assert json.loads(out)["missing_keys"] == [] and json.loads(out)["sends_question_to"] == []

    bad = tmp_path / "bad.yaml"
    bad.write_text("id: bad\nagents: {a: {model: nope}}\nsteps: [{single: ghost}]\n")
    code, out, _ = _run_cli(capsys, "validate", str(bad), "--json")
    data = json.loads(out)
    assert code == 2 and not data["ok"]
    assert {p["path"] for p in data["problems"]} >= {"agents.a.model"}
    code, out, _ = _run_cli(capsys, "validate", "no-such-flow", "--json")
    assert code == 2 and json.loads(out)["problems"]


def test_run_exit_codes(tmp_path, capsys):
    code, _, err = _run_cli(capsys, "run", "panel-vote", "-q", QUESTION)
    assert code == 4 and "ANTHROPIC_API_KEY" in err
    code, out, _ = _run_cli(capsys, "run", "panel-vote", "-q", QUESTION, "--fake", "--json",
                            "--budget", "0.0000001")
    assert code == 0  # the fake model costs nothing, so the cap never trips
    flow = tmp_path / "tiny.yaml"
    flow.write_text("id: tiny\nagents: {a: {model: fake}}\n"
                    "steps: [{sequential: [a, a, a]}]\nstop: {max_calls: 2}\n")
    code, out, _ = _run_cli(capsys, "run", str(flow), "-q", QUESTION, "--json")
    assert code == 3 and json.loads(out)["stop_reason"].startswith("budget_exceeded")


def test_save_into_the_library(tmp_path, capsys):
    flow = tmp_path / "mine.yaml"
    flow.write_text("id: mine\nagents: {a: {model: fake}}\nsteps: [{single: a}]\n")
    code, out, _ = _run_cli(capsys, "save", str(flow), "--json")
    saved = json.loads(out)
    assert code == 0 and Path(saved["path"]).parent == tmp_path / "home" / "flows"
    code, out, _ = _run_cli(capsys, "save", str(flow), "--json")
    assert code == 2 and "--force" in json.loads(out)["error"]
    code, out, _ = _run_cli(capsys, "save", str(flow), "--force", "--json")
    assert code == 0
    code, out, _ = _run_cli(capsys, "list", "--json")
    assert "mine" in [f["id"] for f in json.loads(out)["flows"]]
