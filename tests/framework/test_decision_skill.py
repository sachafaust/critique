"""The /decision skill: decision styles, the decision profile, checkpoints and delegation."""

import asyncio
import json
import re
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
import yaml

from llm_critique.framework import otel, profile as profile_mod, skillpkg, styles
from llm_critique.framework.cli import main
from llm_critique.framework.engine import decider_agents, run_flow_sync
from llm_critique.framework.host import (AnswerError, parse_host_file, plan_calls,
                                         record_from_answers)
from llm_critique.framework.models import ModelRegistry
from llm_critique.framework.personas import PersonaLibrary
from llm_critique.framework.providers import FakeProvider
from llm_critique.framework.runstore import RunStore
from llm_critique.framework.spec import FlowStore, validate_flow

from .helpers import isolate_accounts

QUESTION = "Should we rewrite the billing service or keep patching it?"
SKILL_DIR = skillpkg.SKILL_SOURCES["decision"]
PORTABLE_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("CRITIQUE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.delenv("CRITIQUE_PROFILE", raising=False)
    monkeypatch.setenv("CRITIQUE_SESSION_DETECT", "off")
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY",
                "CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CRITIQUE_OTEL", "CRITIQUE_OTEL_FILE"):
        monkeypatch.delenv(key, raising=False)
    isolate_accounts(monkeypatch)


@pytest.fixture(scope="module")
def env():
    return ModelRegistry.load(), PersonaLibrary(), FlowStore()


def _flow(env, flow_id):
    registry, personas, store = env
    raw, source = store.load_raw(flow_id)
    report = validate_flow(raw, registry, personas, source)
    assert report.ok, report.errors
    return report.flow


def _cli(capsys, *args):
    try:
        code = main(list(args))
    except SystemExit as exc:
        code = exc.code
    out = capsys.readouterr()
    return code, out.out, out.err


def _starter(tmp_path):
    return profile_mod.write_starter(tmp_path / "home")


# ── profile ───────────────────────────────────────────────────────────────────


def test_profile_lookup_order_block_and_fingerprint(tmp_path, monkeypatch):
    home = tmp_path / "home"
    assert profile_mod.load_profile(None, home) is None
    path = _starter(tmp_path)
    prof = profile_mod.load_profile(None, home)
    assert prof.source == str(path) and prof.name == "profile"
    assert prof.delegation.is_set() and prof.styles["strategy"] == "frame-then-council"

    short, full = prof.block(False), prof.block(True)
    assert "Principles:" in short and "Default horizon" in short
    assert "An agent may decide alone" not in short and "Evidence they trust" not in short
    assert "An agent may decide alone" in full and "How to write the answer" in full
    fingerprint = prof.fingerprint()
    assert re.fullmatch(r"[0-9a-f]{12}", fingerprint)

    # A named profile, a path, the environment, and none.
    named = profile_mod.write_starter(home, name="work")
    assert profile_mod.load_profile("work", home).source == str(named)
    assert profile_mod.load_profile(str(named), home).source == str(named)
    monkeypatch.setenv("CRITIQUE_PROFILE", "work")
    assert profile_mod.load_profile(None, home).source == str(named)
    assert profile_mod.load_profile("none", home) is None

    text = path.read_text().replace("horizon: 12 months", "horizon: 3 years")
    path.write_text(text)
    assert profile_mod.load_profile("profile", home).fingerprint() != fingerprint

    with pytest.raises(profile_mod.ProfileError):
        profile_mod.load_profile("missing", home)
    with pytest.raises(profile_mod.ProfileError):
        profile_mod.write_starter(home)  # won't overwrite
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nprinciples: [a]\nunknown_field: 1\n")
    with pytest.raises(profile_mod.ProfileError, match="unknown_field"):
        profile_mod.load_profile(str(bad), home)


def test_parse_delegation_lines():
    parse = profile_mod.parse_delegation
    assert parse("x\nDELEGATION: propose: touches customers") == {
        "level": "propose", "reason": "touches customers"}
    assert parse("**DELEGATION:** decide - reversible and cheap")["level"] == "decide"
    assert parse("DELEGATION: <escalate>: hiring")["level"] == "escalate"
    assert parse("DELEGATION: maybe") is None
    assert parse("no line here") is None


# ── styles ────────────────────────────────────────────────────────────────────


def test_every_style_resolves_to_a_valid_flow(env):
    for name in styles.names():
        info = styles.resolve(name)
        _flow(env, info["flow"])
    assert styles.resolve("frame:debate")["flow"] == "eigenquestion-debate"
    with pytest.raises(styles.StyleError):
        styles.resolve("nope")
    with pytest.raises(styles.StyleError):
        styles.resolve("council:loud")


def test_pick_prefers_named_then_profile_then_default(tmp_path):
    prof = profile_mod.load_profile(str(_starter(tmp_path)))
    assert styles.pick("stress", "strategy", prof)["chosen_by"] == "named"
    picked = styles.pick(None, "strategy", prof)
    assert picked["flow"] == "frame-then-council" and picked["chosen_by"] == "profile (strategy)"
    assert styles.pick(None, "other", prof)["chosen_by"] == "profile default"
    assert styles.pick(None, None, None) == {**styles.resolve("council"), "chosen_by": "default"}
    rows = {r["style"]: r for r in styles.listing(prof)}
    assert rows["council-blind"]["default_for"] == ["architecture"]
    assert rows["council"]["default"]


# ── engine: profile, delegation, checkpoints ──────────────────────────────────


def test_profile_reaches_every_agent_and_the_chair_gets_all_of_it(env, tmp_path):
    registry, personas, _ = env
    prof = profile_mod.load_profile(str(_starter(tmp_path)))
    flow = _flow(env, "council-advisors")
    assert decider_agents(flow.steps) == ["chair"]
    result = run_flow_sync(flow, QUESTION, registry, personas, model_override="fake",
                           profile=prof)
    record = result.record
    assert record.profile == prof.summary()
    for c in record.contributions:
        assert "How the decision owner decides" in c.system_prompt
        chair = c.agent == "chair"
        assert ("An agent may decide alone" in c.system_prompt) is chair
        assert ("DELEGATION:" in c.prompt) is chair
    assert record.delegation and record.delegation["level"] in profile_mod.DELEGATION_LEVELS

    plain = run_flow_sync(flow, QUESTION, registry, personas, model_override="fake")
    assert plain.record.profile is None and plain.record.delegation is None
    assert all("decision owner" not in c.system_prompt for c in plain.record.contributions)


def test_deciders_for_flows_without_a_chair(env):
    assert decider_agents(_flow(env, "quick-advisor").steps) == ["advisor"]
    assert decider_agents(_flow(env, "design-debate").steps)  # the debate's judge


def test_checkpoint_carries_on_alone_and_owner_words_reach_later_agents(env):
    registry, personas, _ = env
    flow = _flow(env, "frame-then-council")
    auto = run_flow_sync(flow, QUESTION, registry, personas, model_override="fake").record
    assert [(c.index, c.mode, c.input) for c in auto.checkpoints] == [(1, "auto", "")]
    assert auto.recommendation and auto.stop_reason.startswith("completed")

    seen = []

    async def owner(info):
        seen.append(info)
        return "Reliability matters more than speed for billing.", "ask"

    steered = run_flow_sync(flow, QUESTION, registry, personas, model_override="fake",
                            checkpoint_handler=owner)
    record = steered.record
    assert seen[0]["frame"] and seen[0]["frame"]["question"]
    assert {p["agent"] for p in seen[0]["positions"]} >= {"framer", "gatekeeper"}
    assert record.checkpoints[0].input.startswith("Reliability")
    assert record.checkpoints[0].mode == "ask"
    after = [c.agent for c in record.contributions if "Reliability matters more" in c.prompt]
    assert after == ["pole_a", "pole_b", "outsider", "chair"]
    types = [e.type for e in steered.events]
    assert types.index("checkpoint_reached") < types.index("checkpoint_passed")

    async def says_continue(info):
        return "Continue.", "ask"

    quiet = run_flow_sync(flow, QUESTION, registry, personas, model_override="fake",
                          checkpoint_handler=says_continue).record
    assert quiet.checkpoints[0].input == ""
    assert not any("decision owner said" in c.prompt for c in quiet.contributions)


# ── host mode ─────────────────────────────────────────────────────────────────


def test_parse_host_file_reads_answers_and_checkpoints():
    text = ("=== call 1 · framer ===\nA\nRECOMMENDATION: x\n\n=== checkpoint 1 ===\n"
            "Poles are wrong\n\n=== call 2 · gatekeeper ===\nB\n")
    answers, inputs = parse_host_file(text)
    assert answers[1]["text"].endswith("RECOMMENDATION: x") and answers[2]["agent"] == "gatekeeper"
    assert inputs == {1: "Poles are wrong"}
    answers, inputs = parse_host_file('{"call_index": 1, "agent": "a", "text": "t"}\n'
                                      '{"checkpoint": 1, "text": "go"}')
    assert inputs == {1: "go"} and answers[1]["text"] == "t"
    with pytest.raises(AnswerError):
        parse_host_file("=== checkpoint 1 ===\na\n=== checkpoint 1 ===\nb\n")


def test_host_loop_stops_for_the_owner_at_a_checkpoint(env, tmp_path):
    registry, personas, _ = env
    prof = profile_mod.load_profile(str(_starter(tmp_path)))
    flow = _flow(env, "frame-then-council")
    fake = FakeProvider()
    answers, inputs, stops = {}, {}, []
    for _ in range(40):
        plan = plan_calls(flow, QUESTION, registry, personas, answers, prof, inputs)
        assert plan["profile"] == prof.summary()
        if plan["status"] == "complete":
            break
        if plan["status"] == "needs_input":
            stops.append(plan)
            assert plan["calls"] == [] and "checkpoint 1" in plan["how_to_answer"]
            index = plan["checkpoint"]["checkpoint_index"]
            inputs[index] = "Speed vs reliability is the real axis."
            continue
        for call in plan["calls"]:
            text = asyncio.run(fake.complete(None, call["system"], call["prompt"], None, 100)).text
            answers[call["call_index"]] = {"agent": call["agent"], "text": text}
    assert len(stops) == 1
    record = record_from_answers(flow, QUESTION, registry, personas, answers, prof, inputs).record
    assert record.mode == "host" and record.checkpoints[0].mode == "host"
    assert record.checkpoints[0].input == "Speed vs reliability is the real axis."
    assert record.profile["fingerprint"] == prof.fingerprint() and record.delegation
    # Without the owner's words the record isn't built.
    pending = record_from_answers(flow, QUESTION, registry, personas, answers, prof, {})
    assert isinstance(pending, dict) and pending["status"] == "needs_input"


# ── CLI ───────────────────────────────────────────────────────────────────────


def test_cli_profile_styles_and_style_runs(tmp_path, capsys):
    code, out, _ = _cli(capsys, "profile", "--json")
    assert code == 0 and json.loads(out)["profile"] is None
    code, out, _ = _cli(capsys, "profile", "--init")
    assert code == 0 and (tmp_path / "home/profile.yaml").exists()
    assert _cli(capsys, "profile", "--init")[0] == 2
    code, out, _ = _cli(capsys, "profile", "--json")
    shown = json.loads(out)
    assert shown["profile"]["name"] == "profile" and "An agent may" in shown["full_block"]

    code, out, _ = _cli(capsys, "styles", "--type", "hiring", "--json")
    data = json.loads(out)
    assert data["picked"]["style"] == "council" and set(data["stages"]) >= {"frame", "commit"}
    assert {s["style"] for s in data["styles"]} == set(styles.STYLES)

    q = tmp_path / "q.md"
    q.write_text(QUESTION)
    code, out, _ = _cli(capsys, "plan", "--type", "strategy", "-f", str(q), "--json")
    plan = json.loads(out)
    assert code == 0 and plan["flow"] == "frame-then-council"
    assert plan["style"] == "frame-then-council" and plan["style_chosen_by"] == "profile (strategy)"

    code, out, _ = _cli(capsys, "run", "--style", "stress", "-f", str(q), "--fake", "--json")
    record = json.loads(out)
    assert code == 0 and record["style"] == "stress" and record["flow_id"] == "stress-premortem"
    assert record["profile"]["name"] == "profile"
    code, out, _ = _cli(capsys, "estimate", "--style", "frame:debate", "--json")
    assert json.loads(out)["flow"] == "eigenquestion-debate"

    assert _cli(capsys, "run", "council", "--style", "quick", "-f", str(q), "--fake")[0] == 2
    assert _cli(capsys, "run", "--style", "nope", "-f", str(q), "--fake")[0] == 2
    assert _cli(capsys, "run", "--style", "quick", "--profile", "ghost", "-f", str(q),
                "--fake")[0] == 2
    code, out, _ = _cli(capsys, "run", "--style", "quick", "--profile", "none", "-f", str(q),
                        "--fake", "--json")
    assert json.loads(out)["profile"] is None

    runs = RunStore(tmp_path / "home")
    summaries = runs.list()
    assert {s["style"] for s in summaries} == {"stress", "quick"}
    stats = runs.stats()
    assert stats["by_style"]["stress"]["runs"] == 1


def test_cli_host_loop_with_a_checkpoint_saves_the_record(tmp_path, capsys):
    q = tmp_path / "q.md"
    q.write_text(QUESTION)
    answers = tmp_path / "answers.md"
    answers.write_text("")
    fake = FakeProvider()
    for _ in range(40):
        code, out, _ = _cli(capsys, "plan", "--style", "frame-then-council", "-f", str(q),
                            "--answers", str(answers), "--json")
        plan = json.loads(out)
        if plan["status"] == "complete":
            break
        blocks = []
        if plan["status"] == "needs_input":
            blocks.append(f"=== checkpoint {plan['checkpoint']['checkpoint_index']} ===\n"
                          "Keep the rewrite small.\n")
        for call in plan["calls"]:
            text = asyncio.run(fake.complete(None, call["system"], call["prompt"], None, 100)).text
            blocks.append(f"=== call {call['call_index']} · {call['agent']} ===\n{text}\n")
        with answers.open("a") as handle:
            handle.write("\n".join(blocks) + "\n")
    code, out, err = _cli(capsys, "record", "--style", "frame-then-council", "-f", str(q),
                          "--answers", str(answers), "--json", "--harness", "claude",
                          "--session", "s1")
    record = json.loads(out)
    assert code == 0, err
    assert record["style"] == "frame-then-council" and record["mode"] == "host"
    assert record["checkpoints"][0]["input"] == "Keep the rewrite small."
    saved = RunStore(tmp_path / "home").get(record["run_id"])
    assert saved["record"]["checkpoints"][0]["mode"] == "host"

    # OpenTelemetry carries the style and the checkpoint, but not the owner's words by default.
    spans = otel.run_spans(saved, content=False)
    root = {a["key"]: a["value"] for a in spans[0]["attributes"]}
    assert root["critique.style"]["stringValue"] == "frame-then-council"
    assert root["critique.checkpoints"]["intValue"] == "1"
    events = [e for e in spans[0]["events"] if e["name"] == "critique.checkpoint_passed"]
    assert events and "input" not in {a["key"] for a in events[0]["attributes"]}
    with_content = otel.run_spans(saved, content=True)
    events = [e for e in with_content[0]["events"] if e["name"] == "critique.checkpoint_passed"]
    assert "input" in {a["key"] for a in events[0]["attributes"]}


def test_private_personas_folder_is_read(tmp_path, capsys):
    folder = tmp_path / "home/personas"
    folder.mkdir(parents=True)
    (folder / "my_cfo.yaml").write_text("name: My CFO\ndescription: Watches cash.\n")
    code, out, _ = _cli(capsys, "list", "--json")
    assert "my_cfo" in json.loads(out)["personas"]


# ── skill files and install ───────────────────────────────────────────────────


def _frontmatter(path: Path):
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", path.read_text(encoding="utf-8"), re.DOTALL)
    assert match
    return yaml.safe_load(match.group(1)), match.group(2)


def test_decision_skill_files():
    meta, body = _frontmatter(SKILL_DIR / "SKILL.md")
    assert meta["name"] == "decision" == SKILL_DIR.name
    assert set(meta) <= PORTABLE_FIELDS
    assert len(meta["description"]) <= 1024 and len(body.splitlines()) < 500
    for command in ("critique-flow plan --style", "critique-flow record --style",
                    "=== checkpoint N ===", "critique-flow profile --json", "delegation"):
        assert command in body, command
    table = (SKILL_DIR / "references" / "styles.md").read_text(encoding="utf-8")
    for name in styles.names():
        assert f"`{name}`" in table, name
    for name, style in styles.STYLES.items():
        assert style["flow"] in table
    flow_meta, _ = _frontmatter(skillpkg.SKILL_SOURCE / "SKILL.md")
    assert "/decision" in flow_meta["description"]


def test_install_both_skills_and_zip_one(tmp_path, capsys):
    results = skillpkg.install(["claude"], scope="project", cwd=tmp_path,
                               backups=tmp_path / "backups", skills=skillpkg.expand_skills("all"))
    assert {r["skill"] for r in results} == {"decision", "decision-flow"}
    built = tmp_path / ".claude/skills/decision"
    assert (built / "references/flows/council-advisors.yaml").exists()
    assert (built / "references/personas.md").exists()
    assert (built / "scripts/critique-flow").exists() or not (built / "scripts").exists()
    code, out, _ = _cli(capsys, "install-skill", "--zip", str(tmp_path / "dist"), "--skill",
                        "decision", "--json")
    path = Path(json.loads(out)["zip"])
    assert path.name == "decision.zip"
    names = zipfile.ZipFile(path).namelist()
    assert all(n.startswith("decision/") for n in names)
    assert "decision/references/host-loop.md" in names
    code, out, _ = _cli(capsys, "install-skill", "--zip", str(tmp_path / "both"), "--json")
    assert sorted(Path(p).name for p in json.loads(out)["zips"]) == ["decision-flow.zip",
                                                                       "decision.zip"]
    with pytest.raises(ValueError):
        skillpkg.expand_skills("council")


# ── app ───────────────────────────────────────────────────────────────────────


def test_app_meta_lists_styles_and_runs_use_the_profile(tmp_path):
    from .test_cli_server import _start

    _starter(tmp_path)
    httpd, base = _start(tmp_path)
    try:
        def call(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(base + path, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read())

        meta = call("/api/meta")
        assert {s["style"] for s in meta["styles"]} == set(styles.STYLES)
        raw = next(f for f in meta["flows"] if f["id"] == "frame-then-council")["raw"]
        run_id = call("/api/run", {"flow": raw, "question": QUESTION, "fake": True,
                                   "style": "frame-then-council"})["run_id"]
        for _ in range(200):
            got = call(f"/api/runs/{run_id}")
            if got.get("saved"):
                break
            threading.Event().wait(0.05)
        record = got["record"]
        assert record["checkpoints"][0]["mode"] == "auto"
        assert record["style"] == "frame-then-council"
        if meta["profile"]:
            assert record["profile"]["fingerprint"] == meta["profile"]["fingerprint"]
        try:
            call("/api/run", {"flow": raw, "question": QUESTION, "fake": True, "style": "nope"})
            raise AssertionError("an unknown style should be refused")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
