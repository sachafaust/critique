"""Running agents on your own Claude Code / Codex login, and loading keys from a keys file."""

import json
import os
import sys
from pathlib import Path

import pytest

from llm_critique.framework import keys as keys_module
from llm_critique.framework.cli import main
from llm_critique.framework.keys import load_keys, parse_env_text
from llm_critique.framework.models import ModelRegistry

from .helpers import isolate_accounts

QUESTION = "Should we move the nightly batch jobs to the new scheduler now or wait?"

FAKE_CLAUDE = r'''
import json, os, sys
log = os.environ["FAKE_CLI_LOG"]
prompt = sys.stdin.read()
args = sys.argv[1:]
with open(log, "a") as handle:
    handle.write(json.dumps({"cli": "claude", "args": args, "cwd": os.getcwd(), "prompt": prompt,
                             "env_keys": sorted(k for k in os.environ if k.endswith("_API_KEY"))})
                 + "\n")
if os.environ.get("FAKE_CLI_FAIL"):
    sys.stderr.write("Not logged in. Run claude to sign in.\n")
    sys.exit(1)
system = args[args.index("--system-prompt") + 1]
role = system.rsplit("Your role in this flow:", 1)[-1].strip()[:40]
options = [l for l in prompt.splitlines() if l.startswith("Options:")]
vote = options[0].split(":", 1)[1].split("|")[0].strip() if options else None
text = f"As {role}: run a two-week pilot first.\nRECOMMENDATION: Pilot first\nCONFIDENCE: 0.8\nSCORE: 0.8"
if vote:
    text += f"\nVOTE: {vote}"
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": text,
                  "total_cost_usd": 0.0123,
                  "usage": {"input_tokens": 100, "cache_read_input_tokens": 20,
                            "output_tokens": 50}}))
'''

FAKE_CODEX = r'''
import json, os, sys
log = os.environ["FAKE_CLI_LOG"]
prompt = sys.stdin.read()
with open(log, "a") as handle:
    handle.write(json.dumps({"cli": "codex", "args": sys.argv[1:], "prompt": prompt}) + "\n")
events = [
    {"type": "thread.started", "thread_id": "t1"},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "i0", "type": "reasoning", "text": "thinking"}},
    {"type": "item.completed", "item": {"id": "i1", "type": "agent_message",
     "text": "Wait a quarter.\nRECOMMENDATION: Wait\nCONFIDENCE: 0.7\nSCORE: 0.6"}},
    {"type": "turn.completed", "usage": {"input_tokens": 300, "cached_input_tokens": 0,
                                          "output_tokens": 40, "reasoning_output_tokens": 10}},
]
for event in events:
    print(json.dumps(event))
'''


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CRITIQUE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    isolate_accounts(monkeypatch)
    monkeypatch.setenv("FAKE_CLI_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr(keys_module, "LOADED_FROM_FILES", set())
    return tmp_path


@pytest.fixture
def claude_bin(tmp_path, monkeypatch):
    path = _script(tmp_path / "claude", FAKE_CLAUDE)
    monkeypatch.setenv("CRITIQUE_CLAUDE_BIN", str(path))
    return path


@pytest.fixture
def codex_bin(tmp_path, monkeypatch):
    path = _script(tmp_path / "codex", FAKE_CODEX)
    monkeypatch.setenv("CRITIQUE_CODEX_BIN", str(path))
    return path


def _calls(tmp_path):
    log = tmp_path / "calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def _cli(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_routes_follow_installed_commands_keys_and_preference(claude_bin, codex_bin, monkeypatch):
    registry = ModelRegistry.load()
    assert registry.get("sonnet").route() == "claude_code"
    assert registry.get("gpt").route() == "codex"
    assert registry.get("grok").route() is None  # no account route for xAI
    assert registry.get("claude-code").route() == "claude_code"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert registry.get("sonnet").route() == "claude_code"  # your login first by default
    monkeypatch.setenv("CRITIQUE_ROUTE", "key")
    assert registry.get("sonnet").route() == "key"
    assert registry.get("gpt").route() == "codex"  # no OpenAI key, so the login it is
    monkeypatch.setenv("CRITIQUE_ROUTE", "off")
    assert registry.get("gpt").route() is None
    assert registry.get("claude-code").route() == "claude_code"  # asked for by name

    monkeypatch.setenv("CRITIQUE_CLAUDE_BIN", "/nonexistent/claude")
    monkeypatch.setenv("CRITIQUE_ROUTE", "account")
    assert registry.get("sonnet").route() == "key"


def test_run_a_claude_only_flow_on_the_claude_code_login(env, claude_bin, capsys):
    code, out, err = _cli(capsys, "estimate", "panel-vote", "--json")
    info = json.loads(out)
    assert info["missing_keys"] == [] and set(info["routes"].values()) == {"claude_code"}
    assert info["sends_question_to"] == ["anthropic"]

    code, out, err = _cli(capsys, "run", "panel-vote", "-q", QUESTION, "--json")
    assert code == 0, err
    record = json.loads(out)
    assert record["recommendation"] == "go" and record["errors"] == 0
    assert {c["route"] for c in record["contributions"]} == {"claude_code"}
    assert record["cost_usd"] == pytest.approx(0.0123 * record["calls"])
    first = record["contributions"][0]
    assert first["input_tokens"] == 120 and first["output_tokens"] == 50

    calls = _calls(env)
    assert len(calls) == record["calls"]
    args = calls[0]["args"]
    assert args[:3] == ["-p", "--output-format", "json"]
    assert args[args.index("--tools") + 1] == ""
    assert "--no-session-persistence" in args and "--strict-mcp-config" in args
    assert args[args.index("--model") + 1].startswith("claude-")
    assert calls[0]["prompt"].startswith("Question: " + QUESTION)  # prompt goes on stdin
    assert Path(calls[0]["cwd"]).name.startswith("critique-call-")  # empty scratch folder
    assert QUESTION not in " ".join(args)


def test_claude_code_alias_uses_the_account_default_model(env, claude_bin, capsys):
    code, out, err = _cli(capsys, "run", "design-debate", "-q", QUESTION, "--model",
                          "claude-code", "--json")
    assert code == 0, err
    assert all("--model" not in call["args"] for call in _calls(env))


def test_openai_agents_on_the_codex_login(env, codex_bin, tmp_path, capsys):
    flow = tmp_path / "gpt-pair.yaml"
    flow.write_text("id: gpt-pair\nagents:\n  a: {model: gpt, role: Optimist.}\n"
                    "  b: {model: gpt, role: Skeptic.}\nsteps: [{parallel: [a, b]}]\n")
    code, out, err = _cli(capsys, "run", str(flow), "-q", QUESTION, "--json")
    assert code == 0, err
    record = json.loads(out)
    assert record["recommendation"] == "Wait"
    contribution = record["contributions"][0]
    assert contribution["route"] == "codex"
    assert contribution["input_tokens"] == 300 and contribution["output_tokens"] == 50
    call = _calls(env)[0]
    assert call["args"][0] == "exec" and call["args"][-1] == "-"
    assert ["--sandbox", "read-only"] == call["args"][2:4]
    assert "--ephemeral" in call["args"]
    assert "Your role in this flow: Optimist." in call["prompt"] or "Skeptic" in call["prompt"]


def test_a_failing_login_is_recorded_not_fatal(env, claude_bin, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_CLI_FAIL", "1")
    code, out, err = _cli(capsys, "run", "expert-panel-synthesis", "-q", QUESTION, "--json")
    record = json.loads(out)
    assert record["errors"] == record["calls"] > 0
    assert "Not logged in" in record["contributions"][0]["error"]


def test_keys_from_a_dev_keys_folder(env, claude_bin, monkeypatch, capsys):
    folder = env / "dev-keys"
    folder.mkdir()
    (folder / "OPENAI_API_KEY").write_text("sk-openai-test\n")
    (folder / "providers.env").write_text(
        'export GOOGLE_API_KEY="g-test"  # gemini\nPATH=/evil\nXAI_API_KEY=\n'
    )
    (folder / "ANTHROPIC_API_KEY.txt").write_text("sk-ant-test")
    monkeypatch.setenv("CRITIQUE_KEYS", str(folder))
    monkeypatch.setenv("GOOGLE_API_KEY", "already-set")

    code, out, err = _cli(capsys, "doctor", "--json")
    report = json.loads(out)
    assert "sk-openai-test" not in out and "sk-ant-test" not in out
    loaded = report["keys_files"][0]
    assert loaded["source"] == str(folder)
    assert loaded["loaded"] == ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]
    assert os.environ["OPENAI_API_KEY"] == "sk-openai-test"
    assert os.environ["GOOGLE_API_KEY"] == "already-set"
    assert os.environ["PATH"] != "/evil"
    models = {m["alias"]: m for m in report["models"]}
    assert models["gpt"]["route"] == "key" and models["sonnet"]["route"] == "claude_code"

    # The key loaded from the file is kept away from claude, so it uses your login.
    code, out, err = _cli(capsys, "run", "expert-panel-synthesis", "-q", QUESTION, "--json")
    assert code == 0, err
    assert all("ANTHROPIC_API_KEY" not in call["env_keys"] for call in _calls(env))


def test_keys_file_formats_and_off_switch(tmp_path, monkeypatch):
    assert parse_env_text("# c\nA_API_KEY='x y'\nexport B_API_KEY=z # note\nbad line\n") == {
        "A_API_KEY": "x y", "B_API_KEY": "z"}
    env_file = tmp_path / "keys.env"
    env_file.write_text("ANTHROPIC_API_KEY=a\nCUSTOM_TOKEN=t\nOTHER=o\n")
    environ = {}
    report = load_keys(["CUSTOM_TOKEN"], locations=[env_file, tmp_path / "missing"],
                       environ=environ)
    assert environ == {"ANTHROPIC_API_KEY": "a", "CUSTOM_TOKEN": "t"}
    assert report == [{"source": str(env_file), "loaded": ["ANTHROPIC_API_KEY", "CUSTOM_TOKEN"]}]

    monkeypatch.setenv("CRITIQUE_KEYS", "off")
    assert keys_module.default_locations() == []
    monkeypatch.setenv("CRITIQUE_KEYS", str(env_file))
    locations = keys_module.default_locations()
    assert locations[0] == env_file and Path("/dev-keys") in locations
