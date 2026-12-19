"""Reaching models through an OpenAI-compatible gateway (Bifrost) and keys from commands."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from llm_critique.framework import gateway as gateway_module
from llm_critique.framework.cli import main
from llm_critique.framework.gateway import Gateway, GatewayError, run_key_command
from llm_critique.framework.keys import get_key, key_present
from llm_critique.framework.models import ModelRegistry

from .helpers import isolate_accounts

QUESTION = "Should we move the nightly batch jobs to the new scheduler now or wait?"


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("CRITIQUE_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY",
                "CRITIQUE_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    isolate_accounts(monkeypatch)
    return home


class FakeBifrost:
    """A local OpenAI-compatible endpoint that records each request."""

    def __init__(self):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})
                if self.headers.get("x-bf-vk") != "vk-test" and \
                        self.headers.get("Authorization") != "Bearer vk-test":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b'{"error": "virtual key required"}')
                    return
                role = body["messages"][0]["content"].rsplit("Your role in this flow:", 1)[-1]
                text = (f"As {role.strip()[:30]}: pilot first.\nRECOMMENDATION: Pilot first\n"
                        "CONFIDENCE: 0.8\nSCORE: 0.8")
                options = [l for l in body["messages"][1]["content"].splitlines()
                           if l.startswith("Options:")]
                if options:
                    text += "\nVOTE: " + options[0].split(":", 1)[1].split("|")[0].strip()
                payload = {"choices": [{"message": {"role": "assistant", "content": text}}],
                           "usage": {"prompt_tokens": 120, "completion_tokens": 30}}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def bifrost():
    server = FakeBifrost()
    yield server
    server.close()


def _write_gateway(home: Path, url: str, **extra) -> None:
    lines = ["name: bifrost", f"url: {url}"] + [f"{k}: {v}" for k, v in extra.items()]
    (home / "gateway.yaml").write_text("\n".join(lines) + "\n")
    gateway_module.reset()


def _cli(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_gateway_names_models_the_bifrost_way():
    registry = ModelRegistry.load()
    gw = Gateway(url="https://bifrost.example/v1/", models={"grok": "", "opus": "bedrock/opus"},
                 prefixes={"google": "vertex"})
    assert gw.url == "https://bifrost.example/v1"
    assert gw.model_id(registry.get("sonnet")) == "anthropic/claude-sonnet-5-5"
    assert gw.model_id(registry.get("gpt")) == "openai/gpt-5.4"
    assert gw.model_id(registry.get("gemini-flash")).startswith("vertex/")
    assert gw.model_id(registry.get("opus")) == "bedrock/opus"
    assert gw.model_id(registry.get("grok")) is None
    assert gw.model_id(registry.get("fake")) is None
    assert gw.model_id(registry.get("claude-code")) is None
    with pytest.raises(ValueError):
        Gateway(url="bifrost.example")
    assert gw.request_headers("k") == ("k", {})
    assert Gateway(url="http://x", header="x-bf-vk").request_headers("k") == ("unused",
                                                                              {"x-bf-vk": "k"})


def test_routes_with_a_gateway(env, monkeypatch, tmp_path):
    registry = ModelRegistry.load()
    assert registry.get("sonnet").route() is None
    _write_gateway(env, "https://bifrost.example/v1")
    assert registry.get("sonnet").route() is None  # no key for the gateway yet
    monkeypatch.setenv("CRITIQUE_GATEWAY_KEY", "vk-test")
    assert registry.get("sonnet").route() is None  # off until you choose it
    assert registry.get("grok").route() is None
    claude = tmp_path / "claude"
    claude.write_text("#!/bin/sh\n")
    claude.chmod(0o755)
    monkeypatch.setenv("CRITIQUE_CLAUDE_BIN", str(claude))
    assert registry.get("sonnet").route() == "claude_code"  # your login comes first
    monkeypatch.setenv("CRITIQUE_ROUTE", "gateway")
    assert registry.get("sonnet").route() == "gateway"
    assert registry.get("fake").route() == "fake"
    monkeypatch.delenv("CRITIQUE_ROUTE")
    _write_gateway(env, "https://bifrost.example/v1", prefer="true")
    assert registry.get("sonnet").route() == "gateway"


def test_key_commands_for_vault_keys(env, tmp_path, monkeypatch):
    script = tmp_path / "vault"
    count = tmp_path / "count"
    script.write_text(f"#!{sys.executable}\nimport pathlib\np = pathlib.Path({str(count)!r})\n"
                      "p.write_text(str(int(p.read_text() or 0) + 1) if p.exists() else '1')\n"
                      "print('sk-from-vault')\n")
    script.chmod(0o755)
    (env / "key-commands.yaml").write_text(
        f"ANTHROPIC_API_KEY: {script} kv get -field=key secret/llm\nPATH: /evil\n")
    assert key_present("ANTHROPIC_API_KEY") and not key_present("OPENAI_API_KEY")
    assert not count.exists()  # nothing runs until a call needs the key
    monkeypatch.setenv("CRITIQUE_ROUTE", "key")
    assert ModelRegistry.load().get("sonnet").route() == "key"
    assert get_key("ANTHROPIC_API_KEY") == "sk-from-vault"
    assert get_key("ANTHROPIC_API_KEY") == "sk-from-vault"
    assert count.read_text() == "1"
    from llm_critique.framework import keys as keys_module
    assert "ANTHROPIC_API_KEY" in keys_module.LOADED_FROM_FILES  # kept away from claude
    assert get_key("PATH") != "/evil"

    bad = tmp_path / "bad"
    bad.write_text(f"#!{sys.executable}\nimport sys\nprint('secret-ish')\nsys.exit(2)\n")
    bad.chmod(0o755)
    with pytest.raises(GatewayError) as err:
        run_key_command(str(bad), "the test key")
    assert "exited with 2" in str(err.value) and "secret-ish" not in str(err.value)


def test_a_flow_runs_through_the_gateway(env, bifrost, capsys, monkeypatch, tmp_path):
    key_script = tmp_path / "op"
    key_script.write_text(f"#!{sys.executable}\nprint('vk-test')\n")
    key_script.chmod(0o755)
    _write_gateway(env, bifrost.url, header="x-bf-vk", key_env="", key_cmd=str(key_script))

    code, out, err = _cli(capsys, "gateway", "--json")
    info = json.loads(out)
    assert info["key_ready"] and info["serves"]["sonnet"] == "anthropic/claude-sonnet-5-5"
    assert "vk-test" not in out

    code, out, err = _cli(capsys, "--route", "gateway", "estimate", "expert-panel-synthesis",
                          "--json")
    estimate = json.loads(out)
    assert set(estimate["routes"].values()) == {"gateway"}
    assert estimate["sends_question_to"] == ["gateway:" + bifrost.url.split("/")[2]]

    code, out, err = _cli(capsys, "--route", "gateway", "run", "expert-panel-synthesis",
                          "-q", QUESTION, "--json")
    assert code == 0, err
    record = json.loads(out)
    assert record["recommendation"] == "Pilot first"
    assert all(not c.get("error") for c in record["contributions"])
    assert bifrost.requests and all(r["path"] == "/v1/chat/completions" for r in bifrost.requests)
    assert {r["headers"]["x-bf-vk"] for r in bifrost.requests} == {"vk-test"}
    assert all("/" in r["body"]["model"] for r in bifrost.requests)
    assert "vk-test" not in out

    code, out, err = _cli(capsys, "gateway", "--test", "haiku")
    assert code == 0, err
    assert "anthropic/claude-haiku-5-5 answered" in out


def test_gateway_errors_are_clear(env, bifrost, capsys, monkeypatch):
    _write_gateway(env, bifrost.url)
    monkeypatch.setenv("CRITIQUE_GATEWAY_KEY", "wrong")
    code, out, err = _cli(capsys, "gateway", "--test", "haiku")
    assert code == 4 and "HTTP 401" in err and "wrong" not in err
    (env / "gateway.yaml").write_text("url: not-a-url\n")
    gateway_module.reset()
    code, out, err = _cli(capsys, "gateway")
    assert code == 2 and "http" in err
    code, out, err = _cli(capsys, "doctor", "--json")
    assert "error" in json.loads(out)["gateway"]


def test_gateway_init_writes_a_starter(env, capsys):
    code, out, err = _cli(capsys, "gateway", "--init", "--url", "https://bifrost.corp/v1")
    assert code == 0 and (env / "gateway.yaml").exists()
    text = (env / "gateway.yaml").read_text()
    assert "key_cmd" in text and "https://bifrost.corp/v1" in text
    assert gateway_module.load().url == "https://bifrost.corp/v1"
    code, out, err = _cli(capsys, "gateway", "--init", "--url", "https://x/v1")
    assert code == 2 and "already exists" in err
