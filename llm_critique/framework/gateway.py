"""An LLM gateway (Bifrost, LiteLLM, Portkey, OpenRouter...) that every model can go through.

Many teams reach models through one OpenAI-compatible gateway instead of a key per provider. With
a gateway configured, a call to any model in the registry can go to the gateway's
/chat/completions endpoint, with the model named the gateway's way (for Bifrost,
`anthropic/claude-sonnet-5-5`, `openai/gpt-5.4`, `gemini/gemini-3-pro`) and the gateway's own key
(for Bifrost, a virtual key).

Configured by HOME/gateway.yaml (`critique-flow gateway --init` writes a starter), or by
environment variables for a quick try:

  CRITIQUE_GATEWAY_URL   the gateway's OpenAI-compatible base URL, e.g. https://bifrost.example/v1
  CRITIQUE_GATEWAY_KEY   its key (for Bifrost, a virtual key); or name another variable in the
                         file's key_env, or a command that prints it in key_cmd (a vault, 1Password)

It is off unless you choose it: CRITIQUE_ROUTE=gateway, `--route gateway`, or `prefer: true` in
the file sends every model there. Otherwise runs use your logins and API keys as before.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field, field_validator

FILE_NAME = "gateway.yaml"
HEADERS = ("authorization", "x-bf-vk", "x-api-key")
KEY_CMD_TIMEOUT_S = 30.0

# How a gateway like Bifrost names each provider's models: "<prefix>/<model id>".
DEFAULT_PREFIXES = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "gemini",
    "xai": "xai",
}


class GatewayError(RuntimeError):
    """The gateway is misconfigured, or its key can't be read."""


class Gateway(BaseModel):
    """One OpenAI-compatible gateway."""

    name: str = "gateway"
    url: str
    key_env: Optional[str] = "CRITIQUE_GATEWAY_KEY"
    key_cmd: Optional[str] = None
    header: str = "authorization"
    prefer: bool = False
    prefixes: Dict[str, str] = Field(default_factory=dict)
    models: Dict[str, Optional[str]] = Field(default_factory=dict)
    source: str = ""

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        value = (value or "").strip().rstrip("/")
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"url must be an http(s) address, got '{value}'")
        return value

    @field_validator("header")
    @classmethod
    def _header(cls, value: str) -> str:
        value = (value or "authorization").strip().lower()
        if value not in HEADERS:
            raise ValueError(f"header must be one of {', '.join(HEADERS)}")
        return value

    def host(self) -> str:
        return urlparse(self.url).netloc

    def label(self) -> str:
        return f"the {self.name} gateway" if self.name != "gateway" else "your gateway"

    def model_id(self, model: Any) -> Optional[str]:
        """The gateway's name for a registry model, or None when it doesn't serve that model."""
        if model.alias in self.models:
            return self.models[model.alias] or None
        if model.provider in ("fake", "host", "claude_code", "codex"):
            return None  # the offline model, the host, and the login-only aliases
        kind = model.provider
        if kind == "openai_compatible":
            kind = "xai" if (model.api_key_env or "").startswith("XAI") else ""
        prefix = {**DEFAULT_PREFIXES, **self.prefixes}.get(kind)
        if not prefix:
            return None
        return f"{prefix}/{model.api_id}"

    def has_key(self) -> bool:
        return bool(self.key_cmd) or bool(self.key_env and os.getenv(self.key_env))

    def key(self) -> str:
        """The gateway key: the environment first, then key_cmd (run once per process)."""
        if self.key_env and os.getenv(self.key_env):
            return os.environ[self.key_env]
        if self.key_cmd:
            return run_key_command(self.key_cmd, f"the {self.name} gateway key")
        where = f"set {self.key_env}" if self.key_env else "add key_env or key_cmd"
        raise GatewayError(f"No key for {self.label()}: {where} (see `critique-flow gateway`)")

    def request_headers(self, key: str) -> Tuple[str, Dict[str, str]]:
        """(api_key for the OpenAI client, extra headers) for this gateway's header style."""
        if self.header == "authorization":
            return key, {}
        return "unused", {self.header: key}

    def summary(self) -> Dict[str, Any]:
        """What the gateway is, without its key."""
        in_env = bool(self.key_env and os.getenv(self.key_env))
        return {
            "name": self.name, "url": self.url, "host": self.host(), "header": self.header,
            "prefer": self.prefer, "source": self.source,
            "key_from": self.key_env if in_env else ("command" if self.key_cmd else None),
            "key_ready": self.has_key(),
            "model_overrides": sorted(self.models),
        }


# ── key commands (a vault, 1Password, a keychain) ────────────────────────────────────────────

_KEY_CACHE: Dict[str, str] = {}


def run_key_command(command: str, what: str) -> str:
    """Run a command that prints a secret, once per process. The value is never printed."""
    if command in _KEY_CACHE:
        return _KEY_CACHE[command]
    try:
        args = shlex.split(command)
    except ValueError as exc:
        raise GatewayError(f"The command for {what} can't be parsed: {exc}") from exc
    if not args:
        raise GatewayError(f"The command for {what} is empty")
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=KEY_CMD_TIMEOUT_S,
                              stdin=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise GatewayError(f"The command for {what} wasn't found: {args[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GatewayError(f"The command for {what} took longer than "
                           f"{KEY_CMD_TIMEOUT_S:.0f}s ({args[0]})") from exc
    value = (done.stdout or "").strip()
    if done.returncode != 0 or not value:
        reason = f"exited with {done.returncode}" if done.returncode else "printed nothing"
        raise GatewayError(f"The command for {what} {reason} ({args[0]}); "
                           "run it yourself to see why")
    _KEY_CACHE[command] = value
    return value


# ── loading ──────────────────────────────────────────────────────────────────────────────────

_HOME: Optional[Path] = None
_CACHE: Dict[Tuple[Any, ...], Optional[Gateway]] = {}


def set_home(home: Optional[Path]) -> None:
    """The data folder the CLI or app is using (for --home)."""
    global _HOME
    _HOME = Path(home) if home else None


def _home() -> Path:
    if _HOME is not None:
        return _HOME
    from .runstore import critique_home

    return critique_home()


def path_for(home: Optional[Path] = None) -> Path:
    return (Path(home) if home else _home()) / FILE_NAME


def load(home: Optional[Path] = None) -> Optional[Gateway]:
    """The configured gateway, or None. Raises GatewayError for a broken gateway.yaml."""
    path = path_for(home)
    env_url = os.getenv("CRITIQUE_GATEWAY_URL") or ""
    try:
        stamp = path.stat().st_mtime
    except OSError:
        stamp = None
    cache_key = (str(path), stamp, env_url)
    if cache_key in _CACHE:
        return _CACHE[cache_key]
    gateway: Optional[Gateway] = None
    if stamp is not None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise GatewayError(f"{path} can't be read: {exc}") from exc
        if not isinstance(data, dict):
            raise GatewayError(f"{path} should hold a mapping (url:, key_env: ...)")
        if env_url:
            data["url"] = env_url
        try:
            gateway = Gateway(**data, source=str(path))
        except Exception as exc:  # pydantic validation
            raise GatewayError(f"{path}: {exc}") from exc
    elif env_url:
        try:
            gateway = Gateway(url=env_url, source="CRITIQUE_GATEWAY_URL")
        except Exception as exc:
            raise GatewayError(f"CRITIQUE_GATEWAY_URL: {exc}") from exc
    _CACHE.clear()
    _CACHE[cache_key] = gateway
    return gateway


def active() -> Optional[Gateway]:
    """The configured gateway, or None, ignoring a broken file (doctor reports it)."""
    try:
        return load()
    except GatewayError:
        return None


def reset() -> None:
    """Forget cached gateways and keys (tests, or after editing the file)."""
    _CACHE.clear()
    _KEY_CACHE.clear()


STARTER = """\
# Your LLM gateway. With this file, critique-flow can send any model through one
# OpenAI-compatible gateway (Bifrost, LiteLLM, Portkey, OpenRouter...) instead of a key per
# provider. `critique-flow gateway` shows what it will do; `--test haiku` makes one short call.
name: {name}
url: {url}                     # the gateway's OpenAI-compatible base URL (ends in /v1 for Bifrost)

# The gateway's key (for Bifrost, a virtual key). Either an environment variable...
key_env: CRITIQUE_GATEWAY_KEY
# ...or a command that prints it, run once per run and never shown. Examples:
# key_cmd: vault kv get -field=virtual_key secret/llm/bifrost
# key_cmd: op read op://Work/Bifrost/credential
# key_cmd: security find-generic-password -s bifrost -w

# How the key is sent: authorization (Bearer, works with Bifrost virtual keys and most
# gateways), x-bf-vk (Bifrost's own header) or x-api-key.
header: authorization

# false (the default): the gateway is only used when you ask, with --route gateway or
#   CRITIQUE_ROUTE=gateway; otherwise your Claude Code / Codex login and API keys are used.
# true: send every model through the gateway by default.
prefer: {prefer}

# How the gateway names each provider's models: "<prefix>/<model id>".
# prefixes:
#   anthropic: anthropic       # or bedrock, vertex... if that's how your gateway reaches Claude
#   openai: openai
#   google: gemini

# Exact gateway names for particular aliases (from `critique-flow list`); empty = not served.
# models:
#   sonnet: anthropic/claude-sonnet-5-5
#   grok: ""
"""


def write_starter(home: Optional[Path] = None, url: str = "https://bifrost.example.com/v1",
                  name: str = "bifrost", prefer: bool = False, force: bool = False) -> Path:
    path = path_for(home)
    if path.exists() and not force:
        raise GatewayError(f"{path} already exists; edit it, or pass --force to replace it")
    Gateway(url=url, name=name)  # validates the url
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STARTER.format(name=name, url=url, prefer=str(prefer).lower()),
                    encoding="utf-8")
    reset()
    return path


def served(gateway: Gateway, models: List[Any]) -> Dict[str, Optional[str]]:
    """alias -> the gateway's model name (None when not served)."""
    return {m.alias: gateway.model_id(m) for m in models
            if m.provider not in ("fake", "host", "claude_code", "codex")}

