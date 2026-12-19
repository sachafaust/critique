"""Model registry: one place that lists models, their providers and their prices."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field

DEFAULT_MODELS_FILE = Path(__file__).parent / "models.yaml"

PROVIDERS = (
    "anthropic", "openai", "openai_compatible", "google", "fake", "host", "claude_code", "codex",
)

# Providers that can also run through a command-line tool you're signed in to, so a call goes on
# your Claude or ChatGPT account instead of an API key: anthropic -> `claude -p`,
# openai -> `codex exec`.
ACCOUNT_CLIS = {"anthropic": "claude", "claude_code": "claude", "openai": "codex", "codex": "codex"}
ROUTE_LABELS = {
    "key": "API key",
    "claude_code": "your Claude Code login",
    "codex": "your Codex login",
    "fake": "offline fake model",
    "host": "the assistant running the skill",
    "gateway": "your gateway",
}


def cli_path(name: str) -> Optional[str]:
    """Path of the `claude` or `codex` command, or None. CRITIQUE_CLAUDE_BIN / _CODEX_BIN override."""
    override = os.getenv(f"CRITIQUE_{name.upper()}_BIN")
    if override:
        return override if os.path.exists(override) else None
    return shutil.which(name)


ROUTES = ("account", "key", "gateway", "off")


def route_preference() -> str:
    """CRITIQUE_ROUTE: account (default: your logins first, then keys), key (keys first), gateway
    (everything through the gateway in HOME/gateway.yaml; never used unless chosen), or off.

    With no CRITIQUE_ROUTE, a gateway file that says `prefer: true` makes gateway the default.
    """
    value = (os.getenv("CRITIQUE_ROUTE") or "").strip().lower()
    if value in ROUTES:
        return value
    from .gateway import active

    gateway = active()
    return "gateway" if gateway is not None and gateway.prefer else "account"


def route_label(route: Optional[str]) -> Optional[str]:
    """Words for a route, naming the gateway when there is one."""
    if route == "gateway":
        from .gateway import active

        gateway = active()
        if gateway is not None:
            return f"{gateway.label()} ({gateway.host()})"
    return ROUTE_LABELS.get(route or "")


class ModelSpec(BaseModel):
    """One model the framework can call."""

    alias: str
    provider: str
    api_id: str
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    input_per_mtok: Optional[float] = None
    output_per_mtok: Optional[float] = None
    supports_temperature: bool = True
    max_output_tokens: int = 4096
    description: str = ""

    def route(self) -> Optional[str]:
        """How a call to this model would go: key, claude_code, codex, gateway, fake, host, or None.

        Claude models can run through `claude -p` and OpenAI models through `codex exec` when
        those commands are installed, so you can use your own account without an API key. With a
        gateway configured (HOME/gateway.yaml or CRITIQUE_GATEWAY_URL), models go through it
        only when you choose it: CRITIQUE_ROUTE=gateway, --route gateway, or prefer: true.
        """
        from .gateway import active
        from .keys import key_present

        if self.provider in ("fake", "host"):
            return self.provider
        preference = route_preference()
        gateway = active()
        via_gateway = (
            "gateway"
            if gateway is not None and gateway.has_key() and gateway.model_id(self)
            else None
        )
        if preference == "gateway":
            return via_gateway
        if self.provider in ("claude_code", "codex"):
            return self.provider if cli_path(ACCOUNT_CLIS[self.provider]) else None
        has_key = key_present(self.api_key_env)
        cli = ACCOUNT_CLIS.get(self.provider)
        account = None
        if cli and preference != "off" and cli_path(cli):
            account = "claude_code" if cli == "claude" else "codex"
        if preference == "key":
            return "key" if has_key else account
        return account or ("key" if has_key else None)

    def is_available(self) -> bool:
        """True when the model can be called by some route."""
        return self.route() is not None

    def cost(self, input_tokens: int, output_tokens: int) -> Optional[float]:
        """USD cost of one call, or None when a needed price is unknown."""
        if self.input_per_mtok is None or self.output_per_mtok is None:
            return None
        return (
            input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok
        ) / 1_000_000


class ModelRegistry:
    """Loads models.yaml and answers lookups by alias."""

    def __init__(self, models: List[ModelSpec]):
        self._models: Dict[str, ModelSpec] = {}
        for model in models:
            if model.provider not in PROVIDERS:
                raise ValueError(
                    f"Model '{model.alias}' has unknown provider '{model.provider}'. "
                    f"Known providers: {', '.join(PROVIDERS)}"
                )
            if model.alias in self._models:
                raise ValueError(f"Duplicate model alias '{model.alias}'")
            self._models[model.alias] = model

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "ModelRegistry":
        file_path = Path(path) if path else DEFAULT_MODELS_FILE
        with open(file_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls([ModelSpec(**entry) for entry in data.get("models", [])])

    def get(self, alias: str) -> ModelSpec:
        if alias not in self._models:
            raise KeyError(f"Unknown model '{alias}'. Known models: {', '.join(self.aliases())}")
        return self._models[alias]

    def has(self, alias: str) -> bool:
        return alias in self._models

    def aliases(self) -> List[str]:
        return list(self._models)

    def all(self) -> List[ModelSpec]:
        return list(self._models.values())
