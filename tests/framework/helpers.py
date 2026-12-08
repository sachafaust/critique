"""Shared helpers for the decision flow framework tests. Everything runs offline."""

from __future__ import annotations

from typing import Callable, Dict, List

from llm_critique.framework.models import ModelRegistry, ModelSpec
from llm_critique.framework.personas import PersonaLibrary
from llm_critique.framework.providers import Completion, FakeProvider, ProviderError
from llm_critique.framework.spec import validate_flow


def registry() -> ModelRegistry:
    """The built-in registry plus a priced offline model for budget tests."""
    models = ModelRegistry.load().all()
    models.append(
        ModelSpec(
            alias="paid-fake",
            provider="fake",
            api_id="paid-fake",
            input_per_mtok=1000.0,
            output_per_mtok=1000.0,
        )
    )
    return ModelRegistry(models)


PERSONAS = PersonaLibrary()


def load(raw: Dict, reg: ModelRegistry = None):
    report = validate_flow(raw, reg or registry(), PERSONAS)
    assert report.ok, report.errors
    return report.flow


class ScriptedProvider:
    """Answers from a function of (system, prompt) so tests can steer each agent."""

    def __init__(self, answer: Callable[[str, str], str]):
        self.answer = answer
        self.calls: List[Dict[str, str]] = []

    async def complete(self, model, system, prompt, temperature, max_tokens):
        self.calls.append({"model": model.alias, "system": system, "prompt": prompt})
        text = self.answer(system, prompt)
        if isinstance(text, Exception):
            raise text
        return Completion(text=text, input_tokens=100, output_tokens=50)


def answer(recommendation: str, confidence: float, vote: str = None) -> str:
    lines = ["Some reasoning.", f"RECOMMENDATION: {recommendation}", f"CONFIDENCE: {confidence}"]
    if vote:
        lines.append(f"VOTE: {vote}")
    return "\n".join(lines)


def by_role(mapping: Dict[str, str]) -> Callable[[str, str], str]:
    """Pick an answer by the agent's role line in the system prompt."""

    def pick(system: str, prompt: str):
        for role, text in mapping.items():
            if f"Your role in this flow: {role}" in system:
                return text
        return answer("Unknown", 0.1)

    return pick


def providers(fake=None) -> Dict[str, object]:
    return {"fake": fake or FakeProvider()}


__all__ = ["ProviderError"]


def isolate_accounts(monkeypatch):
    """Keep the machine's claude/codex commands and keys files out of a test."""
    monkeypatch.setenv("CRITIQUE_CLAUDE_BIN", "/nonexistent/claude")
    monkeypatch.setenv("CRITIQUE_CODEX_BIN", "/nonexistent/codex")
    monkeypatch.setenv("CRITIQUE_KEYS", "off")
    monkeypatch.delenv("CRITIQUE_ROUTE", raising=False)
