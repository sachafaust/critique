"""Provider adapters. Each turns (system prompt, user prompt) into text plus token counts.

SDK imports are lazy, so the framework and its tests run without any provider SDK installed.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from typing import Dict, Optional, Protocol

from pydantic import BaseModel

from .models import ModelSpec


class Completion(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int


class ProviderError(RuntimeError):
    pass


class Provider(Protocol):
    async def complete(
        self,
        model: ModelSpec,
        system: str,
        prompt: str,
        temperature: Optional[float],
        max_tokens: int,
    ) -> Completion:
        ...


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _require_key(model: ModelSpec) -> str:
    key = os.getenv(model.api_key_env or "")
    if not key:
        raise ProviderError(
            f"Model '{model.alias}' needs the environment variable {model.api_key_env}."
        )
    return key


class AnthropicProvider:
    async def complete(self, model, system, prompt, temperature, max_tokens):
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ProviderError("Install the 'anthropic' package to use Anthropic models") from exc
        client = AsyncAnthropic(api_key=_require_key(model))
        kwargs = {
            "model": model.api_id,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None and model.supports_temperature:
            kwargs["temperature"] = temperature
        response = await client.messages.create(**kwargs)
        text = "\n".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        return Completion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


class OpenAIProvider:
    """OpenAI chat completions; also serves OpenAI-compatible APIs such as xAI via base_url."""

    async def complete(self, model, system, prompt, temperature, max_tokens):
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ProviderError("Install the 'openai' package to use OpenAI models") from exc
        client = AsyncOpenAI(api_key=_require_key(model), base_url=model.base_url)
        kwargs = {
            "model": model.api_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        if model.provider == "openai":
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None and model.supports_temperature:
            kwargs["temperature"] = temperature
        response = await client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content or ""
        usage = response.usage
        return Completion(
            text=text,
            input_tokens=getattr(usage, "prompt_tokens", None) or _estimate_tokens(prompt),
            output_tokens=getattr(usage, "completion_tokens", None) or _estimate_tokens(text),
        )


class GoogleProvider:
    async def complete(self, model, system, prompt, temperature, max_tokens):
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ProviderError(
                "Install the 'google-generativeai' package to use Google models"
            ) from exc
        genai.configure(api_key=_require_key(model))
        client = genai.GenerativeModel(model.api_id, system_instruction=system)
        config: Dict[str, object] = {"max_output_tokens": max_tokens}
        if temperature is not None and model.supports_temperature:
            config["temperature"] = temperature
        response = await client.generate_content_async(prompt, generation_config=config)
        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        return Completion(
            text=text,
            input_tokens=getattr(usage, "prompt_token_count", None) or _estimate_tokens(prompt),
            output_tokens=getattr(usage, "candidates_token_count", None)
            or _estimate_tokens(text),
        )


class FakeProvider:
    """Deterministic offline model.

    It answers with the same structured lines a real agent is asked for, so every primitive,
    the budget guard, the UI and the tests can run without network access or API keys.
    Confidence rises with the iteration number so loops converge.
    """

    POSITIONS = ("Proceed", "Proceed with conditions", "Do not proceed yet")
    REASONS = (
        "The upside is real, but it depends on assumptions nobody has tested yet.",
        "The cost of waiting is lower than the cost of a wrong call here.",
        "Two of the risks raised so far can be reduced with a small pilot.",
        "The strongest counter-argument is about timing, not direction.",
        "What would change my mind: evidence that the main constraint is not binding.",
        "The team can absorb this if scope is cut to the core case.",
    )

    def __init__(self, latency: float = 0.0) -> None:
        # Seconds of simulated thinking per call (varies per call), so rehearsals in the
        # UI animate like a real run. Zero by default: tests and the CLI stay instant.
        self.latency = max(0.0, float(latency))

    async def complete(self, model, system, prompt, temperature, max_tokens):
        digest = int(hashlib.sha256((system + "|" + prompt[:200]).encode()).hexdigest(), 16)
        if self.latency:
            await asyncio.sleep(self.latency * (0.5 + (digest % 11) / 10))
        identity = int(hashlib.sha256(system.encode()).hexdigest(), 16)
        iteration_match = re.search(r"^Iteration:\s*(\d+)", prompt, re.MULTILINE)
        iteration = int(iteration_match.group(1)) if iteration_match else 1
        jitter = (digest % 7) / 100
        confidence = min(0.95, 0.55 + 0.15 * (iteration - 1) + jitter)
        score = min(0.95, 0.6 + 0.12 * (iteration - 1) + jitter)

        options_match = re.search(r"^Options:\s*(.+)$", prompt, re.MULTILINE)
        options = (
            [opt.strip() for opt in options_match.group(1).split("|") if opt.strip()]
            if options_match
            else []
        )
        role_match = re.search(r"^Your role in this flow:\s*(.+)$", system, re.MULTILINE)
        role = role_match.group(1).strip() if role_match else "analyst"
        question_match = re.search(r"^Question:\s*(.+)$", prompt, re.MULTILINE)
        question = question_match.group(1).strip()[:80] if question_match else "the question"

        position = options[identity % len(options)] if options else self.POSITIONS[
            identity % len(self.POSITIONS)
        ]
        lines = [
            f"(offline fake model) As the {role}, I reviewed: {question}",
            f"Iteration {iteration}: my position is '{position}'.",
            "",
            f"- {self.REASONS[digest % len(self.REASONS)]}",
            f"- {self.REASONS[(digest // 7) % len(self.REASONS)]}",
            "",
            f"RECOMMENDATION: {position}",
            f"CONFIDENCE: {confidence:.2f}",
            f"SCORE: {score:.2f}",
        ]
        if options:
            lines.append(f"VOTE: {position}")
        text = "\n".join(lines)
        return Completion(
            text=text,
            input_tokens=_estimate_tokens(system + prompt),
            output_tokens=_estimate_tokens(text),
        )


_PROVIDER_CLASSES = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "openai_compatible": OpenAIProvider,
    "google": GoogleProvider,
    "fake": FakeProvider,
}


def default_providers() -> Dict[str, Provider]:
    return {name: cls() for name, cls in _PROVIDER_CLASSES.items()}
