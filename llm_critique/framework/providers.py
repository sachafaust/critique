"""Provider adapters. Each turns (system prompt, user prompt) into text plus token counts.

SDK imports are lazy, so the framework and its tests run without any provider SDK installed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Protocol

from pydantic import BaseModel

from .models import ModelSpec, cli_path

# The start of the frame contract (prompts.FRAME_CONTRACT): the fake model writes a frame
# only when the agent was asked for one, not when a frame merely shows up in its context.
FRAME_ASK = "EIGENQUESTION: <pole A> vs <pole B>"


class Completion(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    # Cost reported by the provider itself, used instead of the registry price when set.
    cost_usd: Optional[float] = None
    # How the call went: key, claude_code, codex, fake or host.
    route: Optional[str] = None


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
    from .gateway import GatewayError
    from .keys import get_key

    try:
        key = get_key(model.api_key_env)
    except GatewayError as exc:
        raise ProviderError(str(exc)) from exc
    if not key:
        raise ProviderError(
            f"Model '{model.alias}' needs the environment variable {model.api_key_env}"
            + (" (or the claude command, signed in)" if model.provider == "anthropic" else "")
            + (" (or the codex command, signed in)" if model.provider == "openai" else "")
            + "."
        )
    return key


class AnthropicProvider:
    async def complete(self, model, system, prompt, temperature, max_tokens):
        if model.route() == "claude_code":
            return await ClaudeCodeProvider().complete(
                model, system, prompt, temperature, max_tokens
            )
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
        if model.provider == "openai" and model.route() == "codex":
            return await CodexProvider().complete(model, system, prompt, temperature, max_tokens)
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


class GatewayProvider:
    """Any model, through an OpenAI-compatible gateway such as Bifrost (HOME/gateway.yaml).

    Uses only the standard library, so a gateway needs no provider SDK installed.
    """

    async def complete(self, model, system, prompt, temperature, max_tokens):
        from .gateway import GatewayError, load

        try:
            gateway = load()
            if gateway is None:
                raise GatewayError("No gateway is configured (see `critique-flow gateway --init`)")
            model_id = gateway.model_id(model)
            if not model_id:
                raise GatewayError(f"{gateway.label()} doesn't serve '{model.alias}' "
                                   "(set it under models: in gateway.yaml)")
            api_key, extra = gateway.request_headers(gateway.key())
        except GatewayError as exc:
            raise ProviderError(str(exc)) from exc
        body = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
        }
        if temperature is not None and model.supports_temperature:
            body["temperature"] = temperature
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}",
                   **extra}
        data = await asyncio.to_thread(_post_json, gateway.url + "/chat/completions", body,
                                       headers, f"{gateway.label()} ({gateway.host()})", model_id)
        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"{gateway.label()} sent an answer without choices for "
                                f"{model_id}") from exc
        if isinstance(text, list):  # some gateways return content parts
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            input_tokens=usage.get("prompt_tokens") or _estimate_tokens(prompt),
            output_tokens=usage.get("completion_tokens") or _estimate_tokens(text),
        )


GATEWAY_TIMEOUT_S = float(os.getenv("CRITIQUE_GATEWAY_TIMEOUT", "600"))


def _post_json(url: str, body: Dict, headers: Dict[str, str], who: str, model_id: str) -> Dict:
    import json as _json
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, data=_json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=GATEWAY_TIMEOUT_S) as response:
            return _json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300] if exc.fp else ""
        raise ProviderError(f"{who} refused {model_id}: HTTP {exc.code} {detail}".strip()) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ProviderError(f"Couldn't reach {who} for {model_id}: {exc}") from exc


def provider_for(model: ModelSpec, providers: Dict[str, "Provider"]) -> "Provider":
    """The provider that makes this call: the gateway when the model routes there."""
    if model.provider not in ("fake", "host") and model.route() == "gateway":
        return providers.get("gateway") or GatewayProvider()
    return providers[model.provider]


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

    # Offline decision frames, so rehearsals of eigenquestion flows draw a real 2x2.
    # (pole A, pole B, x axis, y axis, quadrants tl tr bl br, where things stand)
    FRAMES = (
        ("Consistency", "Comprehensiveness", ("Uneven", "Consistent"), ("Narrow", "Comprehensive"),
         ("Sprawling catalogue", "Trusted reference", "Side project", "Sharp niche"), "top left"),
        ("Speed of learning", "Polish of the first release", ("Slow to learn", "Fast to learn"),
         ("Rough", "Polished"), ("Polished guess", "Rare unicorn", "Stalled", "Fast learner"),
         "top left"),
        ("Commit", "Adapt", ("Hedged", "Committed"), ("Fixed plan", "Adaptive"),
         ("Drifting", "Committed explorer", "Stuck", "Locked in"), "bottom left"),
        ("Coherence", "Creative freedom", ("Fragmented", "Coherent"), ("Directed", "Free"),
         ("Many voices", "Studio", "Bureaucracy", "Single vision"), "top left"),
    )
    GATES = ("orthogonal", "real tradeoff", "not degenerate", "cascade", "outward-facing",
             "forcing function", "same decision", "cause not effect")

    def _frame(self, prompt: str, identity: int, digest: int, iteration: int,
               role: str) -> Dict[str, Any]:
        # Agree with the frame most of the earlier answers in context used, if any.
        seen = re.findall(r"^EIGENQUESTION:\s*([^<\n]+?)\s*$", prompt, re.MULTILINE)
        index = identity % len(self.FRAMES)
        counts = [sum(1 for q in seen if q.startswith(f[0] + " vs")) for f in self.FRAMES]
        if max(counts):
            index = counts.index(max(counts))
        a, b, x_axis, y_axis, quads, current = self.FRAMES[index]
        kind = ("prioritize", "sequence", "forced pick")[(identity // 5) % 3]
        proposal = {
            "prioritize": f"Lead with {a}, with a guardrail so {b} doesn't slip below today's level",
            "sequence": f"{a} first for two quarters, then shift toward {b}",
            "forced pick": f"Pick {a} now and revisit in 90 days with real usage data",
        }[kind]
        row = current.split()[0]
        target = {"prioritize": f"{row} right", "sequence": "top right",
                  "forced pick": "bottom right"}[kind]
        # Gatekeepers report tests; the first round of a loop fails one, later rounds pass.
        in_loop = re.search(r"^Iteration:", prompt, re.MULTILINE) is not None
        failing = {self.GATES[digest % len(self.GATES)]} if in_loop and iteration == 1 else set()
        gates = ", ".join(f"{g} {'fail' if g in failing else 'pass'}" for g in self.GATES)
        lines = [
            f"EIGENQUESTION: {a} vs {b}",
            f"AXIS_X: {x_axis[0]} | {x_axis[1]}",
            f"AXIS_Y: {y_axis[0]} | {y_axis[1]}",
            "QUADRANTS: " + " | ".join(quads),
            f"CURRENT: {current}",
            f"TARGET: {target}",
            f"RESOLUTION: {kind}: {proposal}",
            "CASCADE: what to fund first; what to stop doing; who owns the follow-up calls",
        ]
        if "check scope" in role:
            lines.append("SCOPE: in: no hard deadline, several owners, hard to reverse")
        if "gatekeeper" in role:
            lines.append(f"GATES: {gates}")
        return {"question": f"{a} vs {b}", "lines": lines,
                "recommendation": proposal}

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
        if FRAME_ASK in prompt:
            frame = self._frame(prompt, identity, digest, iteration, role.lower())
            position = frame["recommendation"]
            lines[1] = f"Iteration {iteration}: the question underneath is {frame['question']}."
            lines[6] = f"RECOMMENDATION: {position}"
            lines[6:6] = frame["lines"] + [""]
        if "DELEGATION: <decide" in prompt:
            level = ("decide", "propose", "escalate")[digest % 3]
            lines.append(f"DELEGATION: {level}: the fake model picked this level to show the field")
        if "RANKING:" in prompt:
            # Peer review: rank the anonymous responses in an order that varies by reviewer.
            letters = sorted(set(re.findall(r"^### Response ([A-Z])$", prompt, re.MULTILINE)))
            if letters:
                shift = identity % len(letters)
                order = letters[shift:] + letters[:shift]
                if (digest // 3) % 2:
                    order = order[:1] + order[1:][::-1]
                lines[3:3] = [
                    f"- Response {order[0]} is the most complete; Response {order[-1]} skips "
                    "the hardest constraint.",
                ]
                lines.append("RANKING: " + " > ".join(f"Response {x}" for x in order))
        text = "\n".join(lines)
        return Completion(
            text=text,
            input_tokens=_estimate_tokens(system + prompt),
            output_tokens=_estimate_tokens(text),
        )


# ── your own accounts, through the CLIs you're signed in to ─────────────────────

CLI_TIMEOUT_S = float(os.getenv("CRITIQUE_CLI_TIMEOUT", "600"))
ANSWER_ONLY = (
    "Answer in text only. Don't run commands, read or edit files, or browse: everything you need "
    "is in this message."
)


def _cli_env() -> Dict[str, str]:
    """The environment for claude/codex, minus keys loaded from a keys file (keep the login)."""
    from .keys import LOADED_FROM_FILES

    return {k: v for k, v in os.environ.items() if k not in LOADED_FROM_FILES}


async def _run_cli(args: List[str], stdin_text: str) -> str:
    with tempfile.TemporaryDirectory(prefix="critique-call-") as workdir:
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,  # an empty folder: no project files or instructions get pulled in
                env=_cli_env(),
            )
        except OSError as exc:
            raise ProviderError(f"Couldn't start {args[0]}: {exc}") from exc
        try:
            out, err = await asyncio.wait_for(
                process.communicate(stdin_text.encode("utf-8")), timeout=CLI_TIMEOUT_S
            )
        except asyncio.TimeoutError as exc:
            process.kill()
            await process.wait()
            raise ProviderError(f"{os.path.basename(args[0])} took longer than "
                                f"{CLI_TIMEOUT_S:.0f}s") from exc
    if process.returncode != 0:
        detail = (err.decode("utf-8", "replace").strip() or out.decode("utf-8", "replace"))[-500:]
        raise ProviderError(
            f"{os.path.basename(args[0])} exited with {process.returncode}: {detail}"
        )
    return out.decode("utf-8", "replace")


class ClaudeCodeProvider:
    """Runs a call with `claude -p` on your Claude Code login: no tools, no session saved."""

    async def complete(self, model, system, prompt, temperature, max_tokens):
        binary = cli_path("claude")
        if not binary:
            raise ProviderError("The claude command isn't installed or isn't on the PATH.")
        args = [binary, "-p", "--output-format", "json", "--system-prompt", system,
                "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--no-session-persistence"]
        if model.api_id and model.api_id != "default":
            args += ["--model", model.api_id]
        raw = await _run_cli(args, prompt)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"claude returned something that isn't JSON: {raw[:200]}") from exc
        if isinstance(data, list):  # some versions print the whole message list
            data = next((d for d in reversed(data) if d.get("type") == "result"), {})
        if data.get("is_error") or data.get("subtype", "success") != "success":
            raise ProviderError(f"claude: {str(data.get('result') or data.get('subtype'))[:300]}")
        text = data.get("result") or ""
        usage = data.get("usage") or {}
        input_tokens = sum(int(usage.get(k) or 0) for k in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        cost = data.get("total_cost_usd")
        return Completion(
            text=text,
            input_tokens=input_tokens or _estimate_tokens(system + prompt),
            output_tokens=int(usage.get("output_tokens") or 0) or _estimate_tokens(text),
            cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
            route="claude_code",
        )


class CodexProvider:
    """Runs a call with `codex exec` on your Codex login, read-only and not saved."""

    async def complete(self, model, system, prompt, temperature, max_tokens):
        binary = cli_path("codex")
        if not binary:
            raise ProviderError("The codex command isn't installed or isn't on the PATH.")
        args = [binary, "exec", "--json", "--sandbox", "read-only", "--skip-git-repo-check",
                "--ephemeral"]
        if model.api_id and model.api_id != "default":
            args += ["--model", model.api_id]
        args.append("-")  # read the prompt from stdin
        combined = f"{system}\n\n{ANSWER_ONLY}\n\n---\n\n{prompt}"
        raw = await _run_cli(args, combined)
        text, usage, error = "", {}, None
        for line in raw.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            item = event.get("item") or {}
            if kind == "item.completed" and item.get("type") == "agent_message":
                text = item.get("text") or text
            elif kind == "turn.completed":
                usage = event.get("usage") or {}
            elif kind in ("turn.failed", "error"):
                error = (event.get("error") or {}).get("message") if isinstance(
                    event.get("error"), dict) else event.get("message") or str(event)
        if error and not text:
            raise ProviderError(f"codex: {str(error)[:300]}")
        if not text:
            raise ProviderError("codex finished without an answer")
        output = int(usage.get("output_tokens") or 0) + int(usage.get("reasoning_output_tokens") or 0)
        return Completion(
            text=text,
            input_tokens=int(usage.get("input_tokens") or 0) or _estimate_tokens(combined),
            output_tokens=output or _estimate_tokens(text),
            route="codex",
        )


_PROVIDER_CLASSES = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "openai_compatible": OpenAIProvider,
    "google": GoogleProvider,
    "fake": FakeProvider,
    "claude_code": ClaudeCodeProvider,
    "codex": CodexProvider,
    "gateway": GatewayProvider,
}


def default_providers() -> Dict[str, Provider]:
    return {name: cls() for name, cls in _PROVIDER_CLASSES.items()}
