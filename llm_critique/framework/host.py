"""Host mode: the agent running the skill plays every agent of a flow itself.

The engine runs the flow as usual, but the "model" behind every agent is a HostProvider that
answers from a file of answers the host agent wrote. When it reaches a call with no answer yet,
the run stops and `plan_calls` returns the calls that need answering next, with the exact system
prompt and prompt each agent would have been sent. The host answers them, appends the answers to
the file, and asks again, until nothing is pending; `record_from_answers` then builds the
decision record with the same primitives (vote tallies, loop thresholds, dissent) as a real run.

Calls are numbered in the order the engine makes them, which is fixed for a given flow, question
and set of answers, so answer N always belongs to call N.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .engine import CURRENT_CALL, AwaitingAnswers, run_flow_sync
from .models import ModelRegistry, ModelSpec
from .personas import PersonaLibrary
from .providers import Completion, _estimate_tokens
from .record import RunResult
from .spec import LoadedFlow

HOST_ALIAS = "host"
HOST_MODEL = ModelSpec(
    alias=HOST_ALIAS,
    provider="host",
    api_id="host",
    input_per_mtok=0.0,
    output_per_mtok=0.0,
    supports_temperature=False,
    description="The agent running the decision-flow skill answers every call itself",
)

HEADER = re.compile(
    r"^===\s*(call|checkpoint)\s+(\d+)(?:\s*[·:|-]\s*([A-Za-z0-9_-]+))?\s*===\s*$",
    re.IGNORECASE | re.MULTILINE,
)


class AnswerError(ValueError):
    """The answers file is malformed or doesn't match the flow."""


def parse_host_file(text: str) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, str]]:
    """Read answers and checkpoint inputs.

    Answers are JSON lines or a JSON list ({"call_index", "agent", "text"}, or
    {"checkpoint", "text"} for what the owner said at a checkpoint), or blocks headed
    `=== call N · agent ===` and `=== checkpoint N ===`.
    """
    stripped = text.strip()
    answers: Dict[int, Dict[str, Any]] = {}
    inputs: Dict[int, str] = {}
    if not stripped:
        return answers, inputs
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            items = json.loads(stripped) if stripped.startswith("[") else [
                json.loads(line) for line in stripped.splitlines() if line.strip()
            ]
        except json.JSONDecodeError as exc:
            raise AnswerError(f"answers are not valid JSON: {exc}") from exc
        for item in items:
            if isinstance(item, dict) and "checkpoint" in item and "text" in item:
                inputs[int(item["checkpoint"])] = str(item["text"])
                continue
            if not isinstance(item, dict) or "call_index" not in item or "text" not in item:
                raise AnswerError("each JSON answer needs call_index and text")
            index = int(item["call_index"])
            answers[index] = {"agent": item.get("agent"), "text": str(item["text"])}
        return answers, inputs
    matches = list(HEADER.finditer(text))
    if not matches:
        raise AnswerError("no '=== call N · agent ===' headers found in the answers")
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        kind, index = match.group(1).lower(), int(match.group(2))
        body = text[match.end():end].strip()
        if kind == "checkpoint":
            if index in inputs:
                raise AnswerError(f"checkpoint {index} is answered twice")
            inputs[index] = body
            continue
        if index in answers:
            raise AnswerError(f"call {index} is answered twice")
        answers[index] = {"agent": match.group(3), "text": body}
    return answers, inputs


def parse_answers(text: str) -> Dict[int, Dict[str, Any]]:
    """The call answers in a host file (see parse_host_file)."""
    return parse_host_file(text)[0]


def load_host_file(
    path: Optional[Union[str, Path]],
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, str]]:
    if not path:
        return {}, {}
    file_path = Path(path)
    if not file_path.exists():
        return {}, {}
    return parse_host_file(file_path.read_text(encoding="utf-8"))


def load_answers(path: Optional[Union[str, Path]]) -> Dict[int, Dict[str, Any]]:
    return load_host_file(path)[0]


class HostProvider:
    """Answers each call from the host's answers; records the ones it can't answer yet."""

    def __init__(self, answers: Dict[int, Dict[str, Any]], inputs: Optional[Dict[int, str]] = None):
        self.answers = answers
        self.inputs = inputs or {}
        self.pending_checkpoint: Optional[Dict[str, Any]] = None
        self.used_inputs: List[int] = []
        self.pending: List[Dict[str, Any]] = []
        self.used: List[int] = []
        self.mismatch: Optional[str] = None
        self.mismatch_index = 0

    async def complete(self, model, system, prompt, temperature, max_tokens):
        call = CURRENT_CALL.get()
        if call is None:  # pragma: no cover - the engine always sets it
            raise RuntimeError("host mode needs the engine's call information")
        answer = self.answers.get(call.call_index)
        if answer is None:
            self.pending.append(
                {
                    "call_index": call.call_index,
                    "agent": call.agent,
                    "persona": call.persona,
                    "role": call.role,
                    "step": call.step,
                    "primitive": call.primitive,
                    "iteration": call.iteration,
                    "instruction": call.instruction,
                    "options": call.options,
                    "context_from": call.context_from,
                    "system": system,
                    "prompt": prompt,
                }
            )
            raise AwaitingAnswers(f"call {call.call_index} ({call.agent}) has no answer yet")
        if answer.get("agent") and answer["agent"] != call.agent:
            message = (
                f"answer {call.call_index} is labelled '{answer['agent']}' but call "
                f"{call.call_index} belongs to '{call.agent}'. Answer the calls in the order "
                "the plan gives them."
            )
            if self.mismatch is None or call.call_index < self.mismatch_index:
                self.mismatch, self.mismatch_index = message, call.call_index
            raise AnswerError(message)
        self.used.append(call.call_index)
        return Completion(
            text=answer["text"],
            input_tokens=_estimate_tokens(system + prompt),
            output_tokens=_estimate_tokens(answer["text"]),
        )


    async def checkpoint(self, info: Dict[str, Any]):
        index = info["checkpoint_index"]
        if index not in self.inputs:
            self.pending_checkpoint = info
            raise AwaitingAnswers(f"checkpoint {index} has no answer from the owner yet")
        self.used_inputs.append(index)
        return self.inputs[index], "host"


def host_registry(registry: ModelRegistry) -> ModelRegistry:
    models = [m for m in registry.all() if m.alias != HOST_ALIAS]
    return ModelRegistry(models + [HOST_MODEL])


def _run(flow, question, registry, personas, answers, profile=None, inputs=None):
    provider = HostProvider(answers, inputs)
    try:
        result = run_flow_sync(
            flow, question, host_registry(registry), personas,
            providers={"host": provider}, model_override=HOST_ALIAS, concurrency=64,
            profile=profile, checkpoint_handler=provider.checkpoint,
        )
    except AwaitingAnswers:
        result = None
    if provider.mismatch:
        raise AnswerError(provider.mismatch)
    return provider, result


def plan_calls(
    flow: LoadedFlow,
    question: str,
    registry: ModelRegistry,
    personas: Optional[PersonaLibrary] = None,
    answers: Optional[Dict[int, Dict[str, Any]]] = None,
    profile: Any = None,
    inputs: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Which calls need answering next. Parallel calls come back together.

    At a checkpoint the status is "needs_input": show the owner where things stand and add what
    they say under `=== checkpoint N ===`.
    """
    answers = answers or {}
    provider, result = _run(flow, question, registry, personas or PersonaLibrary(), answers,
                            profile, inputs)
    pending = sorted(provider.pending, key=lambda item: item["call_index"])
    unused = sorted(set(answers) - set(provider.used) - {p["call_index"] for p in pending})
    profile_info = profile.summary() if profile else None
    if result is not None:
        return {"status": "complete", "flow": flow.spec.id, "answered": len(provider.used),
                "calls": [], "unused_answers": unused, "profile": profile_info}
    if provider.pending_checkpoint is not None and not pending:
        info = provider.pending_checkpoint
        return {
            "status": "needs_input",
            "flow": flow.spec.id,
            "answered": len(provider.used),
            "calls": [],
            "checkpoint": info,
            "unused_answers": unused,
            "profile": profile_info,
            "how_to_answer": (
                "Show the decision owner where things stand (the positions and the frame below) "
                "and ask the checkpoint's question. Append what they say under "
                f"'=== checkpoint {info['checkpoint_index']} ===' (write 'continue' if they have "
                "nothing to add), then ask for the plan again. Their words go to every later agent."
            ),
        }
    return {
        "status": "needs_answers",
        "flow": flow.spec.id,
        "answered": len(provider.used),
        "calls": pending,
        "unused_answers": [i for i in unused if i < (pending[0]["call_index"] if pending else 0)],
        "profile": profile_info,
        "how_to_answer": (
            "Answer every call below as that agent, from its system prompt, using only the "
            "context in its prompt. Calls listed together are independent: don't let one answer "
            "shape another. End each answer with the RECOMMENDATION / CONFIDENCE / SCORE lines "
            "(and VOTE when options are given, and the EIGENQUESTION frame lines when the prompt asks "
            "for them). Append the answers under '=== call N · agent ===' "
            "headers, then ask for the plan again."
        ),
    }


def record_from_answers(
    flow: LoadedFlow,
    question: str,
    registry: ModelRegistry,
    personas: Optional[PersonaLibrary] = None,
    answers: Optional[Dict[int, Dict[str, Any]]] = None,
    profile: Any = None,
    inputs: Optional[Dict[int, str]] = None,
) -> Union[RunResult, Dict[str, Any]]:
    """The decision record once every call is answered, or the plan if some are still missing."""
    answers = answers or {}
    provider, result = _run(flow, question, registry, personas or PersonaLibrary(), answers,
                            profile, inputs)
    if result is None:
        return plan_calls(flow, question, registry, personas, answers, profile, inputs)
    result.record.mode = "host"
    if result.record.decided_by:
        result.record.decided_by += " (host mode: one model played every agent)"
    return result
