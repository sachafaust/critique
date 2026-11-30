"""Flow specs: the YAML format, its validation and where flows are stored."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .models import ModelRegistry
from .personas import PersonaLibrary
from .primitives import REGISTRY, ParsedStep

BUILTIN_FLOWS_DIR = Path(__file__).parent / "flows"
FLOW_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# Rough per-call token assumptions for the pre-run cost estimate.
ESTIMATE_INPUT_TOKENS = 2000
ESTIMATE_OUTPUT_TOKENS = 800


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona: Optional[str] = None
    model: str
    role: str = ""
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=64000)


class StopSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_cost_usd: float = Field(default=1.0, gt=0)
    max_calls: int = Field(default=50, ge=1, le=500)


class FlowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    description: str = ""
    tags: List[str] = Field(default_factory=list)
    agents: Dict[str, AgentSpec] = Field(min_length=1)
    steps: List[Dict[str, Any]] = Field(min_length=1)
    stop: StopSpec = Field(default_factory=StopSpec)


@dataclass
class LoadedFlow:
    spec: FlowSpec
    steps: List[ParsedStep]
    source: Optional[str] = None


@dataclass
class ValidationReport:
    flow: Optional[LoadedFlow]
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.flow is not None


def _pydantic_errors(prefix: str, exc: ValidationError) -> List[str]:
    out = []
    for err in exc.errors():
        location = ".".join(str(part) for part in err["loc"])
        where = f"{prefix}.{location}" if location else prefix
        out.append(f"{where}: {err['msg']}")
    return out


def _parse_steps(raw_steps: Any, path: str, errors: List[str]) -> List[ParsedStep]:
    if not isinstance(raw_steps, list):
        errors.append(f"{path}: must be a list of steps")
        return []
    parsed: List[ParsedStep] = []
    for index, raw in enumerate(raw_steps):
        step_path = f"{path}[{index}]"
        if not isinstance(raw, dict) or len(raw) != 1:
            errors.append(
                f"{step_path}: each step is a mapping with exactly one primitive name, "
                f"one of: {', '.join(REGISTRY)}"
            )
            continue
        name, value = next(iter(raw.items()))
        definition = REGISTRY.get(name)
        if definition is None:
            errors.append(f"{step_path}: unknown primitive '{name}'. Known: {', '.join(REGISTRY)}")
            continue
        if not isinstance(value, dict):
            if definition.shorthand is None:
                errors.append(f"{step_path}.{name}: expects a mapping of arguments")
                continue
            value = {definition.shorthand: value}
        try:
            args = definition.args_model.model_validate(value)
        except ValidationError as exc:
            errors.extend(_pydantic_errors(f"{step_path}.{name}", exc))
            continue
        children: List[ParsedStep] = []
        if definition.nests_steps:
            children = _parse_steps(getattr(args, "do"), f"{step_path}.{name}.do", errors)
        parsed.append(ParsedStep(primitive=name, args=args, path=step_path, children=children))
    return parsed


def _walk(steps: List[ParsedStep]):
    for step in steps:
        yield step
        yield from _walk(step.children)


def validate_flow(
    raw: Any,
    registry: ModelRegistry,
    personas: PersonaLibrary,
    source: Optional[str] = None,
) -> ValidationReport:
    """Check a flow before anything runs: schema, primitives, agents, personas and models."""
    errors: List[str] = []
    if not isinstance(raw, dict):
        return ValidationReport(None, ["flow: must be a mapping"])
    try:
        spec = FlowSpec.model_validate(raw)
    except ValidationError as exc:
        return ValidationReport(None, _pydantic_errors("flow", exc))

    if not FLOW_ID_PATTERN.match(spec.id):
        errors.append("id: use 1-64 lowercase letters, digits, '-' or '_', starting alphanumeric")

    known_personas = set(personas.keys())
    for name, agent in spec.agents.items():
        if agent.persona and agent.persona not in known_personas:
            errors.append(f"agents.{name}.persona: unknown persona '{agent.persona}'")
        if not registry.has(agent.model):
            errors.append(
                f"agents.{name}.model: unknown model '{agent.model}'. "
                f"Known: {', '.join(registry.aliases())}"
            )

    steps = _parse_steps(raw.get("steps"), "steps", errors)
    for step in _walk(steps):
        for agent in REGISTRY[step.primitive].agent_refs(step.args):
            if agent not in spec.agents:
                errors.append(f"{step.path}.{step.primitive}: unknown agent '{agent}'")

    flow = LoadedFlow(spec=spec, steps=steps, source=source) if not errors else None
    return ValidationReport(flow, errors)


def estimate(flow: LoadedFlow, registry: ModelRegistry) -> Dict[str, Any]:
    """Upper-bound call count and a rough cost, before running anything.

    Loops count at their iteration limit. Cost assumes ESTIMATE_INPUT_TOKENS in and
    ESTIMATE_OUTPUT_TOKENS out per call, so treat it as an order of magnitude.
    """
    calls = sum(REGISTRY[s.primitive].estimate_calls(s.args, s.children) for s in flow.steps)
    per_call = []
    for agent in flow.spec.agents.values():
        cost = registry.get(agent.model).cost(ESTIMATE_INPUT_TOKENS, ESTIMATE_OUTPUT_TOKENS)
        per_call.append(cost)
    known = [c for c in per_call if c is not None]
    average = sum(known) / len(known) if known else None
    return {
        "max_calls": calls,
        "rough_cost_usd": round(average * calls, 4) if average is not None else None,
        "cost_complete": len(known) == len(per_call),
        "assumed_tokens_per_call": {
            "input": ESTIMATE_INPUT_TOKENS,
            "output": ESTIMATE_OUTPUT_TOKENS,
        },
    }


def to_yaml(raw: Dict[str, Any]) -> str:
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, width=100)


class FlowStore:
    """Flow files on disk. User flows override built-in examples with the same id."""

    def __init__(self, user_dir: Optional[Union[str, Path]] = None):
        self.user_dir = Path(user_dir) if user_dir else None
        self.builtin_dir = BUILTIN_FLOWS_DIR

    def _dirs(self) -> List[Tuple[str, Path]]:
        dirs = [("builtin", self.builtin_dir)]
        if self.user_dir:
            dirs.append(("user", self.user_dir))
        return dirs

    def list(self) -> List[Dict[str, Any]]:
        found: Dict[str, Dict[str, Any]] = {}
        for origin, directory in self._dirs():
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.yaml")):
                try:
                    with open(path, "r", encoding="utf-8") as handle:
                        data = yaml.safe_load(handle) or {}
                except yaml.YAMLError:
                    data = {}
                found[path.stem] = {
                    "id": path.stem,
                    "name": data.get("name", path.stem) if isinstance(data, dict) else path.stem,
                    "description": data.get("description", "") if isinstance(data, dict) else "",
                    "origin": origin,
                    "path": str(path),
                }
        return sorted(found.values(), key=lambda item: item["id"])

    def path_for(self, flow_id: str) -> Path:
        for _, directory in reversed(self._dirs()):
            path = directory / f"{flow_id}.yaml"
            if path.exists():
                return path
        raise KeyError(f"Unknown flow '{flow_id}'")

    def load_raw(self, ref: str) -> Tuple[Dict[str, Any], str]:
        """Load a flow by id, or by path to a .yaml file."""
        candidate = Path(ref)
        if candidate.suffix in (".yaml", ".yml") and candidate.exists():
            path = candidate
        else:
            if not FLOW_ID_PATTERN.match(ref):
                raise KeyError(f"Unknown flow '{ref}'")
            path = self.path_for(ref)
        with open(path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}, str(path)

    def save(self, raw: Dict[str, Any]) -> Path:
        if self.user_dir is None:
            raise ValueError("No user flows directory configured")
        flow_id = str(raw.get("id", ""))
        if not FLOW_ID_PATTERN.match(flow_id):
            raise ValueError("Flow id must be 1-64 lowercase letters, digits, '-' or '_'")
        self.user_dir.mkdir(parents=True, exist_ok=True)
        path = self.user_dir / f"{flow_id}.yaml"
        path.write_text(to_yaml(raw), encoding="utf-8")
        return path
