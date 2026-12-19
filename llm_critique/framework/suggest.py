"""Suggest flows for a decision question, and draft new ones with a model.

`suggest_flows` is deterministic and offline: it scores each flow in the library against the
question by shared words and a few decision patterns. `draft_flow` asks a real model to write a
flow, validates it, and feeds the errors back for up to two repairs.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .models import ModelRegistry
from .personas import PersonaLibrary
from .primitives import REGISTRY
from .providers import Provider, provider_for
from .spec import FlowStore, estimate, to_yaml, validate_flow

STOPWORDS = set(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my of on or our should so than that the their them then there these this to us was we
    what when which who will with would you your""".split()
)

# Decision patterns: words in the question that point at a shape of flow.
PATTERNS: List[Tuple[str, List[str], str]] = [
    ("vote", ["should", "go", "no-go", "whether", "choose", "pick", "which", "option", "approve",
              "yes", "or"], "the question asks for a choice between options"),
    ("adversarial", ["risk", "attack", "threat", "security", "secure", "breach", "fail", "failure",
                     "harden", "red", "abuse", "exploit", "vulnerability"],
     "the question is about risk or how a plan could fail"),
    ("debate", ["design", "architecture", "approach", "tradeoff", "trade-off", "versus", "vs",
                "build", "buy", "migrate", "rewrite"], "two approaches need arguing out"),
    ("panel", ["strategy", "invest", "investment", "market", "hire", "pricing", "acquire",
               "acquisition", "expand", "launch", "long-term"],
     "it benefits from several expert perspectives"),
    ("iterate", ["draft", "write", "plan", "proposal", "improve", "refine", "memo", "brief",
                 "pitch", "doc"], "it's something to draft and improve"),
    ("council", ["explain", "how", "what", "why", "best", "compare", "recommend", "advice",
                 "opinion", "opinions", "council", "models", "true", "accurate"],
     "it's an open question where several models checking each other helps"),
    ("framing", ["stuck", "circles", "framing", "frame", "eigenquestion", "underlying", "root",
                 "align", "alignment", "priorities", "prioritize", "direction", "focus",
                 "tension", "disagree", "really"],
     "the decision seems stuck and needs the question underneath it found first"),
    ("intelligence", ["incident", "intel", "intelligence", "adversary", "target", "campaign",
                      "investigation", "f3ead", "signal"], "it's an intelligence or incident cycle"),
]

FLOW_PATTERNS = {
    "panel-vote": ["vote", "panel"],
    "expert-panel-synthesis": ["panel"],
    "red-blue-team": ["adversarial", "iterate"],
    "design-debate": ["debate"],
    "creator-critic": ["iterate"],
    "f3ead-cycle": ["intelligence", "adversarial"],
    "executive-risk-briefing": ["adversarial", "panel"],
    "council": ["council", "panel"],
    "eigenquestion-explode": ["framing"],
    "eigenquestion-stances": ["framing", "panel"],
    "eigenquestion-gated": ["framing", "iterate"],
    "eigenquestion-debate": ["framing", "debate"],
}


def _words(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower()) if w not in STOPWORDS]


def shape_of(raw: Dict[str, Any]) -> List[str]:
    names: List[str] = []

    def walk(steps: Any) -> None:
        for step in steps or []:
            if isinstance(step, dict) and len(step) == 1:
                name, value = next(iter(step.items()))
                names.append(name)
                if name == "iterate_until" and isinstance(value, dict):
                    walk(value.get("do"))

    walk(raw.get("steps"))
    return names


def suggest_flows(
    question: str,
    store: FlowStore,
    registry: ModelRegistry,
    personas: PersonaLibrary,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    words = set(_words(question))
    # Patterns look at every word: "should" and "or" are stopwords but signal a choice.
    cue_words = set(re.findall(r"[a-z0-9][a-z0-9'-]*", question.lower()))
    matched_patterns = {
        name: why for name, cues, why in PATTERNS if cue_words.intersection(cues)
    }
    results = []
    for item in store.list():
        raw = item.get("raw") or {}
        report = validate_flow(raw, registry, personas)
        if not report.ok:
            continue
        text = " ".join(
            [item["name"], item["description"], item.get("use_when", ""), " ".join(item["tags"])]
        )
        overlap = sorted(words.intersection(_words(text)))
        patterns = FLOW_PATTERNS.get(item["id"], [])
        hits = [p for p in patterns if p in matched_patterns]
        score = 2.0 * len(hits) + 1.0 * len(overlap)
        if "vote" in matched_patterns and "vote" in shape_of(raw):
            score += 1.0
        reasons = [matched_patterns[p] for p in hits]
        if overlap:
            reasons.append("it mentions " + ", ".join(overlap[:4]))
        if not reasons:
            reasons.append("a general-purpose pattern")
        results.append(
            {
                "id": item["id"],
                "name": item["name"],
                "description": item["description"],
                "use_when": item.get("use_when", ""),
                "score": score,
                "reason": "Fits because " + "; ".join(reasons) + ".",
                "estimate": estimate(report.flow, registry),
                "flow": raw,
            }
        )
    results.sort(key=lambda r: (-r["score"], r["estimate"].get("rough_cost_usd") or 0))
    return results[:limit]


# ── drafting with a model ─────────────────────────────────────────────────────

DRAFT_PREFERENCE = ["sonnet", "gpt", "opus", "gemini-flash", "grok", "haiku"]

DRAFT_SYSTEM = """You design decision flows for a multi-agent decision framework.
A flow is YAML with: id (lowercase, digits, '-' or '_'), name, description, use_when, tags,
agents (each: persona optional, model, role), steps, stop (max_cost_usd, max_calls).
Steps run top to bottom. Each step is a mapping with exactly one primitive:
{primitives}
Shorthand: `single: agent`, `synthesize: agent`, `sequential: [a, b]`, `parallel: [a, b]`.
vote: {{agents: [...], options: [..at least 2..], method: majority|confidence_weighted, tie_break: agent}}
debate_judge: {{for: [...], against: [...], judge: agent, rounds: 1-5}}
iterate_until: {{max: 1-10, until: {{agents: [...], field: confidence|score, aggregate: mean|min,
gte: 0-1}}, do: [steps]}}
Personas (optional, by key): {personas}
Models (by alias): {models}
Every agent named in a step must be defined under agents. Prefer 3-6 agents, mix model vendors
when diversity of views matters, and give each agent a sharp, distinct role. Keep max_cost_usd
modest (0.5 to 3).
Answer with one ```yaml fenced block holding the whole flow, then one line starting WHY: that
says in plain words why this shape fits the decision."""


def _draft_system(registry: ModelRegistry, personas: PersonaLibrary) -> str:
    prims = "\n".join(f"- {d.name}: {d.description}" for d in REGISTRY.values())
    persona_list = ", ".join(personas.keys())
    models = ", ".join(m.alias for m in registry.all() if m.alias != "fake")
    return DRAFT_SYSTEM.format(primitives=prims, personas=persona_list, models=models)


def _extract_yaml(text: str) -> Tuple[Optional[Any], str]:
    match = re.search(r"```(?:yaml|yml)?\s*\n(.*?)```", text, re.DOTALL)
    body = match.group(1) if match else text
    why = re.search(r"^WHY:\s*(.+)$", text, re.MULTILINE)
    try:
        return yaml.safe_load(body), (why.group(1).strip() if why else "")
    except yaml.YAMLError:
        return None, ""


def pick_draft_model(registry: ModelRegistry, requested: Optional[str] = None) -> Optional[str]:
    if requested and registry.has(requested):
        return requested
    for alias in DRAFT_PREFERENCE:
        if registry.has(alias) and registry.get(alias).is_available():
            return alias
    return None


async def draft_flow(
    question: str,
    instruction: str,
    current: Optional[Dict[str, Any]],
    registry: ModelRegistry,
    personas: PersonaLibrary,
    providers: Dict[str, Provider],
    model_alias: Optional[str] = None,
    max_repairs: int = 2,
) -> Dict[str, Any]:
    alias = pick_draft_model(registry, model_alias)
    if alias is None:
        return {"ok": False, "reason": "no_model",
                "errors": ["No model with an API key is available to draft a flow."]}
    model = registry.get(alias)
    provider = provider_for(model, providers)
    system = _draft_system(registry, personas)
    parts = [f"Decision: {question.strip()}"]
    if current:
        parts.append("Current flow:\n```yaml\n" + to_yaml(current) + "```")
        parts.append(f"Change it as asked, keeping everything else: {instruction.strip()}")
    else:
        parts.append(f"Design a flow for this decision. {instruction.strip()}".strip())
    prompt = "\n\n".join(parts)
    cost = 0.0
    errors: List[str] = []
    for attempt in range(max_repairs + 1):
        completion = await provider.complete(model, system, prompt, 0.4, 4000)
        cost += model.cost(completion.input_tokens, completion.output_tokens) or 0.0
        raw, why = _extract_yaml(completion.text)
        report = validate_flow(raw, registry, personas)
        if report.ok:
            return {
                "ok": True,
                "flow": raw,
                "yaml": to_yaml(raw),
                "why": why,
                "estimate": estimate(report.flow, registry),
                "model": alias,
                "attempts": attempt + 1,
                "cost_usd": round(cost, 6),
            }
        errors = report.errors
        prompt += (
            "\n\nYour last answer was not valid. Fix these problems and answer again with the "
            "whole flow:\n- " + "\n- ".join(errors[:12])
        )
    return {"ok": False, "reason": "invalid", "errors": errors, "model": alias,
            "cost_usd": round(cost, 6)}


def draft_flow_sync(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return asyncio.run(draft_flow(*args, **kwargs))
