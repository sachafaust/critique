"""Decision styles: named ways of deciding, each backed by a flow.

A style is what the user picks ("council", "frame", "stress"); the flow is how critique runs it.
Styles are built from five stages: frame (find the question underneath), explore (independent
views), converge (one call), stress (try to break it) and commit (resolution, owner, clock).
A style can have variants, written style:variant, such as frame:debate.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

STAGES = {
    "frame": "Find the question underneath and check its scope",
    "explore": "Independent views from several advisors",
    "converge": "Turn the views into one call",
    "stress": "Try to break the call before committing to it",
    "commit": "Resolution type, owner, clock and what stops",
}

STYLES: Dict[str, Dict[str, Any]] = {
    "quick": {
        "flow": "quick-advisor",
        "stages": ["converge"],
        "summary": "One strong advisor, no ceremony.",
        "when": "Small or easy-to-reverse decisions where a second opinion is enough.",
    },
    "council": {
        "flow": "council-advisors",
        "stages": ["explore", "converge"],
        "summary": "Advisors answer on their own, then a chair writes the call with "
                   "consensus, dissent, top actions and blind spots.",
        "when": "Most decisions that deserve more than one view.",
    },
    "council-blind": {
        "flow": "council-advisors-blind",
        "stages": ["explore", "converge"],
        "summary": "The council, plus a blind peer ranking of the advisors' answers before the "
                   "chair writes the call.",
        "when": "When you want the strongest argument to win, not the loudest advisor.",
    },
    "council-vendors": {
        "flow": "council",
        "stages": ["explore", "converge"],
        "summary": "Claude, GPT and Gemini answer, rank each other blind, and a chair decides. "
                   "Needs engine mode to mean anything.",
        "when": "Questions with nothing private in them, where model diversity matters.",
        "engine_only": True,
    },
    "frame": {
        "flow": "eigenquestion-gated",
        "stages": ["frame", "commit"],
        "summary": "Find the eigenquestion: the one tradeoff whose answer settles the others, "
                   "drawn as a 2x2 with a resolution.",
        "when": "Stuck or tangled decisions where the real question isn't clear yet.",
        "variants": {
            "gated": "eigenquestion-gated",
            "explode": "eigenquestion-explode",
            "stances": "eigenquestion-stances",
            "debate": "eigenquestion-debate",
        },
    },
    "frame-then-council": {
        "flow": "frame-then-council",
        "stages": ["frame", "explore", "converge", "commit"],
        "summary": "Find the eigenquestion, pause for the owner, then the council argues the "
                   "two poles and the chair picks a resolution.",
        "when": "Big, stuck decisions. The best default when the stakes are high.",
    },
    "stress": {
        "flow": "stress-premortem",
        "stages": ["stress", "commit"],
        "summary": "A pre-mortem and a red team attack a decision you have mostly made; a chair "
                   "says go, adjust or stop.",
        "when": "Before committing to a plan, especially one that is hard to reverse.",
        "variants": {
            "premortem": "stress-premortem",
            "red-team": "red-blue-team",
        },
    },
}

DEFAULT_STYLE = "council"


class StyleError(KeyError):
    pass


def resolve(name: str) -> Dict[str, Any]:
    """{"style", "variant", "flow"} for 'style' or 'style:variant'."""
    base, _, variant = name.strip().partition(":")
    style = STYLES.get(base)
    if style is None:
        raise StyleError(f"Unknown style '{name}'. Known: {', '.join(names())}")
    if variant:
        variants = style.get("variants") or {}
        if variant not in variants:
            known = ", ".join(f"{base}:{v}" for v in variants) or "none"
            raise StyleError(f"Style '{base}' has no variant '{variant}'. Variants: {known}")
        flow = variants[variant]
    else:
        flow = style["flow"]
    return {"style": name.strip(), "base": base, "variant": variant or None, "flow": flow}


def names() -> List[str]:
    out = []
    for name, style in STYLES.items():
        out.append(name)
        out.extend(f"{name}:{variant}" for variant in style.get("variants") or {})
    return out


def listing(profile: Any = None) -> List[Dict[str, Any]]:
    """Every style with its flow, stages and variants; marks the profile's defaults."""
    defaults: Dict[str, List[str]] = {}
    default_style = DEFAULT_STYLE
    if profile is not None:
        for kind, style in (profile.styles or {}).items():
            defaults.setdefault(style.split(":")[0], []).append(kind)
        default_style = profile.default_style or DEFAULT_STYLE
    out = []
    for name, style in STYLES.items():
        out.append({
            "style": name,
            "flow": style["flow"],
            "stages": style["stages"],
            "summary": style["summary"],
            "when": style["when"],
            "variants": {f"{name}:{k}": v for k, v in (style.get("variants") or {}).items()},
            "engine_only": bool(style.get("engine_only")),
            "default": name == default_style.split(":")[0],
            "default_for": sorted(defaults.get(name, [])),
        })
    return out


def pick(style: Optional[str], decision_type: Optional[str], profile: Any = None) -> Dict[str, Any]:
    """The style to run: the one named, else the profile's for this kind of decision, else the
    profile's default, else council. Says where the choice came from."""
    if style:
        out = resolve(style)
        out["chosen_by"] = "named"
        return out
    if profile is not None:
        chosen = profile.style_for(decision_type)
        if chosen:
            out = resolve(chosen)
            kind = decision_type if decision_type in (profile.styles or {}) else None
            out["chosen_by"] = f"profile ({kind})" if kind else "profile default"
            return out
    out = resolve(DEFAULT_STYLE)
    out["chosen_by"] = "default"
    return out
