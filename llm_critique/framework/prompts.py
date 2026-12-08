"""Prompt assembly shared by every primitive."""

from __future__ import annotations

from typing import Dict, List, Optional

from .personas import Persona
from .record import Contribution

DEFAULT_SYSTEM = "You are a careful, independent analyst. Be specific and state your assumptions."
CONTEXT_CHARS_PER_CONTRIBUTION = 4000

OUTPUT_CONTRACT = """End your answer with these lines, each on its own line:
RECOMMENDATION: <your recommended decision, in one line>
CONFIDENCE: <a number from 0 to 1: how confident you are in that recommendation>
SCORE: <a number from 0 to 1: the quality of the current proposal, if one is under review>"""

VOTE_CONTRACT = "VOTE: <exactly one of the options, copied as written>"

RANKING_CONTRACT = (
    "RANKING: <every response, best first, separated by >, for example: "
    "Response B > Response A > Response C>"
)


def system_prompt(persona: Optional[Persona], role: str) -> str:
    base = persona.system_prompt() if persona else DEFAULT_SYSTEM
    if role:
        base += f"\n\nYour role in this flow: {role}"
    return base


def user_prompt(
    question: str,
    context: List[Contribution],
    instruction: str,
    iteration: Optional[int] = None,
    options: Optional[List[str]] = None,
    labels: Optional[Dict[str, str]] = None,
    ranking: bool = False,
) -> str:
    """The user message for one call.

    With `labels` ({agent: "Response A"}), those agents' answers are shown under their label
    only, so a reviewer can't tell who wrote which. `ranking` asks for a RANKING line.
    """
    labels = labels or {}
    parts = [f"Question: {question}"]
    if iteration is not None:
        parts.append(f"Iteration: {iteration}")
    if context:
        blocks = []
        for item in context:
            text = item.text
            if len(text) > CONTEXT_CHARS_PER_CONTRIBUTION:
                text = text[:CONTEXT_CHARS_PER_CONTRIBUTION] + "\n[truncated]"
            if item.agent in labels:
                blocks.append(f"### {labels[item.agent]}\n{text}")
                continue
            label = f"{item.agent} ({item.role})" if item.role else item.agent
            if item.kind == "review":
                label += ", peer review"
                if item.labels:
                    key = ", ".join(f"{lab} = {agent}" for agent, lab in item.labels.items())
                    label += f" (it reviewed anonymous answers: {key})"
            blocks.append(f"### {label}\n{text}")
        heading = "Responses to review" if labels else "Contributions so far"
        parts.append(heading + ":\n\n" + "\n\n".join(blocks))
    parts.append(f"Task: {instruction}")
    contract = OUTPUT_CONTRACT
    if options:
        parts.append("Options: " + " | ".join(options))
        contract += "\n" + VOTE_CONTRACT
    if ranking:
        contract += "\n" + RANKING_CONTRACT
    parts.append(contract)
    return "\n\n".join(parts)
