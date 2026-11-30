"""Prompt assembly shared by every primitive."""

from __future__ import annotations

from typing import List, Optional

from .personas import Persona
from .record import Contribution

DEFAULT_SYSTEM = "You are a careful, independent analyst. Be specific and state your assumptions."
CONTEXT_CHARS_PER_CONTRIBUTION = 4000

OUTPUT_CONTRACT = """End your answer with these lines, each on its own line:
RECOMMENDATION: <your recommended decision, in one line>
CONFIDENCE: <a number from 0 to 1: how confident you are in that recommendation>
SCORE: <a number from 0 to 1: the quality of the current proposal, if one is under review>"""

VOTE_CONTRACT = "VOTE: <exactly one of the options, copied as written>"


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
) -> str:
    parts = [f"Question: {question}"]
    if iteration is not None:
        parts.append(f"Iteration: {iteration}")
    if context:
        blocks = []
        for item in context:
            text = item.text
            if len(text) > CONTEXT_CHARS_PER_CONTRIBUTION:
                text = text[:CONTEXT_CHARS_PER_CONTRIBUTION] + "\n[truncated]"
            label = f"{item.agent} ({item.role})" if item.role else item.agent
            blocks.append(f"### {label}\n{text}")
        parts.append("Contributions so far:\n\n" + "\n\n".join(blocks))
    parts.append(f"Task: {instruction}")
    contract = OUTPUT_CONTRACT
    if options:
        parts.append("Options: " + " | ".join(options))
        contract += "\n" + VOTE_CONTRACT
    parts.append(contract)
    return "\n\n".join(parts)
