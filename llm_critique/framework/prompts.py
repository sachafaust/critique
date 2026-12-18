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

FRAME_CONTRACT = """Near the end of your answer, write your decision frame, each line on its own:
EIGENQUESTION: <pole A> vs <pole B>: the one question whose answer settles most of the others
AXIS_X: <left end> | <right end>
AXIS_Y: <bottom end> | <top end>   (leave this line out if the frame is one spectrum, not a 2x2)
QUADRANTS: <top left> | <top right> | <bottom left> | <bottom right>   (a short archetype name each)
CURRENT: <top left, top right, bottom left or bottom right: where things stand today>
TARGET: <the quadrant your resolution moves toward>
RESOLUTION: <prioritize, sequence or forced pick>: <the proposal in one line>
CASCADE: <a downstream decision this settles>; <another>
If you checked scope or tested a candidate, add these too:
SCOPE: <in or out>: <why>
GATES: <test> pass, <test> fail, ... (one entry per test you ran)"""


def system_prompt(persona: Optional[Persona], role: str, profile: str = "") -> str:
    base = persona.system_prompt() if persona else DEFAULT_SYSTEM
    if role:
        base += f"\n\nYour role in this flow: {role}"
    if profile:
        base += f"\n\n{profile}"
    return base


def user_prompt(
    question: str,
    context: List[Contribution],
    instruction: str,
    iteration: Optional[int] = None,
    options: Optional[List[str]] = None,
    labels: Optional[Dict[str, str]] = None,
    ranking: bool = False,
    frame: bool = False,
    owner_notes: Optional[List[str]] = None,
    delegation: bool = False,
) -> str:
    """The user message for one call.

    With `labels` ({agent: "Response A"}), those agents' answers are shown under their label
    only, so a reviewer can't tell who wrote which. `ranking` asks for a RANKING line, and
    `frame` for a decision frame (an eigenquestion and its 2x2). `owner_notes` are what the
    decision owner said at checkpoints, and `delegation` asks for a DELEGATION line.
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
    if owner_notes:
        parts.append("The decision owner said, at a checkpoint (this outranks the agents' views "
                      "on what they want):\n" + "\n".join(f"- {note}" for note in owner_notes))
    parts.append(f"Task: {instruction}")
    contract = (FRAME_CONTRACT + "\n\n" + OUTPUT_CONTRACT) if frame else OUTPUT_CONTRACT
    if options:
        parts.append("Options: " + " | ".join(options))
        contract += "\n" + VOTE_CONTRACT
    if ranking:
        contract += "\n" + RANKING_CONTRACT
    if delegation:
        from .profile import DELEGATION_CONTRACT

        contract += "\n" + DELEGATION_CONTRACT
    parts.append(contract)
    return "\n\n".join(parts)
