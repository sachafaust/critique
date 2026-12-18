"""Typed results: agent contributions, events and the decision record every flow returns."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Contribution(BaseModel):
    """One agent call and what came back."""

    agent: str
    persona: Optional[str] = None
    role: str = ""
    model: str
    step: str
    primitive: str
    iteration: Optional[int] = None
    # "answer", or "review" for a peer review of other agents' answers. Later steps see an
    # agent's latest answer and its latest review side by side.
    kind: str = "answer"
    status: str = "ok"  # ok | error | skipped
    text: str = ""
    recommendation: Optional[str] = None
    confidence: Optional[float] = None
    score: Optional[float] = None
    vote: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: Optional[float] = 0.0
    # How the call went: key (API key), claude_code or codex (your login), fake, host.
    route: Optional[str] = None
    duration_ms: float = 0.0
    error: Optional[str] = None
    # Replay detail: what the agent was asked and what it could see.
    call_index: int = 0
    started_ms: float = 0.0  # offset from the start of the run
    instruction: str = ""
    context_from: List[str] = Field(default_factory=list)  # agents whose answers were in context
    options: List[str] = Field(default_factory=list)
    # Peer review: the anonymous label each reviewed agent had ({agent: "Response A"}) and the
    # reviewer's ranking of them, best first, as agent names.
    labels: Dict[str, str] = Field(default_factory=dict)
    ranking: List[str] = Field(default_factory=list)
    # A decision frame (eigenquestion and 2x2), when the agent wrote FRAME lines.
    frame: Optional[Frame] = None
    # When the owner's profile has delegation rules, the deciding agent says whether an agent
    # may act on this alone: {"level": decide | propose | escalate, "reason": ...}.
    delegation: Optional[Dict[str, str]] = None
    system_prompt: str = ""
    prompt: str = ""


class Frame(BaseModel):
    """A decision frame: the eigenquestion (the one question whose answer settles the others),
    the 2x2 it draws, where things stand now and a proposed resolution.

    Read from FRAME lines in an answer (see prompts.FRAME_CONTRACT). A gatekeeper can add the
    tests it ran on the candidate (GATES) and a scope check (SCOPE).
    """

    question: Optional[str] = None  # "Consistency vs Comprehensiveness"
    poles: List[str] = Field(default_factory=list)  # the two sides of the question
    x_axis: List[str] = Field(default_factory=list)  # [left end, right end]
    y_axis: List[str] = Field(default_factory=list)  # [bottom end, top end]; empty: 1-D frame
    quadrants: Dict[str, str] = Field(default_factory=dict)  # tl, tr, bl, br -> archetype
    current: Optional[str] = None  # tl | tr | bl | br: where things stand today
    target: Optional[str] = None  # the quadrant the resolution moves toward
    resolution_type: Optional[str] = None  # prioritize | sequence | forced_pick
    resolution: Optional[str] = None
    cascade: List[str] = Field(default_factory=list)  # downstream decisions it settles
    scope: Optional[str] = None  # in | out
    scope_reason: Optional[str] = None
    gates: Dict[str, bool] = Field(default_factory=dict)  # test name -> passed


class Checkpoint(BaseModel):
    """A pause between stages where the decision owner can steer the rest of the run."""

    index: int  # 1, 2, ... in the order the run reaches them
    step: str
    prompt: str = ""
    # What the owner said. Empty means carry on as is; anything else goes to every later agent.
    input: str = ""
    # auto (nobody was asked: CLI or app run), host (the skill asked the owner), or ask (the CLI
    # asked at the terminal).
    mode: str = "auto"
    t_ms: Optional[float] = None


class Event(BaseModel):
    type: str
    run_id: str
    ts: str = Field(default_factory=utc_now)
    t_ms: Optional[float] = None  # offset from the start of the run
    data: Dict[str, Any] = Field(default_factory=dict)


class Position(BaseModel):
    agent: str
    persona: Optional[str] = None
    model: str
    recommendation: Optional[str] = None
    confidence: Optional[float] = None
    score: Optional[float] = None


class VoteResult(BaseModel):
    options: List[str]
    method: str
    tally: Dict[str, float]
    winner: Optional[str]
    tie: bool = False
    tie_broken_by: Optional[str] = None
    votes: Dict[str, Optional[str]] = Field(default_factory=dict)


class RankEntry(BaseModel):
    agent: str
    average_rank: Optional[float] = None  # 1 is best; None when no reviewer ranked it
    rankings: int = 0  # how many reviewers ranked it
    first_places: int = 0


class PeerRanking(BaseModel):
    """Aggregate of a peer_review step: every reviewer ranked the others' answers blind."""

    step: str
    reviewers: List[str]
    candidates: List[str]
    labels: Dict[str, str] = Field(default_factory=dict)  # agent -> "Response A"
    by_reviewer: Dict[str, List[str]] = Field(default_factory=dict)  # best first
    ranking: List[RankEntry] = Field(default_factory=list)  # best first

    @property
    def leader(self) -> Optional[str]:
        ranked = [entry for entry in self.ranking if entry.average_rank is not None]
        return ranked[0].agent if ranked else None


class DecisionRecord(BaseModel):
    """The output of every flow, so flows can be compared on the same terms."""

    run_id: str
    flow_id: str
    question: str
    recommendation: Optional[str] = None
    confidence: Optional[float] = None
    decided_by: Optional[str] = None
    rationale: str = ""
    positions: List[Position] = Field(default_factory=list)
    dissent: List[Position] = Field(default_factory=list)
    vote: Optional[VoteResult] = None
    peer_ranking: Optional[PeerRanking] = None
    # The latest decision frame any agent wrote, with the latest tests and scope check.
    frame: Optional[Frame] = None
    # The decision style this run was started as (see `critique-flow styles`), if any.
    style: Optional[str] = None
    # The decision profile the agents were told about: {name, fingerprint, delegation}.
    profile: Optional[Dict[str, Any]] = None
    checkpoints: List[Checkpoint] = Field(default_factory=list)
    # Whether an agent may act on this decision alone, from the deciding agent's DELEGATION line.
    delegation: Optional[Dict[str, str]] = None
    stop_reason: str = "completed"
    # "engine": each agent was a real model call. "host": the agent running the skill played
    # every agent itself, so all positions come from one model.
    mode: str = "engine"
    iterations: Optional[int] = None
    calls: int = 0
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_complete: bool = True
    duration_ms: float = 0.0
    started_at: str = ""
    finished_at: str = ""
    contributions: List[Contribution] = Field(default_factory=list)


class RunResult(BaseModel):
    record: DecisionRecord
    events: List[Event]


_LINE = r"^[\s>*_#-]*{label}[\s*_]*:[\s*_]*(.+?)[\s*_]*$"


def _find(label: str, text: str) -> Optional[str]:
    matches = re.findall(_LINE.format(label=label), text, re.IGNORECASE | re.MULTILINE)
    return matches[-1].strip() if matches else None


def _number(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", value)
    if not match:
        return None
    number = float(match.group(0))
    if "%" in value or number > 1:
        number = number / 100
    return max(0.0, min(1.0, number))


def parse_structured(text: str) -> Dict[str, Any]:
    """Pull RECOMMENDATION / CONFIDENCE / SCORE / VOTE lines out of an agent's answer.

    Accepts 0-1, 0-100 and percentages; the last occurrence of each label wins.
    """
    return {
        "recommendation": _find("RECOMMENDATION", text),
        "confidence": _number(_find("CONFIDENCE", text)),
        "score": _number(_find("SCORE", text)),
        "vote": _find("VOTE", text),
    }


_RESPONSE = re.compile(r"\bResponse\s+([A-Z])\b")


def parse_ranking(text: str, labels: Dict[str, str]) -> List[str]:
    """A reviewer's ranking, best first, as agent names.

    Reads from the last "RANKING:" label to the end of the answer, in either form:
    "RANKING: Response B > Response A" or a numbered list under "FINAL RANKING:".
    Labels it doesn't know, and repeats, are ignored.
    """
    by_letter = {label.split()[-1]: agent for agent, label in labels.items()}
    starts = [m.end() for m in re.finditer(r"RANKING[*_]*\s*:", text, re.IGNORECASE)]
    if not starts:
        return []
    tail = text[starts[-1]:]
    tail = re.split(r"^[\s>*_#-]*(?:RECOMMENDATION|CONFIDENCE|SCORE|VOTE)[\s*_]*:", tail,
                    flags=re.IGNORECASE | re.MULTILINE)[0]
    ranking: List[str] = []
    for letter in _RESPONSE.findall(tail):
        agent = by_letter.get(letter)
        if agent and agent not in ranking:
            ranking.append(agent)
    return ranking


# ── decision frames ──────────────────────────────────────────────────────────────

_CORNERS = {
    "tl": ("top left", "top-left", "upper left", "tl"),
    "tr": ("top right", "top-right", "upper right", "tr"),
    "bl": ("bottom left", "bottom-left", "lower left", "bl"),
    "br": ("bottom right", "bottom-right", "lower right", "br"),
}
_CORNER_ORDER = ("tl", "tr", "bl", "br")
_RESOLUTIONS = (
    ("forced_pick", ("forced", "pick", "clock", "choose")),
    ("sequence", ("sequence", "first", "then", "phase")),
    ("prioritize", ("prioriti", "guardrail", "lead", "favour", "favor")),
)


def _split(value: str, sep: str = "|") -> List[str]:
    return [part.strip() for part in value.split(sep) if part.strip()]


def _corner(value: Optional[str], quadrants: Dict[str, str]) -> Optional[str]:
    if not value:
        return None
    low = value.strip().lower()
    for key, names in _CORNERS.items():
        if any(low.startswith(name) for name in names):
            return key
    for key, label in quadrants.items():
        if label and (low == label.lower() or label.lower() in low):
            return key
    return None


def parse_frame(text: str) -> Optional[Frame]:
    """Pull a decision frame out of an answer, or None when it has no frame lines.

    EIGENQUESTION: A vs B           the question, as its two poles
    AXIS_X: <left> | <right>        the 2x2's axes; leave AXIS_Y out for a 1-D frame
    AXIS_Y: <bottom> | <top>
    QUADRANTS: <top left> | <top right> | <bottom left> | <bottom right>
    CURRENT: top left               where things stand today (or a quadrant's label)
    TARGET: top right               where the resolution heads
    RESOLUTION: sequence: <one line>   prioritize, sequence or forced pick
    CASCADE: <decision>; <decision>
    SCOPE: in | out: <reason>
    GATES: orthogonal pass, real tradeoff fail, ...
    """
    question = _find("EIGENQUESTION", text)
    scope_raw = _find("SCOPE", text)
    gates_raw = _find("GATES", text)
    if not (question or scope_raw or gates_raw):
        return None
    frame = Frame()
    if question:
        frame.question = question
        poles = re.split(r"\s+(?:vs\.?|versus)\s+", question, maxsplit=1, flags=re.IGNORECASE)
        frame.poles = [p.strip(" .\"'") for p in poles if p.strip(" .\"'")][:2]
    x_axis = _find("AXIS_X", text)
    y_axis = _find("AXIS_Y", text)
    if x_axis:
        frame.x_axis = _split(x_axis)[:2]
    if y_axis:
        frame.y_axis = _split(y_axis)[:2]
    quadrants = _find("QUADRANTS", text)
    if quadrants:
        labels = _split(quadrants)
        frame.quadrants = {key: label for key, label in zip(_CORNER_ORDER, labels)}
    frame.current = _corner(_find("CURRENT", text), frame.quadrants)
    frame.target = _corner(_find("TARGET", text), frame.quadrants)
    resolution = _find("RESOLUTION", text)
    if resolution:
        head, _, rest = resolution.partition(":")
        low = head.lower()
        kind = next((name for name, words in _RESOLUTIONS if any(w in low for w in words)), None)
        if kind and rest.strip():
            frame.resolution_type, frame.resolution = kind, rest.strip()
        else:
            frame.resolution = resolution
            low = resolution.lower()
            frame.resolution_type = next(
                (name for name, words in _RESOLUTIONS if any(w in low for w in words)), None)
    cascade = _find("CASCADE", text)
    if cascade:
        frame.cascade = _split(cascade, ";")[:8]
    if scope_raw:
        head, _, reason = scope_raw.partition(":")
        word = head.strip().lower().split()[0] if head.strip() else ""
        frame.scope = "out" if word.startswith("out") else "in" if word.startswith("in") else None
        frame.scope_reason = reason.strip() or None
    if gates_raw:
        for item in _split(gates_raw, ","):
            match = re.match(r"(.+?)[\s:=-]+(pass(?:es|ed)?|fail(?:s|ed)?|yes|no|ok|✓|✗)\s*$",
                             item, re.IGNORECASE)
            if match:
                verdict = match.group(2).lower()
                frame.gates[match.group(1).strip()] = verdict[0] in ("p", "y", "o", "✓")
    return frame


def merge_frames(contributions: List[Contribution]) -> Optional[Frame]:
    """The record's frame: the latest frame with a question, plus the latest tests and scope
    check if that frame didn't carry its own."""
    ok = [c for c in contributions if c.status == "ok" and c.frame is not None]
    framed = [c for c in ok if c.frame.question]
    if not framed and not ok:
        return None
    base = (framed[-1].frame if framed else ok[-1].frame).model_copy(deep=True)
    if not base.gates:
        with_gates = [c for c in ok if c.frame.gates]
        if with_gates:
            base.gates = dict(with_gates[-1].frame.gates)
    if not base.scope:
        with_scope = [c for c in ok if c.frame.scope]
        if with_scope:
            base.scope = with_scope[-1].frame.scope
            base.scope_reason = with_scope[-1].frame.scope_reason
    return base
