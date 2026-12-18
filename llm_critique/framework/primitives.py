"""Topology primitives: the fixed vocabulary that flow specs are composed from.

A primitive is an async function plus a pydantic model for its arguments. Adding a primitive is
the only way to give flows new control logic; YAML never grows its own syntax. The UI builds its
step editors from the argument models, so a new primitive shows up there without UI changes.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .record import Contribution, PeerRanking, RankEntry, VoteResult

if TYPE_CHECKING:  # pragma: no cover
    from .engine import RunContext


def _kind(kind: str, **extra: Any) -> Dict[str, Any]:
    """UI hint stored in the JSON schema of an argument field."""
    return {"kind": kind, **extra}


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


@dataclass
class ParsedStep:
    primitive: str
    args: BaseModel
    path: str
    children: List["ParsedStep"] = field(default_factory=list)


@dataclass
class PrimitiveDef:
    name: str
    description: str
    args_model: Type[Args]
    run: Callable[["RunContext", ParsedStep], Awaitable[None]]
    agent_refs: Callable[[Any], List[str]]
    estimate_calls: Callable[[Any, List[ParsedStep]], int]
    shorthand: Optional[str] = None  # field that a bare string or list maps to
    nests_steps: bool = False


REGISTRY: Dict[str, PrimitiveDef] = {}


def primitive(
    name: str,
    description: str,
    args_model: Type[Args],
    agent_refs: Callable[[Any], List[str]],
    estimate_calls: Callable[[Any, List[ParsedStep]], int],
    shorthand: Optional[str] = None,
    nests_steps: bool = False,
):
    def decorator(func):
        REGISTRY[name] = PrimitiveDef(
            name=name,
            description=description,
            args_model=args_model,
            run=func,
            agent_refs=agent_refs,
            estimate_calls=estimate_calls,
            shorthand=shorthand,
            nests_steps=nests_steps,
        )
        return func

    return decorator


async def run_steps(ctx: "RunContext", steps: List[ParsedStep]) -> None:
    for step in steps:
        await run_step(ctx, step)


async def run_step(ctx: "RunContext", step: ParsedStep) -> None:
    definition = REGISTRY[step.primitive]
    ctx.emit("step_started", step=step.path, primitive=step.primitive)
    if step.primitive != "checkpoint":  # a pause doesn't change how the decision is read
        ctx.state.last_primitive = step.primitive
    await definition.run(ctx, step)
    ctx.emit("step_completed", step=step.path, primitive=step.primitive)


async def run_parallel(
    ctx: "RunContext", agents: List[str], instruction: str, step: ParsedStep, **kwargs: Any
) -> List[Contribution]:
    """Call agents concurrently against the same context snapshot."""
    snapshot = kwargs.pop("context", None)
    if snapshot is None:
        snapshot = ctx.context_snapshot()
    results = await asyncio.gather(
        *[
            ctx.call(agent, instruction, step, context=snapshot, **kwargs)
            for agent in agents
        ],
        return_exceptions=True,
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return list(results)  # type: ignore[arg-type]


# ── single ────────────────────────────────────────────────────────────────────


class SingleArgs(Args):
    agent: str = Field(json_schema_extra=_kind("agent"))
    instruction: Optional[str] = Field(default=None, json_schema_extra=_kind("text"))


@primitive(
    "single",
    "One agent answers, seeing everything contributed so far.",
    SingleArgs,
    agent_refs=lambda a: [a.agent],
    estimate_calls=lambda a, c: 1,
    shorthand="agent",
)
async def _single(ctx: "RunContext", step: ParsedStep) -> None:
    args: SingleArgs = step.args  # type: ignore[assignment]
    await ctx.call(
        args.agent, args.instruction or "Analyze the question and give your recommendation.", step
    )


# ── sequential ────────────────────────────────────────────────────────────────


class AgentsArgs(Args):
    agents: List[str] = Field(min_length=1, json_schema_extra=_kind("agents"))
    instruction: Optional[str] = Field(default=None, json_schema_extra=_kind("text"))


@primitive(
    "sequential",
    "Agents answer one after another; each sees the answers before it (a pipeline).",
    AgentsArgs,
    agent_refs=lambda a: list(a.agents),
    estimate_calls=lambda a, c: len(a.agents),
    shorthand="agents",
)
async def _sequential(ctx: "RunContext", step: ParsedStep) -> None:
    args: AgentsArgs = step.args  # type: ignore[assignment]
    for agent in args.agents:
        await ctx.call(
            agent,
            args.instruction or "Build on the analyses above and give your recommendation.",
            step,
        )


# ── parallel ──────────────────────────────────────────────────────────────────


@primitive(
    "parallel",
    "Agents answer independently and at the same time, from the same context.",
    AgentsArgs,
    agent_refs=lambda a: list(a.agents),
    estimate_calls=lambda a, c: len(a.agents),
    shorthand="agents",
)
async def _parallel(ctx: "RunContext", step: ParsedStep) -> None:
    args: AgentsArgs = step.args  # type: ignore[assignment]
    await run_parallel(
        ctx,
        args.agents,
        args.instruction
        or "Give your independent analysis. Do not assume the other agents agree with you.",
        step,
    )


# ── synthesize ────────────────────────────────────────────────────────────────


@primitive(
    "synthesize",
    "One agent combines every contribution so far into a single decision.",
    SingleArgs,
    agent_refs=lambda a: [a.agent],
    estimate_calls=lambda a, c: 1,
    shorthand="agent",
)
async def _synthesize(ctx: "RunContext", step: ParsedStep) -> None:
    args: SingleArgs = step.args  # type: ignore[assignment]
    await ctx.call(
        args.agent,
        args.instruction
        or (
            "Combine the analyses above into one decision. Say where the agents agree, where "
            "they disagree and why you side as you do."
        ),
        step,
    )


# ── debate_judge ──────────────────────────────────────────────────────────────


class DebateArgs(Args):
    for_: List[str] = Field(alias="for", min_length=1, json_schema_extra=_kind("agents"))
    against: List[str] = Field(min_length=1, json_schema_extra=_kind("agents"))
    judge: str = Field(json_schema_extra=_kind("agent"))
    rounds: int = Field(default=1, ge=1, le=5, json_schema_extra=_kind("int"))


@primitive(
    "debate_judge",
    "One side argues for, the other against, for N rounds; then a judge decides.",
    DebateArgs,
    agent_refs=lambda a: [*a.for_, *a.against, a.judge],
    estimate_calls=lambda a, c: (len(a.for_) + len(a.against)) * a.rounds + 1,
)
async def _debate(ctx: "RunContext", step: ParsedStep) -> None:
    args: DebateArgs = step.args  # type: ignore[assignment]
    for round_number in range(1, args.rounds + 1):
        if round_number == 1:
            pro, con = (
                "Make the strongest honest case FOR the proposal.",
                "Make the strongest honest case AGAINST the proposal. Find the failure modes.",
            )
        else:
            pro = con = (
                f"Round {round_number}: rebut the other side's latest arguments and update "
                "your position if they are right."
            )
        snapshot = ctx.context_snapshot()
        results = await asyncio.gather(
            *[ctx.call(a, pro, step, context=snapshot) for a in args.for_],
            *[ctx.call(a, con, step, context=snapshot) for a in args.against],
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
    await ctx.call(
        args.judge,
        "Weigh both sides and decide. Name the arguments that were decisive and what evidence "
        "would change your decision.",
        step,
    )


# ── vote ──────────────────────────────────────────────────────────────────────


class VoteArgs(Args):
    agents: List[str] = Field(min_length=1, json_schema_extra=_kind("agents"))
    options: List[str] = Field(min_length=2, json_schema_extra=_kind("options"))
    method: str = Field(
        default="majority",
        json_schema_extra=_kind("choice", choices=["majority", "confidence_weighted"]),
    )
    tie_break: Optional[str] = Field(default=None, json_schema_extra=_kind("agent"))

    @field_validator("method")
    @classmethod
    def _method(cls, value: str) -> str:
        if value not in ("majority", "confidence_weighted"):
            raise ValueError("method must be 'majority' or 'confidence_weighted'")
        return value


def _match_option(vote: Optional[str], options: List[str]) -> Optional[str]:
    if not vote:
        return None
    cleaned = vote.strip().strip("'\".").lower()
    for option in options:
        if cleaned == option.lower():
            return option
    for option in options:
        if option.lower() in cleaned:
            return option
    return None


@primitive(
    "vote",
    "Each agent votes for one option; majority or confidence-weighted, with an optional "
    "tie-breaker.",
    VoteArgs,
    agent_refs=lambda a: [*a.agents, *([a.tie_break] if a.tie_break else [])],
    estimate_calls=lambda a, c: len(a.agents) + (1 if a.tie_break else 0),
)
async def _vote(ctx: "RunContext", step: ParsedStep) -> None:
    args: VoteArgs = step.args  # type: ignore[assignment]
    results = await run_parallel(
        ctx, args.agents, "Vote for exactly one option and explain why.", step, options=args.options
    )
    tally: Dict[str, float] = {option: 0.0 for option in args.options}
    votes: Dict[str, Optional[str]] = {}
    for contribution in results:
        choice = _match_option(contribution.vote or contribution.recommendation, args.options)
        votes[contribution.agent] = choice
        if choice:
            weight = 1.0
            if args.method == "confidence_weighted":
                weight = contribution.confidence if contribution.confidence is not None else 0.5
            tally[choice] += weight
    top = max(tally.values()) if tally else 0.0
    leaders = [option for option, count in tally.items() if count == top and top > 0]
    result = VoteResult(
        options=args.options,
        method=args.method,
        tally=tally,
        winner=leaders[0] if len(leaders) == 1 else None,
        tie=len(leaders) != 1,
        votes=votes,
    )
    if result.tie and args.tie_break and leaders:
        breaker = await ctx.call(
            args.tie_break,
            "The vote is tied. Choose between the tied options.",
            step,
            options=leaders,
        )
        result.winner = _match_option(breaker.vote or breaker.recommendation, leaders)
        result.tie_broken_by = args.tie_break
    ctx.state.vote = result
    ctx.emit("vote_tallied", step=step.path, **result.model_dump())


# ── peer_review ───────────────────────────────────────────────────────────────


class ReviewArgs(Args):
    agents: List[str] = Field(min_length=1, json_schema_extra=_kind("agents"))
    of: List[str] = Field(default_factory=list, json_schema_extra=_kind("agents"))
    instruction: Optional[str] = Field(default=None, json_schema_extra=_kind("text"))


def _letter(index: int) -> str:
    return chr(ord("A") + index) if index < 26 else f"Z{index - 25}"


def aggregate_rankings(
    step: str, reviewers: List[str], candidates: List[str], labels: Dict[str, str],
    reviews: List[Contribution],
) -> PeerRanking:
    by_reviewer = {c.agent: list(c.ranking) for c in reviews if c.status == "ok" and c.ranking}
    entries = []
    for agent in candidates:
        places = [order.index(agent) + 1 for order in by_reviewer.values() if agent in order]
        entries.append(
            RankEntry(
                agent=agent,
                average_rank=round(sum(places) / len(places), 3) if places else None,
                rankings=len(places),
                first_places=sum(1 for p in places if p == 1),
            )
        )
    entries.sort(key=lambda e: (e.average_rank is None, e.average_rank or 0, -e.first_places))
    return PeerRanking(
        step=step, reviewers=list(reviewers), candidates=list(candidates), labels=dict(labels),
        by_reviewer=by_reviewer, ranking=entries,
    )


@primitive(
    "peer_review",
    "Each agent reviews the latest answers of the others without knowing who wrote which, "
    "and ranks them; the rankings are averaged.",
    ReviewArgs,
    agent_refs=lambda a: list(dict.fromkeys([*a.agents, *a.of])),
    estimate_calls=lambda a, c: len(a.agents),
    shorthand="agents",
)
async def _peer_review(ctx: "RunContext", step: ParsedStep) -> None:
    args: ReviewArgs = step.args  # type: ignore[assignment]
    latest = ctx.state.latest_answers()
    candidates = [a for a in (args.of or args.agents) if a in latest]
    answers = [latest[a] for a in candidates]
    labels = {agent: f"Response {_letter(i)}" for i, agent in enumerate(candidates)}
    instruction = args.instruction or (
        "Review each response for accuracy, insight and what it misses. Say what each gets "
        "right and wrong, then rank them. You don't know who wrote which, so judge the content "
        "alone, including if one of them is yours."
    )
    results = await run_parallel(
        ctx, args.agents, instruction, step, kind="review",
        **({"context": answers, "labels": labels} if answers else {}),
    )
    ranking = aggregate_rankings(step.path, args.agents, candidates, labels, results)
    ctx.state.peer_ranking = ranking
    ctx.emit("ranking_tallied", **ranking.model_dump())


# ── iterate_until ─────────────────────────────────────────────────────────────


class UntilArgs(Args):
    agents: List[str] = Field(min_length=1, json_schema_extra=_kind("agents"))
    field: str = Field(
        default="confidence", json_schema_extra=_kind("choice", choices=["confidence", "score"])
    )
    aggregate: str = Field(
        default="mean", json_schema_extra=_kind("choice", choices=["mean", "min"])
    )
    gte: float = Field(default=0.8, ge=0, le=1, json_schema_extra=_kind("float"))

    @field_validator("field")
    @classmethod
    def _field(cls, value: str) -> str:
        if value not in ("confidence", "score"):
            raise ValueError("field must be 'confidence' or 'score'")
        return value

    @field_validator("aggregate")
    @classmethod
    def _aggregate(cls, value: str) -> str:
        if value not in ("mean", "min"):
            raise ValueError("aggregate must be 'mean' or 'min'")
        return value


class IterateArgs(Args):
    do: List[Dict[str, Any]] = Field(min_length=1, json_schema_extra=_kind("steps"))
    until: UntilArgs = Field(json_schema_extra=_kind("until"))
    max: int = Field(default=3, ge=1, le=10, json_schema_extra=_kind("int"))


def _condition_met(ctx: "RunContext", until: UntilArgs) -> Optional[float]:
    latest = ctx.state.latest_by_agent()
    values = []
    for agent in until.agents:
        contribution = latest.get(agent)
        value = getattr(contribution, until.field, None) if contribution else None
        if value is None:
            return None
        values.append(value)
    measured = sum(values) / len(values) if until.aggregate == "mean" else min(values)
    return measured


@primitive(
    "iterate_until",
    "Repeat the nested steps until the named agents' confidence or score reaches a threshold, "
    "or until the iteration limit.",
    IterateArgs,
    agent_refs=lambda a: list(a.until.agents),
    estimate_calls=lambda a, children: a.max * sum(
        REGISTRY[c.primitive].estimate_calls(c.args, c.children) for c in children
    ),
    nests_steps=True,
)
async def _iterate(ctx: "RunContext", step: ParsedStep) -> None:
    args: IterateArgs = step.args  # type: ignore[assignment]
    outer = ctx.state.iteration
    for iteration in range(1, args.max + 1):
        ctx.state.iteration = iteration
        ctx.emit("iteration_started", step=step.path, iteration=iteration)
        await run_steps(ctx, step.children)
        measured = _condition_met(ctx, args.until)
        met = measured is not None and measured >= args.until.gte
        ctx.emit(
            "iteration_completed",
            step=step.path,
            iteration=iteration,
            measured=measured,
            threshold=args.until.gte,
            met=met,
        )
        ctx.state.iterations = iteration
        if met:
            ctx.state.loop_outcome = f"converged after {iteration} iteration(s)"
            break
    else:
        ctx.state.loop_outcome = f"stopped at the {args.max}-iteration limit without converging"
    ctx.state.iteration = outer


# ── checkpoint ────────────────────────────────────────────────────────────────


class CheckpointArgs(Args):
    prompt: str = Field(
        default="Here is where the agents stand. Steer the rest of the run, or say continue.",
        json_schema_extra=_kind("text"),
    )


@primitive(
    "checkpoint",
    "Pause for the decision owner between stages. In host mode the skill shows them where things "
    "stand and their answer goes to every later agent; elsewhere the run carries on by itself.",
    CheckpointArgs,
    agent_refs=lambda a: [],
    estimate_calls=lambda a, c: 0,
    shorthand="prompt",
)
async def _checkpoint(ctx: "RunContext", step: ParsedStep) -> None:
    args: CheckpointArgs = step.args  # type: ignore[assignment]
    await ctx.checkpoint(step, args.prompt)
