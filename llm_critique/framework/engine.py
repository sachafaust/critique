"""Runs a validated flow and returns a decision record plus the full event log."""

from __future__ import annotations

import asyncio
import contextvars
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .models import ModelRegistry
from .personas import PersonaLibrary
from .primitives import ParsedStep, run_steps
from .prompts import system_prompt, user_prompt
from .providers import Provider, default_providers
from .record import (
    Contribution,
    DecisionRecord,
    Event,
    PeerRanking,
    Position,
    RunResult,
    VoteResult,
    merge_frames,
    parse_frame,
    parse_ranking,
    parse_structured,
    utc_now,
)
from .spec import LoadedFlow


class BudgetExceeded(Exception):
    pass


class AwaitingAnswers(Exception):
    """Raised by a provider that cannot answer yet (host mode): stops the run without a record."""


# The call being made, for providers that need more than the prompt (host mode answers by
# call number). Each asyncio task gets its own copy, so parallel calls don't see each other's.
CURRENT_CALL: "contextvars.ContextVar[Optional[Contribution]]" = contextvars.ContextVar(
    "current_call", default=None
)


@dataclass
class RunState:
    contributions: List[Contribution] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    cost_usd: float = 0.0
    cost_complete: bool = True
    calls: int = 0
    iteration: Optional[int] = None
    iterations: Optional[int] = None
    loop_outcome: Optional[str] = None
    last_primitive: Optional[str] = None
    vote: Optional[VoteResult] = None
    peer_ranking: Optional[PeerRanking] = None

    def latest_by_agent(self) -> Dict[str, Contribution]:
        latest: Dict[str, Contribution] = {}
        for item in self.contributions:
            if item.status == "ok":
                latest[item.agent] = item
        return latest

    def latest_answers(self) -> Dict[str, Contribution]:
        """Each agent's latest answer, leaving out its peer reviews."""
        latest: Dict[str, Contribution] = {}
        for item in self.contributions:
            if item.status == "ok" and item.kind == "answer":
                latest[item.agent] = item
        return latest


class RunContext:
    def __init__(
        self,
        flow: LoadedFlow,
        question: str,
        registry: ModelRegistry,
        personas: PersonaLibrary,
        providers: Dict[str, Provider],
        model_override: Optional[str] = None,
        agent_models: Optional[Dict[str, str]] = None,
        max_cost_usd: Optional[float] = None,
        concurrency: int = 4,
        on_event: Optional[Callable[[Event], None]] = None,
        run_id: Optional[str] = None,
    ):
        self.flow = flow
        self.spec = flow.spec
        self.question = question
        self.registry = registry
        self.personas = personas
        self.providers = providers
        self.model_override = model_override
        self.agent_models = agent_models or {}
        self.max_cost_usd = (
            max_cost_usd if max_cost_usd is not None else self.spec.stop.max_cost_usd
        )
        self.max_calls = self.spec.stop.max_calls
        self.semaphore = asyncio.Semaphore(max(1, concurrency))
        self.on_event = on_event
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.state = RunState()
        self.t0 = time.perf_counter()

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 1)

    def emit(self, event_type: str, **data: Any) -> None:
        event = Event(type=event_type, run_id=self.run_id, t_ms=self.elapsed_ms(), data=data)
        self.state.events.append(event)
        if self.on_event:
            self.on_event(event)

    def context_snapshot(self) -> List[Contribution]:
        """The blackboard: each agent's latest answer, plus its latest peer review if it wrote
        one, oldest first. Without peer reviews this is the latest contribution per agent."""
        latest: Dict[Any, Contribution] = {}
        for item in self.state.contributions:
            if item.status == "ok":
                latest[(item.agent, item.kind)] = item
        return sorted(latest.values(), key=lambda c: self.state.contributions.index(c))

    def model_for(self, agent: str) -> str:
        if self.model_override:
            return self.model_override
        return self.agent_models.get(agent) or self.spec.agents[agent].model

    def _check_budget(self) -> None:
        if self.state.calls >= self.max_calls:
            raise BudgetExceeded(f"call limit of {self.max_calls} reached")
        if self.state.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(
                f"cost cap of ${self.max_cost_usd:.2f} reached (spent ${self.state.cost_usd:.4f})"
            )

    async def call(
        self,
        agent: str,
        instruction: str,
        step: ParsedStep,
        context: Optional[List[Contribution]] = None,
        options: Optional[List[str]] = None,
        labels: Optional[Dict[str, str]] = None,
        kind: str = "answer",
    ) -> Contribution:
        """Call one agent. The budget is checked before every call, as in f3ead-intel-hub."""
        agent_spec = self.spec.agents[agent]
        model = self.registry.get(self.model_for(agent))
        persona = self.personas.get(agent_spec.persona) if agent_spec.persona else None
        try:
            self._check_budget()
        except BudgetExceeded as exc:
            self.emit("budget_exceeded", agent=agent, step=step.path, reason=str(exc))
            raise
        self.state.calls += 1
        call_index = self.state.calls

        system = system_prompt(persona, agent_spec.role)
        context_items = self.context_snapshot() if context is None else context
        prompt = user_prompt(
            self.question,
            context_items,
            instruction,
            iteration=self.state.iteration,
            options=options,
            labels=labels,
            ranking=kind == "review",
            frame=agent_spec.frame,
        )
        contribution = Contribution(
            agent=agent,
            persona=agent_spec.persona,
            role=agent_spec.role,
            model=model.alias,
            step=step.path,
            primitive=step.primitive,
            iteration=self.state.iteration,
            kind=kind,
            call_index=call_index,
            started_ms=self.elapsed_ms(),
            instruction=instruction,
            context_from=[item.agent for item in context_items],
            options=list(options or []),
            labels=dict(labels or {}),
            system_prompt=system,
            prompt=prompt,
        )
        self.emit(
            "agent_started",
            agent=agent,
            persona=agent_spec.persona,
            model=model.alias,
            step=step.path,
            primitive=step.primitive,
            iteration=self.state.iteration,
            kind=kind,
            call_index=call_index,
            instruction=instruction,
            context_from=contribution.context_from,
            labels=contribution.labels,
        )
        started = time.perf_counter()
        try:
            provider = self.providers[model.provider]
            CURRENT_CALL.set(contribution)
            async with self.semaphore:
                completion = await provider.complete(
                    model,
                    system,
                    prompt,
                    agent_spec.temperature,
                    agent_spec.max_tokens or model.max_output_tokens,
                )
            parsed = parse_structured(completion.text)
            cost = (
                completion.cost_usd
                if completion.cost_usd is not None
                else model.cost(completion.input_tokens, completion.output_tokens)
            )
            contribution = contribution.model_copy(
                update={
                    "text": completion.text,
                    "input_tokens": completion.input_tokens,
                    "output_tokens": completion.output_tokens,
                    "cost_usd": cost,
                    "route": completion.route
                    or ("key" if model.api_key_env else model.provider),
                    "ranking": parse_ranking(completion.text, contribution.labels)
                    if kind == "review"
                    else [],
                    "frame": parse_frame(completion.text),
                    **parsed,
                }
            )
            if cost is None:
                self.state.cost_complete = False
            else:
                self.state.cost_usd += cost
        except AwaitingAnswers:
            raise
        except Exception as exc:  # provider failures are recorded, the flow continues
            contribution = contribution.model_copy(
                update={"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            )
        contribution.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        self.state.contributions.append(contribution)
        if contribution.status == "ok":
            self.emit(
                "agent_completed",
                call_index=call_index,
                agent=agent,
                model=model.alias,
                step=step.path,
                iteration=contribution.iteration,
                recommendation=contribution.recommendation,
                confidence=contribution.confidence,
                score=contribution.score,
                vote=contribution.vote,
                kind=contribution.kind,
                ranking=contribution.ranking,
                frame=contribution.frame.model_dump() if contribution.frame else None,
                input_tokens=contribution.input_tokens,
                output_tokens=contribution.output_tokens,
                cost_usd=contribution.cost_usd,
                route=contribution.route,
                duration_ms=contribution.duration_ms,
                text=contribution.text,
            )
        else:
            self.emit(
                "agent_error",
                call_index=call_index,
                agent=agent,
                step=step.path,
                error=contribution.error,
                duration_ms=contribution.duration_ms,
            )
        return contribution


def _build_record(ctx: RunContext, stop_reason: str, started_at: str, elapsed_ms: float):
    state = ctx.state
    ok = [c for c in state.contributions if c.status == "ok"]
    answers = state.latest_answers()
    positions = [
        Position(
            agent=c.agent,
            persona=c.persona,
            model=c.model,
            recommendation=c.recommendation,
            confidence=c.confidence,
            score=c.score,
        )
        for c in sorted(answers.values(), key=lambda c: state.contributions.index(c))
    ]
    record = DecisionRecord(
        run_id=ctx.run_id,
        flow_id=ctx.spec.id,
        question=ctx.question,
        positions=positions,
        stop_reason=stop_reason,
        iterations=state.iterations,
        calls=state.calls,
        errors=sum(1 for c in state.contributions if c.status == "error"),
        input_tokens=sum(c.input_tokens for c in state.contributions),
        output_tokens=sum(c.output_tokens for c in state.contributions),
        cost_usd=round(state.cost_usd, 6),
        cost_complete=state.cost_complete,
        duration_ms=round(elapsed_ms, 1),
        started_at=started_at,
        finished_at=utc_now(),
        contributions=list(state.contributions),
        peer_ranking=state.peer_ranking,
        frame=merge_frames(state.contributions),
    )
    if state.last_primitive == "vote" and state.vote is not None:
        vote = state.vote
        record.vote = vote
        record.recommendation = vote.winner
        total = sum(vote.tally.values())
        if vote.winner and total:
            record.confidence = round(vote.tally[vote.winner] / total, 3)
        record.decided_by = "vote"
        if vote.tie_broken_by:
            record.decided_by += f" (tie broken by {vote.tie_broken_by})"
        record.rationale = ", ".join(f"{k}: {v:g}" for k, v in vote.tally.items())
        record.dissent = [
            p for p in positions if vote.votes.get(p.agent) not in (None, vote.winner)
        ]
    elif (
        state.last_primitive == "peer_review"
        and state.peer_ranking is not None
        and state.peer_ranking.leader in answers
    ):
        # A flow that ends on a peer review goes with the answer its peers ranked best.
        ranking = state.peer_ranking
        best = answers[ranking.leader]  # type: ignore[index]
        record.recommendation = best.recommendation
        record.confidence = best.confidence
        record.decided_by = f"peer review (ranked best: {best.agent})"
        record.rationale = "\n".join(
            f"{i}. {entry.agent}: average rank {entry.average_rank:.2f} from "
            f"{entry.rankings} reviewer(s)"
            for i, entry in enumerate(ranking.ranking, 1)
            if entry.average_rank is not None
        )
        record.dissent = [
            p for p in positions if p.recommendation and best.recommendation
            and p.recommendation.strip().lower() != best.recommendation.strip().lower()
        ]
    elif ok:
        final = ok[-1]
        record.recommendation = final.recommendation
        record.confidence = final.confidence
        record.decided_by = final.agent
        record.rationale = final.text
    if state.loop_outcome and stop_reason == "completed":
        record.stop_reason = f"completed; loop {state.loop_outcome}"
    return record


async def run_flow(
    flow: LoadedFlow,
    question: str,
    registry: Optional[ModelRegistry] = None,
    personas: Optional[PersonaLibrary] = None,
    providers: Optional[Dict[str, Provider]] = None,
    model_override: Optional[str] = None,
    agent_models: Optional[Dict[str, str]] = None,
    max_cost_usd: Optional[float] = None,
    concurrency: int = 4,
    on_event: Optional[Callable[[Event], None]] = None,
    run_id: Optional[str] = None,
) -> RunResult:
    registry = registry or ModelRegistry.load()
    personas = personas or PersonaLibrary()
    for alias in [model_override, *(agent_models or {}).values()]:
        if alias and not registry.has(alias):
            raise KeyError(f"Unknown model '{alias}'")
    ctx = RunContext(
        flow,
        question,
        registry,
        personas,
        providers or default_providers(),
        model_override=model_override,
        agent_models=agent_models,
        max_cost_usd=max_cost_usd,
        concurrency=concurrency,
        on_event=on_event,
        run_id=run_id,
    )
    started_at = utc_now()
    started = time.perf_counter()
    ctx.emit("run_started", flow=flow.spec.id, question=question, model_override=model_override)
    stop_reason = "completed"
    try:
        await run_steps(ctx, flow.steps)
    except AwaitingAnswers:
        raise
    except BudgetExceeded as exc:
        stop_reason = f"budget_exceeded: {exc}"
    except Exception as exc:  # unexpected engine failure: keep what ran
        stop_reason = f"error: {type(exc).__name__}: {exc}"
    record = _build_record(ctx, stop_reason, started_at, (time.perf_counter() - started) * 1000)
    ctx.emit(
        "run_completed",
        stop_reason=record.stop_reason,
        recommendation=record.recommendation,
        confidence=record.confidence,
        cost_usd=record.cost_usd,
        calls=record.calls,
        duration_ms=record.duration_ms,
    )
    return RunResult(record=record, events=list(ctx.state.events))


def run_flow_sync(*args: Any, **kwargs: Any) -> RunResult:
    return asyncio.run(run_flow(*args, **kwargs))
