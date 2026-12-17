"""Running flows: every primitive, loops, votes, budgets and errors, all offline."""

import pytest

from llm_critique.framework.engine import run_flow_sync
from llm_critique.framework.providers import FakeProvider, ProviderError
from llm_critique.framework.spec import FlowStore, validate_flow
from llm_critique.framework.compare import compare_flows_sync, summary_rows

from .helpers import PERSONAS, ScriptedProvider, answer, by_role, load, providers, registry


def flow(steps, agents=None, stop=None):
    raw = {
        "id": "t",
        "name": "t",
        "agents": agents
        or {
            "a": {"model": "fake", "role": "alpha"},
            "b": {"model": "fake", "role": "beta"},
            "c": {"model": "fake", "role": "gamma"},
            "judge": {"model": "fake", "role": "judge"},
        },
        "steps": steps,
    }
    if stop:
        raw["stop"] = stop
    return load(raw)


def run(loaded, provider=None, **kwargs):
    return run_flow_sync(
        loaded, "Should we ship?", registry(), PERSONAS, providers(provider), **kwargs
    )


def test_single_and_record_fields():
    result = run(flow([{"single": "a"}]))
    record = result.record
    assert record.stop_reason == "completed"
    assert record.calls == 1
    assert record.decided_by == "a"
    assert record.recommendation
    types = [e.type for e in result.events]
    assert types[0] == "run_started" and types[-1] == "run_completed"
    assert "agent_started" in types and "agent_completed" in types


def test_sequential_agents_see_earlier_contributions():
    provider = ScriptedProvider(lambda s, p: answer("Go", 0.7))
    run(flow([{"sequential": ["a", "b"]}]), provider)
    first, second = provider.calls
    assert "Contributions so far" not in first["prompt"]
    assert "Contributions so far" in second["prompt"]
    assert "Your role in this flow: beta" in second["system"]


def test_parallel_then_synthesize_decides_by_synthesizer():
    provider = ScriptedProvider(
        by_role(
            {"alpha": answer("Go", 0.6), "beta": answer("Wait", 0.6), "judge": answer("Go", 0.9)}
        )
    )
    record = run(flow([{"parallel": ["a", "b"]}, {"synthesize": "judge"}]), provider).record
    assert record.decided_by == "judge"
    assert record.recommendation == "Go"
    assert record.confidence == pytest.approx(0.9)
    assert {p.agent for p in record.positions} == {"a", "b", "judge"}


def test_debate_rounds_and_judge():
    steps = [{"debate_judge": {"for": ["a"], "against": ["b"], "judge": "judge", "rounds": 2}}]
    record = run(flow(steps)).record
    assert record.calls == 5
    assert record.decided_by == "judge"


def test_vote_majority_and_dissent():
    provider = ScriptedProvider(
        by_role(
            {
                "alpha": answer("ship", 0.8, vote="ship"),
                "beta": answer("ship", 0.6, vote="ship"),
                "gamma": answer("hold", 0.9, vote="hold"),
            }
        )
    )
    steps = [{"vote": {"agents": ["a", "b", "c"], "options": ["ship", "hold"]}}]
    record = run(flow(steps), provider).record
    assert record.recommendation == "ship"
    assert record.vote.winner == "ship"
    assert [d.agent for d in record.dissent] == ["c"]


def test_vote_confidence_weighted_and_tie_break():
    votes = {
        "alpha": answer("ship", 0.9, vote="ship"),
        "beta": answer("hold", 0.4, vote="hold"),
        "judge": answer("hold", 0.7, vote="hold"),
    }
    weighted = [
        {
            "vote": {
                "agents": ["a", "b"],
                "options": ["ship", "hold"],
                "method": "confidence_weighted",
            }
        }
    ]
    record = run(flow(weighted), ScriptedProvider(by_role(votes))).record
    assert record.recommendation == "ship"

    tie = [{"vote": {"agents": ["a", "b"], "options": ["ship", "hold"], "tie_break": "judge"}}]
    record = run(flow(tie), ScriptedProvider(by_role(votes))).record
    assert record.recommendation == "hold"
    assert record.calls == 3


def test_iterate_until_converges_with_fake_model():
    steps = [
        {
            "iterate_until": {
                "do": [{"sequential": ["a", "b"]}],
                "until": {"agents": ["b"], "gte": 0.8},
                "max": 5,
            }
        }
    ]
    result = run(flow(steps))
    assert 1 < result.record.iterations < 5
    assert any(e.type == "iteration_completed" and e.data["met"] for e in result.events)


def test_iterate_until_stops_at_max():
    provider = ScriptedProvider(lambda s, p: answer("Maybe", 0.3))
    steps = [
        {
            "iterate_until": {
                "do": [{"single": "a"}],
                "until": {"agents": ["a"], "gte": 0.9},
                "max": 3,
            }
        }
    ]
    record = run(flow(steps), provider).record
    assert record.iterations == 3
    assert record.calls == 3
    assert "Iteration: 3" in provider.calls[-1]["prompt"]


def test_budget_max_calls():
    steps = [{"sequential": ["a", "b", "c"]}]
    record = run(flow(steps, stop={"max_calls": 2})).record
    assert record.calls == 2
    assert record.stop_reason.startswith("budget_exceeded")


def test_budget_cost_cap():
    agents = {"a": {"model": "paid-fake"}, "b": {"model": "paid-fake"}}
    loaded = load(
        {"id": "t", "name": "t", "agents": agents, "steps": [{"sequential": ["a", "b"]}]},
        registry(),
    )
    record = run(loaded, max_cost_usd=0.01).record
    assert record.calls == 1
    assert record.cost_usd > 0.01
    assert record.stop_reason.startswith("budget_exceeded")


def test_provider_error_is_recorded_and_flow_continues():
    def pick(system, prompt):
        if "alpha" in system:
            return ProviderError("boom")
        return answer("Go", 0.8)

    steps = [{"parallel": ["a", "b"]}, {"synthesize": "judge"}]
    record = run(flow(steps), ScriptedProvider(pick)).record
    assert record.stop_reason == "completed"
    assert record.errors == 1
    failed = [c for c in record.contributions if c.status == "error"]
    assert failed[0].agent == "a" and "boom" in failed[0].error
    assert record.decided_by == "judge"


def test_model_override_and_agent_models():
    provider = ScriptedProvider(lambda s, p: answer("Go", 0.8))
    agents = {"a": {"model": "sonnet"}, "b": {"model": "opus"}}
    loaded = load({"id": "t", "name": "t", "agents": agents, "steps": [{"parallel": ["a", "b"]}]})
    run(loaded, provider, model_override="fake")
    assert {c["model"] for c in provider.calls} == {"fake"}
    with pytest.raises(KeyError):
        run(loaded, provider, model_override="not-a-model")


@pytest.mark.parametrize("flow_id", [f["id"] for f in FlowStore().list()])
def test_builtin_flows_run_offline(flow_id):
    raw, _ = FlowStore().load_raw(flow_id)
    loaded = validate_flow(raw, registry(), PERSONAS).flow
    record = run(loaded, FakeProvider(), model_override="fake").record
    assert record.stop_reason.startswith("completed"), record.stop_reason
    assert record.recommendation
    assert not record.errors


def test_compare_flows():
    store = FlowStore()
    flows = [
        validate_flow(store.load_raw(i)[0], registry(), PERSONAS).flow
        for i in ("design-debate", "panel-vote")
    ]
    results = compare_flows_sync(
        flows, "Ship it?", registry(), PERSONAS, providers(), model_override="fake"
    )
    rows = summary_rows(results)
    assert [r["flow"] for r in rows] == ["design-debate", "panel-vote"]


# ── blind peer review ─────────────────────────────────────────────────────────


def test_parse_ranking_reads_the_last_ranking_line():
    from llm_critique.framework.record import parse_ranking

    labels = {"a": "Response A", "b": "Response B", "c": "Response C"}
    text = "I compared Response A and Response C.\nRANKING: Response C > Response A > Response B\nRECOMMENDATION: Go"
    assert parse_ranking(text, labels) == ["c", "a", "b"]
    numbered = "Thoughts on Response B.\nFINAL RANKING:\n1. Response B\n2. Response B\n3. Response Z\n4. Response A"
    assert parse_ranking(numbered, labels) == ["b", "a"]
    assert parse_ranking("No ranking here, Response A is fine.", labels) == []


def test_aggregate_rankings_average_place_and_first_places():
    from llm_critique.framework.primitives import aggregate_rankings
    from llm_critique.framework.record import Contribution

    def review(agent, ranking, status="ok"):
        return Contribution(agent=agent, model="fake", step="steps[1]", primitive="peer_review",
                            kind="review", status=status, ranking=ranking)

    labels = {"a": "Response A", "b": "Response B"}
    result = aggregate_rankings("steps[1]", ["a", "b", "c", "d"], ["a", "b"], labels,
                                [review("a", ["b", "a"]), review("b", ["b", "a"]), review("c", []),
                                 review("d", ["a", "b"], status="error")])
    assert set(result.by_reviewer) == {"a", "b"}
    assert result.leader == "b"
    first = result.ranking[0]
    assert first.agent == "b" and first.average_rank == 1.0 and first.first_places == 2 and first.rankings == 2
    assert result.ranking[1].average_rank == 2.0


def ranking_reviewer(order):
    """Members answer; in review each ranks the labels in the given agent order."""

    def respond(system, prompt):
        if "Responses to review" not in prompt:
            return answer("Ship" if "alpha" in system else "Wait", 0.7)
        labels = {}
        for line in prompt.splitlines():
            if line.startswith("### Response "):
                labels[line.split()[2]] = line
        letters = sorted(labels)
        return "Response A is thinner.\nRANKING: " + " > ".join(f"Response {letters[i]}" for i in order) + "\nRECOMMENDATION: Ship\nCONFIDENCE: 0.6"

    return respond


def test_peer_review_is_blind_and_feeds_the_synthesizer():
    provider = ScriptedProvider(ranking_reviewer([1, 0, 2]))
    result = run(flow([{"parallel": ["a", "b", "c"]}, {"peer_review": ["a", "b", "c"]}, {"synthesize": "judge"}]), provider)
    record = result.record
    reviews = [c for c in provider.calls[3:6]]
    for call in reviews:
        assert "Responses to review" in call["prompt"]
        assert "RANKING" in call["prompt"]
        # blind: the reviewer sees labels, not the authors' names or roles
        assert "### a" not in call["prompt"] and "beta" not in call["prompt"].split("Responses to review")[1]
    assert record.peer_ranking is not None
    assert len(record.peer_ranking.by_reviewer) == 3
    assert all(len(r) == 3 for r in record.peer_ranking.by_reviewer.values())
    assert record.peer_ranking.leader == record.peer_ranking.ranking[0].agent
    chair = provider.calls[-1]["prompt"]
    assert "peer review" in chair and "Response A = " in chair
    kinds = [c.kind for c in record.contributions]
    assert kinds.count("review") == 3
    # positions come from answers, not from reviews
    assert len(record.positions) == 4
    events = [e.type for e in result.events]
    assert "ranking_tallied" in events
    done = [e for e in result.events if e.type == "agent_completed" and e.data.get("kind") == "review"]
    assert len(done) == 3 and all(e.data["ranking"] for e in done)


def test_flow_ending_on_peer_review_goes_with_the_best_ranked_answer():
    provider = ScriptedProvider(ranking_reviewer([2, 1, 0]))
    record = run(flow([{"parallel": ["a", "b", "c"]}, {"peer_review": {"agents": ["a", "b", "c"]}}]), provider).record
    leader = record.peer_ranking.leader
    assert record.decided_by.startswith("peer review") and leader in record.decided_by
    assert "average" in record.rationale.lower() or "ranked" in record.rationale.lower()


def test_council_runs_offline_with_a_peer_ranking():
    raw, _ = FlowStore().load_raw("council")
    record = run(validate_flow(raw, registry(), PERSONAS).flow, FakeProvider(), model_override="fake").record
    assert record.stop_reason == "completed"
    assert record.peer_ranking and len(record.peer_ranking.ranking) == 3
    assert record.decided_by == "chair"


# ── decision frames (eigenquestion) ──────────────────────────────────────────

FRAME_TEXT = """Here is the frame.

**EIGENQUESTION:** Consistency vs Comprehensiveness
AXIS_X: Uneven | Consistent
AXIS_Y: Narrow | Comprehensive
QUADRANTS: Sprawling catalogue | Trusted reference | Side project | Sharp niche
CURRENT: Sprawling catalogue
TARGET: top right
RESOLUTION: Sequence: consistency for two quarters, then breadth
CASCADE: what to fund first; what to stop doing
SCOPE: in: several owners, hard to reverse
GATES: orthogonal pass, real tradeoff pass, cascade fail
RECOMMENDATION: Consistency first
CONFIDENCE: 0.7"""


def test_parse_frame_reads_every_line():
    from llm_critique.framework.record import parse_frame

    frame = parse_frame(FRAME_TEXT)
    assert frame.question == "Consistency vs Comprehensiveness"
    assert frame.poles == ["Consistency", "Comprehensiveness"]
    assert frame.x_axis == ["Uneven", "Consistent"] and frame.y_axis == ["Narrow", "Comprehensive"]
    assert frame.quadrants["tr"] == "Trusted reference"
    assert frame.current == "tl"  # matched by the quadrant's label
    assert frame.target == "tr"
    assert frame.resolution_type == "sequence"
    assert frame.resolution == "consistency for two quarters, then breadth"
    assert frame.cascade == ["what to fund first", "what to stop doing"]
    assert frame.scope == "in" and frame.scope_reason == "several owners, hard to reverse"
    assert frame.gates == {"orthogonal": True, "real tradeoff": True, "cascade": False}
    assert parse_frame("RECOMMENDATION: go\nCONFIDENCE: 0.6") is None


def test_parse_frame_one_dimensional_and_forced_pick():
    from llm_critique.framework.record import parse_frame

    frame = parse_frame("EIGENQUESTION: Commit versus Adapt\nRESOLUTION: forced pick: Commit, review in 90 days")
    assert frame.poles == ["Commit", "Adapt"] and not frame.y_axis
    assert frame.resolution_type == "forced_pick"


def test_frame_contract_only_for_agents_that_ask_for_it():
    from llm_critique.framework.prompts import FRAME_CONTRACT, user_prompt
    from llm_critique.framework.providers import FRAME_ASK

    assert FRAME_ASK in FRAME_CONTRACT
    assert FRAME_ASK in user_prompt("q", [], "do it", frame=True)
    assert "EIGENQUESTION" not in user_prompt("q", [], "do it")


EIGEN_FLOWS = ["eigenquestion-explode", "eigenquestion-stances", "eigenquestion-gated",
               "eigenquestion-debate"]


@pytest.mark.parametrize("flow_id", EIGEN_FLOWS)
def test_eigenquestion_flows_end_with_a_2x2(flow_id):
    raw, _ = FlowStore().load_raw(flow_id)
    loaded = validate_flow(raw, registry(), PERSONAS).flow
    record = run(loaded, FakeProvider(), model_override="fake").record
    frame = record.frame
    assert frame and frame.question and " vs " in frame.question
    assert len(frame.quadrants) == 4 and frame.current in frame.quadrants
    assert frame.resolution_type in ("prioritize", "sequence", "forced_pick")
    assert record.decided_by == "chair"
    # Only agents asked for a frame write one, even when earlier frames are in their context.
    framed = {c.agent for c in record.contributions if c.frame}
    assert framed == {name for name, a in loaded.spec.agents.items() if a.frame}


def test_gated_eigenquestion_loop_passes_every_test_by_the_end():
    raw, _ = FlowStore().load_raw("eigenquestion-gated")
    record = run(validate_flow(raw, registry(), PERSONAS).flow, FakeProvider(), model_override="fake").record
    first_round = [c for c in record.contributions if c.agent.startswith("gate_") and c.iteration == 1]
    assert any(not all(c.frame.gates.values()) for c in first_round)
    assert record.frame.gates and all(record.frame.gates.values())
    assert "loop" in record.stop_reason
