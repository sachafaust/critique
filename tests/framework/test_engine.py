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
