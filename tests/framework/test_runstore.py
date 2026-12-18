"""Local run history, telemetry rollups and flow suggestions."""

import json

import pytest

from llm_critique.framework.engine import run_flow_sync
from llm_critique.framework.models import ModelRegistry
from llm_critique.framework.providers import FakeProvider
from llm_critique.framework.runstore import RunStore, critique_home, question_key
from llm_critique.framework.spec import FlowStore
from llm_critique.framework.suggest import suggest_flows

from .helpers import PERSONAS, ScriptedProvider, answer, by_role, load


def _record_and_events(raw, question, providers=None):
    flow = load(raw)
    result = run_flow_sync(flow, question, ModelRegistry.load(), PERSONAS, providers=providers,
                           model_override="fake")
    record = json.loads(result.record.model_dump_json())
    events = [json.loads(e.model_dump_json()) for e in result.events]
    return result.record.run_id, record, events


@pytest.fixture
def raw_vote(tmp_path):
    raw, _ = FlowStore(tmp_path).load_raw("panel-vote")
    return raw


def test_home_defaults_and_override(tmp_path, monkeypatch):
    monkeypatch.setenv("CRITIQUE_HOME", str(tmp_path / "env-home"))
    assert critique_home() == tmp_path / "env-home"
    assert critique_home(tmp_path / "explicit") == tmp_path / "explicit"
    assert question_key("  Ship   IT? ") == question_key("ship it?")


def test_save_list_get_feedback_delete(tmp_path, raw_vote):
    store = RunStore(tmp_path)
    run_id, record, events = _record_and_events(raw_vote, "Ship it?")
    store.save(run_id, raw_vote, "Ship it?", record, events, source="cli", rehearsal=True)
    assert store.exists(run_id)
    saved = store.get(run_id)
    assert saved["events"][-1]["type"] == "run_completed" and saved["flow"]["id"] == "panel-vote"

    [summary] = store.list()
    assert summary["run_id"] == run_id and summary["rehearsal"] and summary["source"] == "cli"
    assert summary["calls"] == record["calls"] and summary["models"] == ["fake"]

    feedback = store.set_feedback(run_id, {"rating": 5, "note": "x" * 5000, "outcome_good": False})
    assert feedback["rating"] == 5 and len(feedback["note"]) == 4000 and feedback["outcome_good"] is False
    with pytest.raises(ValueError):
        store.set_feedback(run_id, {"rating": 0})
    assert store.list()[0]["feedback"]["rating"] == 5  # summary cache follows the file

    store.delete(run_id)
    assert not store.exists(run_id) and store.list() == []
    with pytest.raises(KeyError):
        store.get(run_id)


def test_decisions_group_by_question_oldest_first(tmp_path, raw_vote):
    store = RunStore(tmp_path)
    for question in ("Ship it?", "ship   it?", "Hire?"):
        run_id, record, events = _record_and_events(raw_vote, question)
        store.save(run_id, raw_vote, question, record, events, source="builder", rehearsal=True)
    decisions = {d["key"]: d for d in store.decisions()}
    ship = decisions[question_key("Ship it?")]
    assert ship["count"] == 2 and ship["flows"] == ["panel-vote"]
    assert ship["runs"][0]["started_at"] <= ship["runs"][1]["started_at"]
    assert ship["latest"]["run_id"] == ship["runs"][-1]["run_id"]


def test_stats_roll_up_models_and_personas(tmp_path, raw_vote):
    store = RunStore(tmp_path)
    run_id, record, events = _record_and_events(raw_vote, "Ship it?")
    store.save(run_id, raw_vote, "Ship it?", record, events, source="builder", rehearsal=True)
    store.set_feedback(run_id, {"rating": 3})
    stats = store.stats()
    assert stats["totals"]["runs"] == 1 and stats["totals"]["real_runs"] == 0
    flow = stats["by_flow"]["panel-vote"]
    assert flow["runs"] == 1 and flow["avg_rating"] == 3 and flow["avg_confidence"] is not None
    model = stats["by_model"]["fake"]
    assert model["calls"] == record["calls"] and model["format_rate"] == 1.0 and model["error_rate"] == 0
    assert sum(a["calls"] for a in stats["by_agent"].values()) == record["calls"]
    for agent in stats["by_agent"].values():
        assert 0 <= agent["agreement_rate"] <= 1
    assert store.stats(include_rehearsals=False)["totals"]["runs"] == 0


def test_contributions_carry_replay_detail(raw_vote):
    run_id, record, events = _record_and_events(raw_vote, "Ship it?")
    calls = record["contributions"]
    assert [c["call_index"] for c in calls] == sorted(c["call_index"] for c in calls)
    assert all(c["prompt"] and c["system_prompt"] and c["instruction"] for c in calls)
    vote_calls = [c for c in calls if c["primitive"] == "vote"]
    assert vote_calls and all(c["options"] for c in vote_calls)
    assert any(c["context_from"] for c in vote_calls)  # the vote saw the panel
    started = [e for e in events if e["type"] == "agent_started"]
    assert [e["data"]["call_index"] for e in started] == sorted(e["data"]["call_index"] for e in started)
    times = [e["t_ms"] for e in events]
    assert times == sorted(times)


def test_agent_errors_keep_their_call_index(raw_vote):
    scripted = ScriptedProvider(lambda system, prompt: RuntimeError("boom"))
    flow = load(raw_vote)
    result = run_flow_sync(flow, "Ship it?", ModelRegistry.load(), PERSONAS,
                           providers={"fake": scripted}, model_override="fake")
    errors = [e for e in result.events if e.type == "agent_error"]
    assert errors and all("call_index" in e.data and "duration_ms" in e.data for e in errors)


def test_fake_latency_is_opt_in():
    assert FakeProvider().latency == 0
    assert FakeProvider(latency=0.2).latency == 0.2


def test_suggest_flows_ranks_by_the_question(tmp_path):
    store = FlowStore(tmp_path)
    reg = ModelRegistry.load()
    vote = suggest_flows("Which of three vendors should we pick? Let the panel vote.", store, reg, PERSONAS)
    assert len(vote) == 3 and "vote" in json.dumps(vote[0]["flow"])
    assert vote[0]["score"] >= vote[-1]["score"]
    risk = suggest_flows("What are the security risks and threats of opening this API?", store, reg, PERSONAS)
    assert risk[0]["id"] in {"red-blue-team", "executive-risk-briefing"}
    vague = suggest_flows("Hmm?", store, reg, PERSONAS)
    assert len(vague) == 3 and all(s["reason"].startswith("Fits because") for s in vague)
