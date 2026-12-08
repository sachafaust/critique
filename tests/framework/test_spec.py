"""Model registry, personas, structured parsing and flow validation."""

import pytest

from llm_critique.framework.models import ModelRegistry, ModelSpec
from llm_critique.framework.record import parse_structured
from llm_critique.framework.spec import FlowStore, estimate, to_yaml, validate_flow

from .helpers import PERSONAS, load, registry


def base_flow(**overrides):
    raw = {
        "id": "test-flow",
        "name": "Test",
        "agents": {
            "a": {"model": "fake", "role": "first"},
            "b": {"model": "fake", "persona": "elon_musk", "role": "second"},
            "judge": {"model": "fake", "role": "judge"},
        },
        "steps": [{"parallel": ["a", "b"]}, {"synthesize": "judge"}],
    }
    raw.update(overrides)
    return raw


def errors_for(raw):
    return validate_flow(raw, registry(), PERSONAS).errors


def test_registry_loads_builtin_models_and_prices():
    reg = ModelRegistry.load()
    assert {"sonnet", "opus", "haiku", "gpt", "fake"} <= set(reg.aliases())
    sonnet = reg.get("sonnet")
    assert sonnet.cost(1_000_000, 1_000_000) == pytest.approx(12.0)
    assert reg.get("sonnet-4-6").cost(1_000_000, 1_000_000) == pytest.approx(18.0)
    assert reg.get("fake").is_available()
    assert reg.get("opus").cost(1_000_000, 0) == pytest.approx(4.0)
    unpriced = ModelSpec(alias="x", provider="fake", api_id="x")
    assert unpriced.cost(10, 10) is None


def test_registry_rejects_unknown_provider_and_duplicates():
    with pytest.raises(ValueError, match="unknown provider"):
        ModelRegistry([ModelSpec(alias="x", provider="nope", api_id="x")])
    with pytest.raises(ValueError, match="Duplicate"):
        spec = ModelSpec(alias="x", provider="fake", api_id="x")
        ModelRegistry([spec, spec])


def test_personas_load_and_build_system_prompts():
    keys = PERSONAS.keys()
    assert "persona_template" not in keys
    assert len(keys) >= 10
    persona = PERSONAS.get("elon_musk")
    prompt = persona.system_prompt()
    assert persona.name in prompt


@pytest.mark.parametrize(
    "text, expected",
    [
        ("RECOMMENDATION: Go\nCONFIDENCE: 0.8", 0.8),
        ("**Recommendation:** Go\n**Confidence:** 80%", 0.8),
        ("RECOMMENDATION: Go\nCONFIDENCE: 72", 0.72),
        ("CONFIDENCE: 0.2\nlater\nCONFIDENCE: 0.9\nRECOMMENDATION: Go", 0.9),
    ],
)
def test_parse_structured_confidence_formats(text, expected):
    parsed = parse_structured(text)
    assert parsed["recommendation"] == "Go"
    assert parsed["confidence"] == pytest.approx(expected)


def test_parse_structured_missing_lines():
    parsed = parse_structured("no structure here")
    assert parsed["recommendation"] is None
    assert parsed["confidence"] is None


def test_valid_flow_and_shorthand():
    flow = load(base_flow())
    assert [s.primitive for s in flow.steps] == ["parallel", "synthesize"]
    assert flow.steps[0].args.agents == ["a", "b"]
    assert flow.steps[1].args.agent == "judge"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"steps": [{"nope": {}}]}, "unknown primitive 'nope'"),
        ({"steps": [{"single": "ghost"}]}, "unknown agent 'ghost'"),
        ({"id": "Bad Id!"}, "id:"),
        ({"steps": [{"single": "a", "parallel": ["b"]}]}, "exactly one"),
        ({"steps": [{"vote": {"agents": ["a"], "options": ["only"]}}]}, "options"),
        ({"steps": [{"single": {"agent": "a", "extra": 1}}]}, "extra"),
    ],
)
def test_validation_errors(change, message):
    errors = errors_for(base_flow(**change))
    assert any(message.lower() in e.lower() for e in errors), errors


def test_unknown_persona_and_model():
    raw = base_flow()
    raw["agents"]["a"] = {"model": "nope-model", "persona": "nobody"}
    errors = errors_for(raw)
    assert any("unknown persona 'nobody'" in e for e in errors)
    assert any("unknown model 'nope-model'" in e for e in errors)


def test_nested_agents_are_checked():
    raw = base_flow(
        steps=[
            {
                "iterate_until": {
                    "do": [{"single": "ghost"}],
                    "until": {"agents": ["a"], "gte": 0.8},
                    "max": 2,
                }
            }
        ]
    )
    assert any("unknown agent 'ghost'" in e for e in errors_for(raw))


def test_not_a_mapping():
    assert errors_for(["not", "a", "flow"]) == ["flow: must be a mapping"]


def test_estimate_counts_calls_and_cost():
    flow = load(
        base_flow(
            steps=[
                {"debate_judge": {"for": ["a"], "against": ["b"], "judge": "judge", "rounds": 2}},
                {
                    "iterate_until": {
                        "do": [{"parallel": ["a", "b"]}],
                        "until": {"agents": ["a"], "gte": 0.9},
                        "max": 3,
                    }
                },
            ]
        )
    )
    info = estimate(flow, registry())
    assert info["max_calls"] == (1 + 1) * 2 + 1 + 2 * 3
    assert info["rough_cost_usd"] == 0
    assert info["cost_complete"] is True


def test_every_builtin_flow_validates():
    store = FlowStore()
    flows = store.list()
    assert len(flows) >= 7
    for item in flows:
        raw, _ = store.load_raw(item["id"])
        report = validate_flow(raw, registry(), PERSONAS)
        assert report.ok, (item["id"], report.errors)


def test_store_save_override_and_bad_ids(tmp_path):
    store = FlowStore(tmp_path)
    raw = base_flow(id="design-debate", name="Mine")
    path = store.save(raw)
    assert path.parent == tmp_path
    listed = {f["id"]: f for f in store.list()}
    assert listed["design-debate"]["origin"] == "user"
    loaded, _ = store.load_raw("design-debate")
    assert loaded["name"] == "Mine"
    with pytest.raises(ValueError):
        store.save(base_flow(id="../escape"))
    with pytest.raises(KeyError):
        store.load_raw("../../etc/passwd")
    assert "id: design-debate" in to_yaml(raw)
