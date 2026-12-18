"""Export saved runs as OpenTelemetry traces (OTLP/JSON), with no SDK to install.

Each run becomes one trace, laid out the way the OpenTelemetry GenAI semantic conventions lay
out an agent workflow:

    invoke_workflow <flow>          the whole run (gen_ai.conversation.id = run id)
      <primitive> <step path>       one step of the flow (and one round, in a loop)
        invoke_agent <agent>        one agent call: model, provider, tokens, cost, status

Trace and span ids are derived from the run id, so exporting the same run twice gives the same
ids and a backend can de-duplicate. Content (the question, prompts, answers, recommendation) is
left out unless you ask for it, as the conventions advise: set
OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=SPAN_ONLY (or pass content=True). Who ran it (the
local user name) never goes into a trace.

Send to any OTLP/HTTP endpoint that takes JSON (an OpenTelemetry Collector on :4318, Langfuse,
Phoenix, MLflow, Jaeger, Grafana Tempo...) or write the JSON to a file.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_URL = "https://opentelemetry.io/schemas/1.37.0"
SCOPE = {"name": "llm_critique.framework", "version": "0.1.0"}

KIND_INTERNAL = 1
KIND_CLIENT = 3
STATUS_OK = 1
STATUS_ERROR = 2

# critique's provider names -> gen_ai.provider.name values from the conventions.
PROVIDER_NAMES = {
    "anthropic": "anthropic",
    "claude_code": "anthropic",
    "openai": "openai",
    "codex": "openai",
    "google": "gcp.gemini",
    "openai_compatible": "openai",
    "fake": "critique.fake",
    "host": "critique.host",
}

CONTENT_MODES = ("NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT")


def capture_content(explicit: Optional[bool] = None, env: Optional[Dict[str, str]] = None) -> bool:
    """Whether prompts and answers go into spans. Off unless asked."""
    if explicit is not None:
        return explicit
    env = os.environ if env is None else env
    mode = (env.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT") or "").strip().upper()
    if mode in ("TRUE", "1"):
        return True
    return mode in ("SPAN_ONLY", "SPAN_AND_EVENT")


def _hex(seed: str, length: int) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:length]


def trace_id_for(run_id: str) -> str:
    return _hex(f"critique-trace|{run_id}", 32)


def _span_id(run_id: str, key: str) -> str:
    return _hex(f"critique-span|{run_id}|{key}", 16)


def _nanos(iso: str) -> Optional[int]:
    if not iso:
        return None
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    return int(moment.timestamp() * 1_000_000) * 1000


def _value(value: Any) -> Dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_value(v) for v in value]}}
    return {"stringValue": str(value)}


def _attrs(values: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"key": k, "value": _value(v)} for k, v in values.items()
            if v is not None and v != "" and v != []]


def _provider_of(alias: str, registry: Any) -> Tuple[Optional[str], Optional[str]]:
    """(provider, api model id) for a model alias, from the registry when there is one."""
    if registry is not None:
        try:
            spec = registry.get(alias)
            return spec.provider, spec.api_id
        except KeyError:
            pass
    lowered = (alias or "").lower()
    for hint, provider in (("claude", "anthropic"), ("opus", "anthropic"), ("sonnet", "anthropic"),
                           ("haiku", "anthropic"), ("gpt", "openai"), ("o3", "openai"),
                           ("gemini", "google"), ("fake", "fake"), ("host", "host")):
        if hint in lowered:
            return provider, alias
    return None, alias


def _messages(contribution: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if contribution.get("system_prompt"):
        out["gen_ai.system_instructions"] = json.dumps(
            [{"type": "text", "content": contribution["system_prompt"]}], ensure_ascii=False)
    if contribution.get("prompt"):
        out["gen_ai.input.messages"] = json.dumps(
            [{"role": "user", "parts": [{"type": "text", "content": contribution["prompt"]}]}],
            ensure_ascii=False)
    if contribution.get("text"):
        out["gen_ai.output.messages"] = json.dumps(
            [{"role": "assistant", "parts": [{"type": "text", "content": contribution["text"]}],
              "finish_reason": "stop"}], ensure_ascii=False)
    return out


def _span(trace_id: str, span_id: str, parent: Optional[str], name: str, kind: int,
          start: int, end: int, attributes: Dict[str, Any], error: Optional[str] = None,
          events: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    span: Dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": kind,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(max(end, start)),
        "attributes": _attrs(attributes),
        "status": {"code": STATUS_ERROR, "message": error[:500]} if error else {"code": STATUS_OK},
    }
    if parent:
        span["parentSpanId"] = parent
    if events:
        span["events"] = events
    return span


_EVENT_TYPES = ("vote_tallied", "ranking_tallied", "iteration_completed", "iteration_started",
                "checkpoint_passed", "run_completed")


def run_spans(data: Dict[str, Any], registry: Any = None,
              content: Optional[bool] = None) -> List[Dict[str, Any]]:
    """The spans for one saved run (as RunStore.get returns it)."""
    record = data.get("record") or {}
    run_id = data.get("run_id") or record.get("run_id") or "run_unknown"
    with_content = capture_content(content)
    trace_id = trace_id_for(run_id)
    started = _nanos(record.get("started_at", "")) or _nanos(data.get("saved_at", "")) or 0
    total_ms = float(record.get("duration_ms") or 0.0)
    ended = _nanos(record.get("finished_at", "")) or started + int(total_ms * 1_000_000)
    flow = data.get("flow") or {}
    flow_id = record.get("flow_id") or flow.get("id") or "flow"
    decision = data.get("decision") or {}
    outcome = decision.get("outcome") or {}
    frame = record.get("frame") or {}
    host_mode = record.get("mode") == "host"

    root_id = _span_id(run_id, "root")
    root_attrs: Dict[str, Any] = {
        "gen_ai.operation.name": "invoke_workflow",
        "gen_ai.workflow.name": flow_id,
        "gen_ai.conversation.id": run_id,
        "gen_ai.usage.input_tokens": int(record.get("input_tokens") or 0),
        "gen_ai.usage.output_tokens": int(record.get("output_tokens") or 0),
        "critique.run_id": run_id,
        "critique.flow.id": flow_id,
        "critique.flow.name": flow.get("name"),
        "critique.mode": record.get("mode") or "engine",
        "critique.source": data.get("source"),
        "critique.rehearsal": bool(data.get("rehearsal")),
        "critique.calls": int(record.get("calls") or 0),
        "critique.errors": int(record.get("errors") or 0),
        "critique.cost_usd": float(record.get("cost_usd") or 0.0),
        "critique.cost_complete": bool(record.get("cost_complete", True)),
        "critique.confidence": record.get("confidence"),
        "critique.decided_by": record.get("decided_by"),
        "critique.stop_reason": record.get("stop_reason"),
        "critique.iterations": record.get("iterations"),
        "critique.decision.status": decision.get("status") or "proposed",
        "critique.decision.outcome": outcome.get("result"),
        "critique.decision.outcome_source": outcome.get("source"),
        "critique.decision.review_by": decision.get("review_by"),
        "critique.decision.superseded_by": decision.get("superseded_by"),
        "critique.record_sha256": data.get("record_sha256"),
        "critique.frame.resolution_type": frame.get("resolution_type"),
        "critique.style": record.get("style"),
        "critique.profile.name": (record.get("profile") or {}).get("name"),
        "critique.profile.fingerprint": (record.get("profile") or {}).get("fingerprint"),
        "critique.delegation": (record.get("delegation") or {}).get("level"),
        "critique.checkpoints": len(record.get("checkpoints") or []),
    }
    if with_content:
        root_attrs.update({
            "critique.question": data.get("question") or record.get("question"),
            "critique.recommendation": record.get("recommendation"),
            "critique.rationale": record.get("rationale"),
            "critique.frame.eigenquestion": frame.get("question"),
            "critique.decision.expected_outcome": decision.get("expected_outcome"),
            "critique.decision.outcome_note": outcome.get("note"),
        })

    events = []
    for event in data.get("events") or []:
        if event.get("type") not in _EVENT_TYPES:
            continue
        at = started + int(float(event.get("t_ms") or 0.0) * 1_000_000)
        payload = event.get("data") or {}
        attrs = {k: v for k, v in payload.items()
                 if isinstance(v, (str, int, float, bool)) and (with_content or k in (
                     "iteration", "winner", "tie", "stop_reason", "calls", "errors", "step",
                     "checkpoint_index", "mode"))}
        events.append({"timeUnixNano": str(at), "name": f"critique.{event['type']}",
                       "attributes": _attrs(attrs)})

    spans = [_span(trace_id, root_id, None, f"invoke_workflow {flow_id}", KIND_INTERNAL,
                   started, ended, root_attrs,
                   error=None if not record.get("errors") or record.get("recommendation")
                   else "run finished with errors", events=events)]

    # One span per (step, round), spanning the calls inside it.
    groups: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
    for contribution in record.get("contributions") or []:
        key = (contribution.get("step") or "step", contribution.get("iteration"))
        groups.setdefault(key, []).append(contribution)

    def offset(ms: float) -> int:
        return started + int(float(ms or 0.0) * 1_000_000)

    for index, ((step, iteration), calls) in enumerate(groups.items()):
        step_key = f"step|{step}|{iteration}"
        step_id = _span_id(run_id, step_key)
        step_start = min(offset(c.get("started_ms")) for c in calls)
        step_end = max(offset((c.get("started_ms") or 0) + (c.get("duration_ms") or 0))
                       for c in calls)
        step_name = (f"{calls[0].get('primitive') or 'step'} {step}"
                     + (f" round {iteration}" if iteration else ""))
        spans.append(_span(trace_id, step_id, root_id, step_name, KIND_INTERNAL, step_start,
                           step_end, {
                               "critique.step": step,
                               "critique.primitive": calls[0].get("primitive"),
                               "critique.iteration": iteration,
                               "critique.step_index": index,
                               "critique.calls": len(calls),
                               "gen_ai.usage.input_tokens": sum(int(c.get("input_tokens") or 0)
                                                                for c in calls),
                               "gen_ai.usage.output_tokens": sum(int(c.get("output_tokens") or 0)
                                                                 for c in calls),
                           },
                           error="a call in this step failed"
                           if any(c.get("status") == "error" for c in calls) else None))
        for contribution in calls:
            agent = contribution.get("agent") or "agent"
            alias = contribution.get("model") or ""
            provider, api_id = _provider_of(alias, registry)
            if host_mode:
                provider = "host"
            start = offset(contribution.get("started_ms"))
            end = start + int(float(contribution.get("duration_ms") or 0.0) * 1_000_000)
            attrs: Dict[str, Any] = {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": agent,
                "gen_ai.agent.id": f"{run_id}:{agent}",
                "gen_ai.conversation.id": run_id,
                "gen_ai.provider.name": PROVIDER_NAMES.get(provider or "", provider),
                "gen_ai.request.model": api_id or alias,
                "gen_ai.usage.input_tokens": int(contribution.get("input_tokens") or 0),
                "gen_ai.usage.output_tokens": int(contribution.get("output_tokens") or 0),
                "critique.model_alias": alias,
                "critique.persona": contribution.get("persona"),
                "critique.route": contribution.get("route"),
                "critique.kind": contribution.get("kind"),
                "critique.call_index": contribution.get("call_index"),
                "critique.status": contribution.get("status"),
                "critique.confidence": contribution.get("confidence"),
                "critique.score": contribution.get("score"),
                "critique.cost_usd": contribution.get("cost_usd"),
                "critique.context_from": contribution.get("context_from") or None,
                "critique.wrote_frame": bool(contribution.get("frame")),
            }
            if with_content:
                attrs.update({
                    "critique.role": contribution.get("role"),
                    "critique.recommendation": contribution.get("recommendation"),
                    "critique.vote": contribution.get("vote"),
                })
                attrs.update(_messages(contribution))
            kind = KIND_INTERNAL if host_mode or provider in ("fake", "host") else KIND_CLIENT
            spans.append(_span(
                trace_id, _span_id(run_id, f"call|{contribution.get('call_index')}|{agent}"),
                step_id, f"invoke_agent {agent}", kind, start, end, attrs,
                error=(contribution.get("error") or "call failed")
                if contribution.get("status") == "error" else None))
    return spans


def resource_attributes(data: Dict[str, Any]) -> Dict[str, Any]:
    session = data.get("session") or {}
    return {
        "service.name": os.environ.get("OTEL_SERVICE_NAME") or "critique",
        "service.version": SCOPE["version"],
        "telemetry.sdk.name": "critique-otlp-json",
        "telemetry.sdk.language": "python",
        "critique.harness": session.get("harness"),
        "critique.session.id": session.get("session_id"),
        "critique.session.label": session.get("label"),
        "critique.project": session.get("project"),
    }


def to_otlp(runs: Iterable[Dict[str, Any]], registry: Any = None,
            content: Optional[bool] = None) -> Dict[str, Any]:
    """An OTLP ExportTraceServiceRequest (JSON form) for one or more saved runs."""
    by_resource: Dict[str, Dict[str, Any]] = {}
    for data in runs:
        resource = resource_attributes(data)
        key = json.dumps(resource, sort_keys=True, default=str)
        entry = by_resource.setdefault(key, {
            "resource": {"attributes": _attrs(resource)},
            "scopeSpans": [{"scope": dict(SCOPE), "spans": []}],
            "schemaUrl": SCHEMA_URL,
        })
        entry["scopeSpans"][0]["spans"].extend(run_spans(data, registry, content))
    return {"resourceSpans": list(by_resource.values())}


def endpoint_from_env(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    env = os.environ if env is None else env
    traces = env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if traces:
        return traces
    base = env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    return traces_url(base) if base else None


def traces_url(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    return endpoint if endpoint.endswith("/v1/traces") else endpoint + "/v1/traces"


def headers_from_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """OTEL_EXPORTER_OTLP_HEADERS / ..._TRACES_HEADERS: "key=value,key2=value2", URL-encoded."""
    env = os.environ if env is None else env
    raw = env.get("OTEL_EXPORTER_OTLP_TRACES_HEADERS") or env.get("OTEL_EXPORTER_OTLP_HEADERS")
    out: Dict[str, str] = {}
    for part in (raw or "").split(","):
        if "=" in part:
            key, value = part.split("=", 1)
            out[urllib.parse.unquote(key.strip())] = urllib.parse.unquote(value.strip())
    return out


def send(payload: Dict[str, Any], endpoint: str, headers: Optional[Dict[str, str]] = None,
         timeout: float = 10.0) -> int:
    """POST the payload as OTLP/HTTP JSON. Returns the HTTP status; raises on failure."""
    url = traces_url(endpoint) if "/v1/traces" not in endpoint else endpoint
    if not url.startswith(("http://", "https://")):
        raise ValueError("the endpoint must be an http:// or https:// address")
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return int(response.status)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"the collector answered {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"could not reach the collector: {exc.reason}") from exc


def auto_export_target(env: Optional[Dict[str, str]] = None) -> Optional[Dict[str, str]]:
    """Where to send each run as it is saved, if anywhere.

    CRITIQUE_OTEL=1 turns it on, sending to the standard OTEL_EXPORTER_OTLP_* endpoint.
    CRITIQUE_OTEL_FILE=<path> appends each run's traces to a JSON Lines file instead.
    """
    env = os.environ if env is None else env
    path = env.get("CRITIQUE_OTEL_FILE")
    if path:
        return {"file": os.path.expanduser(path)}
    if (env.get("CRITIQUE_OTEL") or "").strip().lower() in ("1", "true", "on", "yes"):
        endpoint = endpoint_from_env(env)
        if endpoint:
            return {"endpoint": endpoint}
    return None


def auto_export(data: Dict[str, Any], registry: Any = None,
                env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Export one just-saved run if auto export is on. Returns what happened, or None."""
    target = auto_export_target(env)
    if not target:
        return None
    payload = to_otlp([data], registry)
    if "file" in target:
        with open(target["file"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
        return f"trace appended to {target['file']}"
    status = send(payload, target["endpoint"], headers_from_env(env), timeout=5.0)
    return f"trace sent ({status})"
