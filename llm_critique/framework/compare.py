"""Run several flows on the same question and line up their decision records."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from .engine import run_flow
from .models import ModelRegistry
from .personas import PersonaLibrary
from .providers import Provider
from .record import RunResult
from .spec import LoadedFlow


async def compare_flows(
    flows: List[LoadedFlow],
    question: str,
    registry: Optional[ModelRegistry] = None,
    personas: Optional[PersonaLibrary] = None,
    providers: Optional[Dict[str, Provider]] = None,
    model_override: Optional[str] = None,
) -> List[RunResult]:
    """Flows run one after another so their costs and timings don't interfere."""
    results = []
    for flow in flows:
        results.append(
            await run_flow(
                flow,
                question,
                registry=registry,
                personas=personas,
                providers=providers,
                model_override=model_override,
            )
        )
    return results


def summary_rows(results: List[RunResult]) -> List[Dict[str, Any]]:
    rows = []
    for result in results:
        record = result.record
        rows.append(
            {
                "flow": record.flow_id,
                "recommendation": record.recommendation,
                "confidence": record.confidence,
                "decided_by": record.decided_by,
                "dissent": len(record.dissent),
                "calls": record.calls,
                "errors": record.errors,
                "tokens": record.input_tokens + record.output_tokens,
                "cost_usd": record.cost_usd,
                "cost_complete": record.cost_complete,
                "duration_ms": record.duration_ms,
                "stop_reason": record.stop_reason,
            }
        )
    return rows


def compare_flows_sync(*args: Any, **kwargs: Any) -> List[RunResult]:
    return asyncio.run(compare_flows(*args, **kwargs))
