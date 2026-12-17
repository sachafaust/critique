"""Local run history: every run is saved with its flow, events and full conversation.

Runs live under CRITIQUE_HOME (default ~/.critique) in runs/<run_id>.json, one file per run, so
the builder, the CLI and skills share one history. Nothing leaves the machine. Files hold the
question, every prompt and every answer, so treat the folder as you would the decisions in it.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .record import utc_now

RUN_ID_PATTERN = re.compile(r"^run_[0-9a-f]{12}$")
SCHEMA_VERSION = 1


def critique_home(override: Optional[Union[str, Path]] = None) -> Path:
    if override:
        return Path(override).expanduser()
    env = os.environ.get("CRITIQUE_HOME")
    return Path(env).expanduser() if env else Path.home() / ".critique"


def question_key(question: str) -> str:
    """Runs on the same question group into one decision, ignoring case and spacing."""
    return re.sub(r"\s+", " ", question.strip().lower())


def _summary(data: Dict[str, Any]) -> Dict[str, Any]:
    record = data.get("record") or {}
    flow = data.get("flow") or {}
    models = sorted({c.get("model") for c in record.get("contributions", []) if c.get("model")})
    return {
        "run_id": data.get("run_id"),
        "flow_id": record.get("flow_id") or flow.get("id"),
        "flow_name": flow.get("name") or flow.get("id"),
        "question": data.get("question") or record.get("question", ""),
        "source": data.get("source", "unknown"),
        "rehearsal": bool(data.get("rehearsal")),
        "mode": record.get("mode") or "engine",
        "models": models,
        "recommendation": record.get("recommendation"),
        "confidence": record.get("confidence"),
        "decided_by": record.get("decided_by"),
        "eigenquestion": (record.get("frame") or {}).get("question"),
        "stop_reason": record.get("stop_reason"),
        "calls": record.get("calls", 0),
        "errors": record.get("errors", 0),
        "cost_usd": record.get("cost_usd", 0.0),
        "cost_complete": record.get("cost_complete", True),
        "duration_ms": record.get("duration_ms", 0.0),
        "started_at": record.get("started_at") or data.get("saved_at"),
        "feedback": data.get("feedback") or {},
    }


class RunStore:
    def __init__(self, home: Optional[Union[str, Path]] = None):
        self.home = critique_home(home)
        self.dir = self.home / "runs"
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}  # path -> (mtime, summary)

    def _path(self, run_id: str) -> Path:
        if not RUN_ID_PATTERN.match(run_id or ""):
            raise KeyError("bad run id")
        return self.dir / f"{run_id}.json"

    def _write(self, path: Path, data: Dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def save(
        self,
        run_id: str,
        flow: Dict[str, Any],
        question: str,
        record: Dict[str, Any],
        events: List[Dict[str, Any]],
        source: str = "builder",
        rehearsal: bool = False,
    ) -> Path:
        path = self._path(run_id)
        data = {
            "schema": SCHEMA_VERSION,
            "run_id": run_id,
            "saved_at": utc_now(),
            "source": source,
            "rehearsal": rehearsal,
            "question": question,
            "flow": flow,
            "record": record,
            "events": events,
            "feedback": {},
        }
        with self._lock:
            self._write(path, data)
        return path

    def get(self, run_id: str) -> Dict[str, Any]:
        path = self._path(run_id)
        if not path.exists():
            raise KeyError("unknown run")
        return json.loads(path.read_text(encoding="utf-8"))

    def exists(self, run_id: str) -> bool:
        try:
            return self._path(run_id).exists()
        except KeyError:
            return False

    def delete(self, run_id: str) -> None:
        path = self._path(run_id)
        with self._lock:
            if path.exists():
                path.unlink()
            self._cache.pop(str(path), None)

    def set_feedback(self, run_id: str, feedback: Dict[str, Any]) -> Dict[str, Any]:
        clean: Dict[str, Any] = {}
        rating = feedback.get("rating")
        if rating is not None:
            rating = int(rating)
            if not 1 <= rating <= 5:
                raise ValueError("rating must be 1 to 5")
            clean["rating"] = rating
        for key, limit in (("note", 4000), ("outcome", 4000)):
            value = feedback.get(key)
            if value is not None:
                clean[key] = str(value)[:limit]
        if feedback.get("outcome_good") is not None:
            clean["outcome_good"] = bool(feedback["outcome_good"])
        clean["updated_at"] = utc_now()
        with self._lock:
            path = self._path(run_id)
            data = self.get(run_id)
            data["feedback"] = {**(data.get("feedback") or {}), **clean}
            self._write(path, data)
        return data["feedback"]

    def list(self, flow_id: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
        if not self.dir.exists():
            return []
        out = []
        for path in self.dir.glob("run_*.json"):
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            cached = self._cache.get(str(path))
            if cached and cached[0] == mtime:
                summary = cached[1]
            else:
                try:
                    summary = _summary(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
                self._cache[str(path)] = (mtime, summary)
            if flow_id and summary.get("flow_id") != flow_id:
                continue
            out.append(summary)
        out.sort(key=lambda s: s.get("started_at") or "", reverse=True)
        return out[:limit]

    def decisions(self) -> List[Dict[str, Any]]:
        """Runs grouped by question, newest decision first."""
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for summary in self.list(limit=10_000):
            groups[question_key(summary["question"])].append(summary)
        decisions = []
        for key, runs in groups.items():
            runs.sort(key=lambda s: s.get("started_at") or "")
            latest = runs[-1]
            decisions.append(
                {
                    "key": key,
                    "question": latest["question"],
                    "runs": runs,
                    "count": len(runs),
                    "first_at": runs[0].get("started_at"),
                    "last_at": latest.get("started_at"),
                    "latest": latest,
                    "flows": sorted({r["flow_id"] for r in runs if r.get("flow_id")}),
                    "cost_usd": round(sum(r.get("cost_usd") or 0 for r in runs), 6),
                }
            )
        decisions.sort(key=lambda d: d.get("last_at") or "", reverse=True)
        return decisions

    def stats(self, include_rehearsals: bool = True) -> Dict[str, Any]:
        """Telemetry rolled up from saved runs: by flow, by model and by agent.

        Rehearsals use the offline fake model, so leave them out to judge real quality.
        """
        by_flow: Dict[str, Dict[str, Any]] = {}
        by_model: Dict[str, Dict[str, Any]] = {}
        by_agent: Dict[str, Dict[str, Any]] = {}
        totals = {"runs": 0, "real_runs": 0, "calls": 0, "cost_usd": 0.0, "errors": 0}
        for summary in self.list(limit=10_000):
            if not include_rehearsals and summary["rehearsal"]:
                continue
            data = None
            try:
                data = self.get(summary["run_id"])
            except (KeyError, ValueError):
                continue
            record = data.get("record") or {}
            totals["runs"] += 1
            totals["real_runs"] += 0 if summary["rehearsal"] else 1
            totals["calls"] += record.get("calls", 0)
            totals["cost_usd"] += record.get("cost_usd") or 0.0
            totals["errors"] += record.get("errors", 0)
            flow = by_flow.setdefault(
                summary["flow_id"] or "?",
                {"runs": 0, "cost_usd": 0.0, "duration_ms": 0.0, "confidence": [], "ratings": []},
            )
            flow["runs"] += 1
            flow["cost_usd"] += record.get("cost_usd") or 0.0
            flow["duration_ms"] += record.get("duration_ms") or 0.0
            if record.get("confidence") is not None:
                flow["confidence"].append(record["confidence"])
            if (data.get("feedback") or {}).get("rating"):
                flow["ratings"].append(data["feedback"]["rating"])
            contributions = record.get("contributions", [])
            final_rec = (record.get("recommendation") or "").strip().lower()
            for c in contributions:
                model = by_model.setdefault(
                    c.get("model") or "?",
                    {"calls": 0, "errors": 0, "duration_ms": 0.0, "cost_usd": 0.0,
                     "input_tokens": 0, "output_tokens": 0, "format_ok": 0},
                )
                model["calls"] += 1
                model["duration_ms"] += c.get("duration_ms") or 0.0
                model["cost_usd"] += c.get("cost_usd") or 0.0
                model["input_tokens"] += c.get("input_tokens", 0)
                model["output_tokens"] += c.get("output_tokens", 0)
                if c.get("status") != "ok":
                    model["errors"] += 1
                if c.get("recommendation") is not None and c.get("confidence") is not None:
                    model["format_ok"] += 1
                label = c.get("persona") or c.get("agent") or "?"
                agent = by_agent.setdefault(
                    label,
                    {"calls": 0, "agreed": 0, "confidence": [], "format_ok": 0, "cost_usd": 0.0},
                )
                agent["calls"] += 1
                agent["cost_usd"] += c.get("cost_usd") or 0.0
                if c.get("confidence") is not None:
                    agent["confidence"].append(c["confidence"])
                if c.get("recommendation") is not None and c.get("confidence") is not None:
                    agent["format_ok"] += 1
                rec = (c.get("vote") or c.get("recommendation") or "").strip().lower()
                if final_rec and rec and (rec == final_rec or final_rec in rec or rec in final_rec):
                    agent["agreed"] += 1

        def mean(values: List[float]) -> Optional[float]:
            return round(sum(values) / len(values), 3) if values else None

        for flow in by_flow.values():
            flow["avg_confidence"] = mean(flow.pop("confidence"))
            flow["avg_rating"] = mean(flow.pop("ratings"))
            flow["avg_duration_ms"] = round(flow["duration_ms"] / flow["runs"], 1)
            flow["cost_usd"] = round(flow["cost_usd"], 6)
        for model in by_model.values():
            model["avg_latency_ms"] = round(model["duration_ms"] / model["calls"], 1)
            model["format_rate"] = round(model["format_ok"] / model["calls"], 3)
            model["error_rate"] = round(model["errors"] / model["calls"], 3)
            model["cost_usd"] = round(model["cost_usd"], 6)
        for agent in by_agent.values():
            agent["avg_confidence"] = mean(agent.pop("confidence"))
            agent["agreement_rate"] = round(agent["agreed"] / agent["calls"], 3)
            agent["format_rate"] = round(agent["format_ok"] / agent["calls"], 3)
            agent["cost_usd"] = round(agent["cost_usd"], 6)
        totals["cost_usd"] = round(totals["cost_usd"], 6)
        return {"totals": totals, "by_flow": by_flow, "by_model": by_model, "by_agent": by_agent}
