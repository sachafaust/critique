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

from .audit import AuditLog, sha256_of
from .record import utc_now

RUN_ID_PATTERN = re.compile(r"^run_[0-9a-f]{12}$")
SCHEMA_VERSION = 2  # 2 adds session, decision (status and outcome) and record_sha256

# A decision's life after the run: the flow proposes, a person accepts or rejects, and later
# says how it turned out. Only the status moves; the record itself never changes.
DECISION_STATUSES = ("proposed", "accepted", "rejected", "superseded", "revisit")
OUTCOME_RESULTS = ("right", "partly", "wrong", "unknown")
OUTCOME_SOURCES = ("human", "llm_judge", "code")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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
        "session": data.get("session") or {},
        "decision": _decision_view(data),
        "eigenquestion_present": bool((record.get("frame") or {}).get("question")),
        "style": record.get("style"),
        "profile": (record.get("profile") or {}).get("name"),
        "delegation": (record.get("delegation") or {}).get("level"),
        "checkpoints": len(record.get("checkpoints") or []),
    }


def _decision_view(data: Dict[str, Any]) -> Dict[str, Any]:
    """The decision block, with older runs' "it turned out right/wrong" feedback folded in."""
    decision = dict(data.get("decision") or {})
    decision.setdefault("status", "proposed")
    feedback = data.get("feedback") or {}
    if not decision.get("outcome") and feedback.get("outcome_good") is not None:
        decision["outcome"] = {
            "result": "right" if feedback["outcome_good"] else "wrong",
            "note": feedback.get("outcome") or "",
            "source": "human",
            "at": feedback.get("updated_at"),
        }
    return decision


class RunStore:
    def __init__(self, home: Optional[Union[str, Path]] = None):
        self.home = critique_home(home)
        self.dir = self.home / "runs"
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}  # path -> (mtime, summary)
        self.audit = AuditLog(self.home)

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
        session: Optional[Dict[str, Any]] = None,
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
            "record_sha256": sha256_of(record),
            "events": events,
            "feedback": {},
            "session": session or {},
            "decision": {"status": "proposed"},
        }
        with self._lock:
            self._write(path, data)
        self.audit.append(
            "run.saved", run_id,
            f"{flow.get('id', '?')}: {(record.get('recommendation') or 'no recommendation')[:160]}",
            actor=_actor(session, source),
            data={"flow_id": flow.get("id"), "record_sha256": data["record_sha256"],
                  "rehearsal": rehearsal, "source": source},
        )
        return path

    def put(self, data: Dict[str, Any]) -> Path:
        """Write a saved run as it is (used when restoring a backup). Never overwrites."""
        run_id = data.get("run_id") or ""
        path = self._path(run_id)
        with self._lock:
            if path.exists():
                raise FileExistsError(run_id)
            self._write(path, data)
        return path

    def verify_record(self, run_id: str) -> Optional[bool]:
        """True if the record still matches the hash taken when it was saved; None if the run
        predates hashing."""
        data = self.get(run_id)
        expected = data.get("record_sha256")
        if not expected:
            return None
        return sha256_of(data.get("record") or {}) == expected

    def set_decision(self, run_id: str, patch: Dict[str, Any],
                     actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Move a decision along (accept, reject, supersede, revisit) and record its outcome.

        patch: status, note, expected_outcome, review_by (YYYY-MM-DD), superseded_by, and
        outcome {result, note, source}. Every change is written to the audit log.
        """
        clean: Dict[str, Any] = {}
        if patch.get("status") is not None:
            status = str(patch["status"])
            if status not in DECISION_STATUSES:
                raise ValueError(f"status must be one of {', '.join(DECISION_STATUSES)}")
            clean["status"] = status
        for key, limit in (("note", 4000), ("expected_outcome", 4000)):
            if patch.get(key) is not None:
                clean[key] = str(patch[key])[:limit]
        if patch.get("review_by") is not None:
            review = str(patch["review_by"])
            if review and not _DATE.match(review):
                raise ValueError("review_by must be a date, YYYY-MM-DD")
            clean["review_by"] = review or None
        if patch.get("superseded_by") is not None:
            other = str(patch["superseded_by"])
            if other and not RUN_ID_PATTERN.match(other):
                raise ValueError("superseded_by must be a run id")
            clean["superseded_by"] = other or None
        outcome = patch.get("outcome")
        if outcome is not None:
            if not isinstance(outcome, dict):
                raise ValueError("outcome must be an object")
            result = str(outcome.get("result") or "unknown")
            if result not in OUTCOME_RESULTS:
                raise ValueError(f"outcome.result must be one of {', '.join(OUTCOME_RESULTS)}")
            source = str(outcome.get("source") or "human")
            if source not in OUTCOME_SOURCES:
                raise ValueError(f"outcome.source must be one of {', '.join(OUTCOME_SOURCES)}")
            clean["outcome"] = {"result": result, "note": str(outcome.get("note") or "")[:4000],
                                "source": source, "at": utc_now()}
        if not clean:
            raise ValueError("nothing to change")
        with self._lock:
            path = self._path(run_id)
            data = self.get(run_id)
            before = _decision_view(data)
            decision = {**(data.get("decision") or {"status": "proposed"}), **clean}
            decision["updated_at"] = utc_now()
            data["decision"] = decision
            self._write(path, data)
        if "outcome" in clean:
            self.audit.append("outcome.recorded", run_id,
                              f"turned out {clean['outcome']['result']}",
                              actor=actor, data={"outcome": clean["outcome"]})
        rest = {k: v for k, v in clean.items() if k != "outcome"}
        if rest:
            moved = (f"{before.get('status')} -> {rest['status']}" if "status" in rest
                     else "details updated")
            self.audit.append("decision.updated", run_id, moved, actor=actor, data=rest)
        return _decision_view(data)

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

    def delete(self, run_id: str, actor: Optional[Dict[str, Any]] = None) -> None:
        path = self._path(run_id)
        record_hash = None
        with self._lock:
            if path.exists():
                try:
                    record_hash = json.loads(path.read_text(encoding="utf-8")).get("record_sha256")
                except (OSError, ValueError):
                    pass
                path.unlink()
                existed = True
            else:
                existed = False
            self._cache.pop(str(path), None)
        if existed:
            self.audit.append("run.deleted", run_id, "run deleted from history", actor=actor,
                              data={"record_sha256": record_hash})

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
        self.audit.append("feedback.updated", run_id,
                          f"rating {clean.get('rating', '-')}",
                          data={k: v for k, v in clean.items() if k != "updated_at"})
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

    def sessions(self) -> List[Dict[str, Any]]:
        """Runs grouped by the agent session that made them, newest session first.

        Runs with no session (the app, a plain terminal) group by where they came from.
        """
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for summary in self.list(limit=10_000):
            session = summary.get("session") or {}
            key = session.get("session_id") or f"source:{summary.get('source') or 'unknown'}"
            groups[key].append(summary)
        out = []
        for key, items in groups.items():
            items.sort(key=lambda s: s.get("started_at") or "")
            first, last = items[0], items[-1]
            session = next((i["session"] for i in reversed(items) if i.get("session")), {})
            statuses: Dict[str, int] = defaultdict(int)
            outcomes: Dict[str, int] = defaultdict(int)
            for item in items:
                decision = item.get("decision") or {}
                statuses[decision.get("status") or "proposed"] += 1
                result = (decision.get("outcome") or {}).get("result")
                if result:
                    outcomes[result] += 1
            out.append({
                "key": key,
                "session_id": session.get("session_id"),
                "harness": session.get("harness"),
                "label": next((i["session"]["label"] for i in reversed(items)
                               if (i.get("session") or {}).get("label")), None),
                "project": session.get("project"),
                "source": last.get("source"),
                "runs": items[::-1],
                "count": len(items),
                "first_at": first.get("started_at"),
                "last_at": last.get("started_at"),
                "cost_usd": round(sum(i.get("cost_usd") or 0 for i in items), 6),
                "statuses": dict(statuses),
                "outcomes": dict(outcomes),
                "rehearsals": sum(1 for i in items if i.get("rehearsal")),
            })
        out.sort(key=lambda s: s.get("last_at") or "", reverse=True)
        return out

    def due_for_review(self, today: Optional[str] = None) -> List[Dict[str, Any]]:
        """Accepted decisions whose review date has come and that have no outcome yet."""
        today = today or utc_now()[:10]
        due = []
        for summary in self.list(limit=10_000):
            decision = summary.get("decision") or {}
            if decision.get("review_by") and decision["review_by"] <= today \
                    and not decision.get("outcome") and decision.get("status") != "rejected":
                due.append(summary)
        due.sort(key=lambda s: (s.get("decision") or {}).get("review_by") or "")
        return due

    def stats(self, include_rehearsals: bool = True) -> Dict[str, Any]:
        """Telemetry rolled up from saved runs: by flow, by model and by agent.

        Rehearsals use the offline fake model, so leave them out to judge real quality.
        """
        by_flow: Dict[str, Dict[str, Any]] = {}
        by_model: Dict[str, Dict[str, Any]] = {}
        by_agent: Dict[str, Dict[str, Any]] = {}
        by_style: Dict[str, Dict[str, Any]] = {}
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
                {"runs": 0, "cost_usd": 0.0, "duration_ms": 0.0, "confidence": [], "ratings": [],
                 "accepted": 0, "judged": 0, "right_points": 0.0},
            )
            flow["runs"] += 1
            flow["cost_usd"] += record.get("cost_usd") or 0.0
            flow["duration_ms"] += record.get("duration_ms") or 0.0
            if record.get("confidence") is not None:
                flow["confidence"].append(record["confidence"])
            if (data.get("feedback") or {}).get("rating"):
                flow["ratings"].append(data["feedback"]["rating"])
            decision = _decision_view(data)
            if decision.get("status") == "accepted":
                flow["accepted"] += 1
            result = (decision.get("outcome") or {}).get("result")
            if result in ("right", "partly", "wrong"):
                flow["judged"] += 1
                flow["right_points"] += {"right": 1.0, "partly": 0.5, "wrong": 0.0}[result]
            if record.get("style"):
                style = by_style.setdefault(
                    record["style"], {"runs": 0, "cost_usd": 0.0, "accepted": 0, "judged": 0,
                                      "right_points": 0.0, "confidence": []})
                style["runs"] += 1
                style["cost_usd"] += record.get("cost_usd") or 0.0
                if record.get("confidence") is not None:
                    style["confidence"].append(record["confidence"])
                style["accepted"] += 1 if decision.get("status") == "accepted" else 0
                if result in ("right", "partly", "wrong"):
                    style["judged"] += 1
                    style["right_points"] += {"right": 1.0, "partly": 0.5, "wrong": 0.0}[result]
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
            points = flow.pop("right_points")
            # How often the decision turned out right, once someone said (partly counts half).
            flow["right_rate"] = round(points / flow["judged"], 3) if flow["judged"] else None
            flow["avg_duration_ms"] = round(flow["duration_ms"] / flow["runs"], 1)
            flow["cost_usd"] = round(flow["cost_usd"], 6)
        for style in by_style.values():
            style["avg_confidence"] = mean(style.pop("confidence"))
            points = style.pop("right_points")
            style["right_rate"] = round(points / style["judged"], 3) if style["judged"] else None
            style["cost_usd"] = round(style["cost_usd"], 6)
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
        return {"totals": totals, "by_flow": by_flow, "by_model": by_model, "by_agent": by_agent,
                "by_style": by_style}


def _actor(session: Optional[Dict[str, Any]], source: str) -> Dict[str, Any]:
    session = session or {}
    actor = {"source": source}
    for key in ("harness", "session_id", "actor"):
        if session.get(key):
            actor[key] = session[key]
    return actor
