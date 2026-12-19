"""An append-only audit log of everything that happens to decisions on this machine.

One JSON line per entry in CRITIQUE_HOME/audit.jsonl: a run saved, a decision accepted or
rejected, an outcome recorded, a run deleted, data exported or imported. Each entry carries the
SHA-256 of the previous entry, so `verify()` can show the log was not edited after the fact
(it detects edits and deletions inside the log; it can't stop someone rewriting the whole file).

Saved runs also carry `record_sha256`, the hash of their decision record at save time, so an
audit can check that a record wasn't changed after it was made.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .record import utc_now

GENESIS = "0" * 64
ACTIONS = (
    "run.saved", "run.deleted", "decision.updated", "outcome.recorded", "feedback.updated",
    "export.created", "import.applied",
)


def canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha256_of(data: Any) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


class AuditLog:
    def __init__(self, home: Path, filename: str = "audit.jsonl"):
        self.path = Path(home) / filename
        self._lock = threading.Lock()

    def _last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = None
        with self.path.open("rb") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if last is None:
            return GENESIS
        try:
            return json.loads(last)["hash"]
        except (ValueError, KeyError):
            return GENESIS

    def append(
        self,
        action: str,
        run_id: Optional[str] = None,
        summary: str = "",
        actor: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            entry: Dict[str, Any] = {
                "id": "aud_" + uuid.uuid4().hex[:12],
                "ts": utc_now(),
                "action": action,
                "run_id": run_id,
                "summary": summary[:300],
                "actor": actor or {},
                "data": data or {},
                "prev": self._last_hash(),
            }
            entry["hash"] = sha256_of({k: v for k, v in entry.items() if k != "hash"})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return entry

    def entries(self, run_id: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if run_id is None or entry.get("run_id") == run_id:
                    yield entry

    def verify(self) -> Dict[str, Any]:
        """Walk the chain. ok is False at the first entry whose hash or link doesn't match."""
        prev = GENESIS
        count = 0
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        return {"ok": False, "entries": count, "line": number,
                                "problem": "not valid JSON"}
                    body = {k: v for k, v in entry.items() if k != "hash"}
                    if entry.get("prev") != prev:
                        return {"ok": False, "entries": count, "line": number,
                                "problem": "an entry before this one was changed or removed"}
                    if sha256_of(body) != entry.get("hash"):
                        return {"ok": False, "entries": count, "line": number,
                                "problem": "this entry was changed after it was written"}
                    prev = entry["hash"]
                    count += 1
        return {"ok": True, "entries": count, "head": prev}

    def tail(self, limit: int = 200) -> List[Dict[str, Any]]:
        items = list(self.entries())
        return items[-limit:][::-1]
