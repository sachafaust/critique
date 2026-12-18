"""Which agent harness (Claude Code, Codex, pi, opencode) and which of its sessions made a run.

Every saved run carries a `session` block so the app can group decisions by the session that
made them. Explicit wins over detected:

1. `--harness` / `--session` flags, or CRITIQUE_HARNESS / CRITIQUE_SESSION_ID.
2. The harness's own environment: Claude Code sets CLAUDECODE and, where it has one,
   CLAUDE_CODE_SESSION_ID.
3. The process tree: the nearest ancestor process named claude, codex, opencode or pi. Its pid
   and start time make a session key that stays the same for every command the harness runs.

Detection is best effort and never fails a run.
"""

from __future__ import annotations

import getpass
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

HARNESSES = ("claude", "codex", "opencode", "pi")
HARNESS_NAMES = {"claude": "Claude Code", "codex": "Codex", "opencode": "opencode", "pi": "pi"}
_SAFE = re.compile(r"[^A-Za-z0-9._:-]+")


def _clean(value: Optional[str], limit: int = 80) -> Optional[str]:
    if not value:
        return None
    value = _SAFE.sub("-", str(value).strip()).strip("-")
    return value[:limit] or None


def _ps(pid: int) -> Optional[Dict[str, str]]:
    try:
        out = subprocess.run(
            ["ps", "-o", "ppid=", "-o", "lstart=", "-o", "command=", "-p", str(pid)],
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    # ppid, then a 5-field start time (Thu Dec 17 14:31:50 2026), then the command line.
    parts = out.split(None, 6)
    if len(parts) < 7:
        return None
    return {"ppid": parts[0], "lstart": " ".join(parts[1:6]), "command": parts[6]}


def _harness_of(command: str) -> Optional[str]:
    """claude for '/usr/local/bin/claude --resume', pi for 'node /x/bin/pi', and so on."""
    words = command.split()[:3]
    for word in words:
        name = Path(word).name.lower()
        for suffix in (".js", ".mjs", ".cjs", ".exe"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        if name in HARNESSES:
            return name
        if name not in ("node", "bun", "deno", "python", "python3", "npx", "env"):
            return None
    return None


def from_process_tree(max_depth: int = 12) -> Optional[Dict[str, str]]:
    pid = os.getppid()
    for _ in range(max_depth):
        if pid <= 1:
            return None
        info = _ps(pid)
        if info is None:
            return None
        harness = _harness_of(info["command"])
        if harness:
            key = hashlib.sha256(f"{harness}|{pid}|{info['lstart']}".encode()).hexdigest()[:12]
            return {"harness": harness, "session_id": f"{harness}-{key}", "detected_by": "process"}
        try:
            pid = int(info["ppid"])
        except ValueError:
            return None
    return None


def detect_session(
    harness: Optional[str] = None,
    session_id: Optional[str] = None,
    label: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    process_tree: bool = True,
) -> Dict[str, Any]:
    """The session block saved with a run: harness, session_id, label, project, actor."""
    env = os.environ if env is None else env
    block: Dict[str, Any] = {}
    harness = (harness or env.get("CRITIQUE_HARNESS") or "").strip().lower() or None
    session_id = _clean(session_id or env.get("CRITIQUE_SESSION_ID"))
    detected_by = "explicit" if (harness or session_id) else None
    if not harness and env.get("CLAUDECODE"):
        harness, detected_by = "claude", "env"
    if not session_id and harness == "claude" and env.get("CLAUDE_CODE_SESSION_ID"):
        session_id, detected_by = _clean(env.get("CLAUDE_CODE_SESSION_ID")), detected_by or "env"
    if (env.get("CRITIQUE_SESSION_DETECT") or "").strip().lower() in ("off", "0", "false", "no"):
        process_tree = False
    if process_tree and (not harness or not session_id):
        found = from_process_tree()
        if found and (not harness or found["harness"] == harness):
            harness = harness or found["harness"]
            session_id = session_id or found["session_id"]
            detected_by = detected_by or found["detected_by"]
    if harness:
        block["harness"] = harness
    if session_id:
        block["session_id"] = session_id
    if label:
        block["label"] = str(label)[:120]
    if detected_by:
        block["detected_by"] = detected_by
    block["project"] = Path.cwd().name[:80]
    try:
        block["actor"] = getpass.getuser()
    except Exception:  # no user name on some containers
        pass
    return block
