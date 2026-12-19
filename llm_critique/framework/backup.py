"""Back up and restore your decisions: every run, the audit log and your own flows.

  export_zip     one zip with a manifest (sha256 of every file), runs/, audit.jsonl, flows/,
                 decisions.jsonl (one summary line per run) and madr/ (each decision as a
                 Markdown decision record you can read or commit)
  export_jsonl   one JSON line per run, for spreadsheets, notebooks or another store
  madr           one run as a MADR 4.0 style Markdown decision record
  import_zip     restore a backup: checks every file against the manifest and each record
                 against its saved hash, adds runs you don't have and never overwrites one you do

A backup holds every question, prompt and answer, so keep it as you would the decisions in it.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from .audit import AuditLog, sha256_of
from .record import utc_now
from .runstore import RUN_ID_PATTERN, RunStore, _decision_view, _summary

FORMAT = "critique-backup"
FORMAT_VERSION = 1
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 200_000
_FLOW_NAME = re.compile(r"^flows/([a-z0-9][a-z0-9_-]{0,63})\.yaml$")
_RUN_NAME = re.compile(r"^runs/(run_[0-9a-f]{12})\.json$")


_LABELS = re.compile(
    r"^[\s>*_#-]*(RECOMMENDATION|CONFIDENCE|SCORE|VOTE|RANKING|FINAL RANKING|EIGENQUESTION|AXIS_X|"
    r"AXIS_Y|QUADRANTS|CURRENT|TARGET|RESOLUTION|CASCADE|SCOPE|GATES)[\s*_]*:.*$",
    re.IGNORECASE | re.MULTILINE)


def _prose(text: str) -> str:
    """An answer without its structured label lines."""
    return re.sub(r"\n{3,}", "\n\n", _LABELS.sub("", text or "")).strip()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _runs(runs: RunStore, include_rehearsals: bool = True,
          since: Optional[str] = None) -> Iterable[Dict[str, Any]]:
    for summary in sorted(runs.list(limit=10_000_000), key=lambda s: s.get("started_at") or ""):
        if not include_rehearsals and summary.get("rehearsal"):
            continue
        if since and (summary.get("started_at") or "") < since:
            continue
        try:
            yield runs.get(summary["run_id"])
        except (KeyError, OSError, ValueError):
            continue


def summary_line(data: Dict[str, Any]) -> Dict[str, Any]:
    """The flat line a spreadsheet wants: the summary plus the decision and its outcome."""
    line = _summary(data)
    decision = _decision_view(data)
    line["decision"] = decision
    line["record_sha256"] = data.get("record_sha256")
    line["rationale"] = (data.get("record") or {}).get("rationale", "")
    return line


def madr(data: Dict[str, Any]) -> str:
    """A run as a decision record in the MADR 4.0 layout."""
    record = data.get("record") or {}
    decision = _decision_view(data)
    outcome = decision.get("outcome") or {}
    frame = record.get("frame") or {}
    question = data.get("question") or record.get("question") or "Untitled decision"
    date = (record.get("started_at") or data.get("saved_at") or "")[:10]
    status = decision.get("status", "proposed")
    deciders = sorted({c.get("agent") for c in record.get("contributions", []) if c.get("agent")})
    lines = [
        "---",
        f"status: {status}",
        f"date: {date}",
        f"decision-makers: {', '.join(deciders) or 'unknown'}",
        f"run: {data.get('run_id')}",
        f"flow: {record.get('flow_id')}",
    ]
    if decision.get("superseded_by"):
        lines.append(f"superseded-by: {decision['superseded_by']}")
    lines += ["---", "", f"# {question.strip().splitlines()[0][:200]}", "",
              "## Context and Problem Statement", "", question.strip(), ""]
    if frame.get("question"):
        lines += [f"The question underneath: **{frame['question']}**.", ""]
    options = []
    for position in record.get("positions") or []:
        rec = position.get("recommendation")
        if rec and rec not in options:
            options.append(rec)
    if options:
        lines += ["## Considered Options", ""] + [f"* {o}" for o in options] + [""]
    lines += ["## Decision Outcome", ""]
    chosen = record.get("recommendation") or "No recommendation"
    confidence = record.get("confidence")
    conf = f" (confidence {confidence:.0%})" if isinstance(confidence, (int, float)) else ""
    lines += [f"Chosen option: \"{chosen}\"{conf}, decided by {record.get('decided_by') or 'the flow'}.",
              ""]
    if _prose(record.get("rationale", "")):
        lines += [_prose(record["rationale"]), ""]
    if frame.get("resolution"):
        lines += [f"Resolution ({(frame.get('resolution_type') or '').replace('_', ' ')}): "
                  f"{frame['resolution']}", ""]
    dissent = record.get("dissent") or []
    if dissent:
        lines += ["### Dissent", ""]
        lines += [f"* {d.get('agent')}: {d.get('recommendation') or 'no recommendation'}"
                  for d in dissent] + [""]
    if decision.get("expected_outcome") or decision.get("review_by"):
        lines += ["### Confirmation", ""]
        if decision.get("expected_outcome"):
            lines += [f"Expected outcome: {decision['expected_outcome']}", ""]
        if decision.get("review_by"):
            lines += [f"Review by {decision['review_by']}.", ""]
    if outcome:
        lines += ["### Outcome", "",
                  f"Turned out **{outcome.get('result')}** (source: {outcome.get('source')}, "
                  f"{(outcome.get('at') or '')[:10]}).", ""]
        if outcome.get("note"):
            lines += [outcome["note"], ""]
    if decision.get("note"):
        lines += ["### Notes", "", decision["note"], ""]
    cost = record.get("cost_usd") or 0
    lines += ["## More Information", "",
              f"Run {data.get('run_id')} of flow `{record.get('flow_id')}`, {record.get('mode')} mode, "
              f"{record.get('calls', 0)} calls, ${cost:.4f}"
              + (", a rehearsal with the fake model" if data.get("rehearsal") else "") + ".",
              f"Record sha256: `{data.get('record_sha256') or sha256_of(record)}`.", ""]
    return "\n".join(lines)


def export_jsonl(runs: RunStore, out: Union[str, Path], full: bool = False,
                 include_rehearsals: bool = True, since: Optional[str] = None) -> Dict[str, Any]:
    path = Path(out).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for data in _runs(runs, include_rehearsals, since):
            handle.write(json.dumps(data if full else summary_line(data), ensure_ascii=False) + "\n")
            count += 1
    return {"path": str(path), "runs": count, "full": full}


def export_madr(runs: RunStore, out: Union[str, Path], include_rehearsals: bool = False,
                since: Optional[str] = None) -> Dict[str, Any]:
    folder = Path(out).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for data in _runs(runs, include_rehearsals, since):
        (folder / f"{data['run_id']}.md").write_text(madr(data), encoding="utf-8")
        count += 1
    return {"path": str(folder), "runs": count}


def build_zip(runs: RunStore, flows_dir: Optional[Path] = None, include_rehearsals: bool = True,
              since: Optional[str] = None) -> bytes:
    """The whole backup as zip bytes (the app streams these; the CLI writes them to a file)."""
    files: Dict[str, bytes] = {}
    summaries = []
    for data in _runs(runs, include_rehearsals, since):
        run_id = data["run_id"]
        files[f"runs/{run_id}.json"] = json.dumps(data, ensure_ascii=False).encode("utf-8")
        files[f"madr/{run_id}.md"] = madr(data).encode("utf-8")
        summaries.append(json.dumps(summary_line(data), ensure_ascii=False))
    files["decisions.jsonl"] = ("\n".join(summaries) + ("\n" if summaries else "")).encode("utf-8")
    audit_path = runs.audit.path
    if audit_path.exists():
        files["audit.jsonl"] = audit_path.read_bytes()
    if flows_dir and Path(flows_dir).is_dir():
        for flow in sorted(Path(flows_dir).glob("*.yaml")):
            if _FLOW_NAME.match(f"flows/{flow.name}"):
                files[f"flows/{flow.name}"] = flow.read_bytes()
    audit_check = runs.audit.verify()
    manifest = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "created_at": utc_now(),
        "runs": len(summaries),
        "include_rehearsals": include_rehearsals,
        "since": since,
        "audit": {"entries": audit_check.get("entries"), "head": audit_check.get("head"),
                  "ok": audit_check.get("ok")},
        "files": [{"path": name, "sha256": _sha(body), "bytes": len(body)}
                  for name, body in sorted(files.items())],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name, body in sorted(files.items()):
            archive.writestr(name, body)
    return buffer.getvalue()


def export_zip(runs: RunStore, out: Union[str, Path], flows_dir: Optional[Path] = None,
               include_rehearsals: bool = True, since: Optional[str] = None,
               actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    path = Path(out).expanduser()
    if path.is_dir() or path.suffix.lower() != ".zip":
        path = path / f"critique-backup-{utc_now()[:10]}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = build_zip(runs, flows_dir, include_rehearsals, since)
    path.write_bytes(body)
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(body)).read("manifest.json"))
    runs.audit.append("export.created", None, f"backup of {manifest['runs']} runs", actor=actor,
                      data={"runs": manifest["runs"], "sha256": _sha(body), "file": path.name})
    return {"path": str(path), "runs": manifest["runs"], "bytes": len(body), "sha256": _sha(body),
            "files": len(manifest["files"])}


class BackupError(ValueError):
    pass


def read_manifest(archive: zipfile.ZipFile) -> Dict[str, Any]:
    try:
        manifest = json.loads(archive.read("manifest.json"))
    except KeyError:
        raise BackupError("not a critique backup: manifest.json is missing") from None
    except ValueError:
        raise BackupError("manifest.json is not valid JSON") from None
    if manifest.get("format") != FORMAT:
        raise BackupError("not a critique backup")
    if int(manifest.get("version") or 0) > FORMAT_VERSION:
        raise BackupError("this backup was made by a newer version; update critique first")
    return manifest


def import_zip(runs: RunStore, source: Union[str, Path, bytes], flows_dir: Optional[Path] = None,
               dry_run: bool = False, actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Restore a backup. Adds what's missing; a run or flow you already have is left alone."""
    raw = source if isinstance(source, bytes) else Path(source).expanduser().read_bytes()
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise BackupError("not a zip file") from None
    manifest = read_manifest(archive)
    listed = {item["path"]: item for item in manifest.get("files", []) if "path" in item}
    if len(listed) > MAX_MEMBERS:
        raise BackupError("too many files in the backup")
    report: Dict[str, Any] = {"dry_run": dry_run, "added": [], "same": [], "conflicts": [],
                              "bad": [], "flows_added": [], "flows_skipped": [],
                              "audit_imported": None}
    for name, item in sorted(listed.items()):
        if int(item.get("bytes") or 0) > MAX_MEMBER_BYTES:
            report["bad"].append({"path": name, "reason": "too large"})
            continue
        try:
            body = archive.read(name)
        except KeyError:
            report["bad"].append({"path": name, "reason": "listed but missing"})
            continue
        if _sha(body) != item.get("sha256"):
            report["bad"].append({"path": name, "reason": "does not match the manifest"})
            continue
        run_match = _RUN_NAME.match(name)
        flow_match = _FLOW_NAME.match(name)
        if run_match:
            run_id = run_match.group(1)
            try:
                data = json.loads(body)
            except ValueError:
                report["bad"].append({"path": name, "reason": "not valid JSON"})
                continue
            if data.get("run_id") != run_id or not RUN_ID_PATTERN.match(run_id):
                report["bad"].append({"path": name, "reason": "run id does not match"})
                continue
            expected = data.get("record_sha256")
            if expected and sha256_of(data.get("record") or {}) != expected:
                report["bad"].append({"path": name, "reason": "record does not match its hash"})
                continue
            if runs.exists(run_id):
                mine = runs.get(run_id)
                same = sha256_of(mine.get("record") or {}) == sha256_of(data.get("record") or {})
                (report["same"] if same else report["conflicts"]).append(run_id)
                continue
            report["added"].append(run_id)
            if not dry_run:
                runs.put(data)
        elif flow_match:
            target = Path(flows_dir) / f"{flow_match.group(1)}.yaml" if flows_dir else None
            if target is None or target.exists():
                report["flows_skipped"].append(flow_match.group(1))
                continue
            report["flows_added"].append(flow_match.group(1))
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
        elif name == "audit.jsonl" and not dry_run:
            # The backup's audit log keeps its own hash chain; it is kept beside yours, not merged.
            folder = runs.home / "imports"
            folder.mkdir(parents=True, exist_ok=True)
            stamp = utc_now().replace(":", "").replace("-", "")[:15]
            (folder / f"audit-{stamp}.jsonl").write_bytes(body)
            check = AuditLog(folder, filename=f"audit-{stamp}.jsonl").verify()
            report["audit_imported"] = {"file": f"imports/audit-{stamp}.jsonl", "ok": check["ok"],
                                        "entries": check.get("entries")}
    if not dry_run:
        runs.audit.append(
            "import.applied", None,
            f"restored {len(report['added'])} runs, {len(report['flows_added'])} flows",
            actor=actor,
            data={k: (len(v) if isinstance(v, list) else v) for k, v in report.items()
                  if k not in ("dry_run", "audit_imported")})
    return report
