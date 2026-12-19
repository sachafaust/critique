"""critique-flow: command line for the decision flow framework.

  critique-flow list                       flows, personas, models and primitives
  critique-flow suggest -q "question"      the flows that fit a question best
  critique-flow validate FLOW              check a flow without running it
  critique-flow estimate FLOW              calls, rough cost, models and missing keys
  critique-flow run FLOW -q "question"     run a flow and print the decision record
  critique-flow compare A,B -q "question"  run several flows on one question
  critique-flow styles                     decision styles (council, frame, stress) and their flows
  critique-flow profile [--init]           your decision profile, told to every agent
  critique-flow gateway [--init|--test M]  your LLM gateway (Bifrost, LiteLLM...)
  critique-flow plan FLOW -f q.txt         host mode: the next calls for you to answer
  critique-flow record FLOW -f q.txt       host mode: the decision record from your answers
  critique-flow save FILE                  validate a flow and add it to your library
  critique-flow history                    recent runs saved on this machine
  critique-flow sessions                   runs grouped by the agent session that made them
  critique-flow decision RUN --status ...  accept, reject or supersede a decision; record outcome
  critique-flow review                     decisions whose review date has come
  critique-flow audit [--verify]           the audit log of every change, and its hash check
  critique-flow otel RUN|--all             export runs as OpenTelemetry traces
  critique-flow export / import            back up and restore runs, the audit log and flows
  critique-flow doctor                     what is installed, configured and ready
  critique-flow schema                     the flow schema, for writing flows
  critique-flow install-skill              install the skill (Claude Code, Codex, pi, opencode)
  critique-flow ui                         open the app in a browser

FLOW is a flow id (built-in or in your library) or a path to a .yaml file. run, estimate, plan
and record also take --style STYLE instead of FLOW (for example --style frame:debate).
Add --fake to run any flow offline with the deterministic fake model. Most commands take --json.
Your flows and run history live under CRITIQUE_HOME (default ~/.critique).

Exit codes: 0 ok, 2 invalid flow or input, 3 stopped by the budget or call limit,
4 a model's API key is missing, 5 host mode still needs answers or the owner's input.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .compare import compare_flows_sync, summary_rows
from .engine import run_flow_sync
from .keys import load_keys
from .models import ROUTES, ModelRegistry, cli_path, route_label, route_preference
from .personas import PersonaLibrary
from .primitives import REGISTRY
from .record import Event
from .runstore import (DECISION_STATUSES, OUTCOME_RESULTS, OUTCOME_SOURCES, RunStore,
                       critique_home)
from .spec import FlowSpec, FlowStore, LoadedFlow, estimate, explain_errors, validate_flow

EXIT_INVALID = 2
EXIT_BUDGET = 3
EXIT_MISSING_KEY = 4
EXIT_NEEDS_ANSWERS = 5

PIP_NAMES = {"google.generativeai": "google-generativeai"}

SDK_MODULES = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openai_compatible": "openai",
    "google": "google.generativeai",
}


def _emit(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _problems(errors: List[str]) -> List[Dict[str, Any]]:
    out = []
    for item in explain_errors(errors):
        path, _, message = item["raw"].partition(": ")
        out.append({"path": path, "message": message or item["raw"],
                    "explanation": item["message"], "where": item["label"]})
    return out


def _check(store: FlowStore, ref: str, registry: ModelRegistry, personas: PersonaLibrary):
    """(flow or None, raw or None, problems)."""
    try:
        raw, source = store.load_raw(ref)
    except KeyError as exc:
        return None, None, [{"path": "", "message": str(exc).strip("'\""),
                             "explanation": f"No flow called '{ref}' and no such .yaml file.",
                             "where": "Flow"}]
    except Exception as exc:  # YAML syntax errors and unreadable files
        return None, None, [{"path": "", "message": f"{type(exc).__name__}: {exc}",
                             "explanation": "The file isn't valid YAML.", "where": "Flow"}]
    if not isinstance(raw, dict):
        return None, raw, [{"path": "", "message": "a flow must be a YAML mapping",
                            "explanation": "The file must describe one flow.", "where": "Flow"}]
    report = validate_flow(raw, registry, personas, source)
    return report.flow, raw, _problems(report.errors)


def _load(store: FlowStore, ref: str, registry: ModelRegistry, personas: PersonaLibrary,
          as_json: bool = False) -> LoadedFlow:
    flow, _, problems = _check(store, ref, registry, personas)
    if flow is None:
        if as_json:
            _emit({"ok": False, "flow": ref, "problems": problems})
        else:
            print(f"{ref}: invalid flow", file=sys.stderr)
            for problem in problems:
                where = f"{problem['path']}: " if problem["path"] else ""
                print(f"  - {where}{problem['message']}", file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    return flow


def _question(args: argparse.Namespace) -> str:
    if getattr(args, "question", None):
        return args.question
    if getattr(args, "file", None):
        try:
            return Path(args.file).read_text(encoding="utf-8")
        except OSError as exc:
            print(f"Can't read the question file: {exc}", file=sys.stderr)
            raise SystemExit(EXIT_INVALID)
    print("Give a question with -q or a file with -f", file=sys.stderr)
    raise SystemExit(EXIT_INVALID)


def _active_profile(args):
    """The decision profile for this command, or None. Exits on a bad profile."""
    from .profile import ProfileError, load_profile

    try:
        return load_profile(getattr(args, "profile", None), getattr(args, "home_dir", None))
    except ProfileError as exc:
        print(f"Profile problem: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_INVALID)


def _flow_ref(args, profile) -> tuple:
    """(flow ref, style info or None) from FLOW, --style, or the profile's style for --type."""
    from .styles import StyleError, pick

    flow, style = getattr(args, "flow", None), getattr(args, "style", None)
    if flow and style:
        print("Give a flow or --style, not both", file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    if flow:
        return flow, None
    try:
        info = pick(style, getattr(args, "decision_type", None), profile)
    except StyleError as exc:
        print(str(exc).strip("'\""), file=sys.stderr)
        raise SystemExit(EXIT_INVALID)
    return info["flow"], info


def _agent_models(pairs: Optional[List[str]]) -> Dict[str, str]:
    result = {}
    for pair in pairs or []:
        if "=" not in pair:
            print(f"--agent-model expects agent=model, got '{pair}'", file=sys.stderr)
            raise SystemExit(EXIT_INVALID)
        agent, model = pair.split("=", 1)
        result[agent.strip()] = model.strip()
    return result


def _print_event(event: Event) -> None:
    data = event.data
    if event.type == "agent_started":
        where = f" iteration {data['iteration']}" if data.get("iteration") else ""
        print(f"  -> {data['agent']} ({data['model']}){where}", file=sys.stderr)
    elif event.type == "agent_error":
        print(f"  !! {data['agent']}: {data['error']}", file=sys.stderr)
    elif event.type == "budget_exceeded":
        print(f"  !! stopped: {data['reason']}", file=sys.stderr)


def _print_record(record) -> None:
    print(f"Flow:           {record.flow_id}")
    print(f"Recommendation: {record.recommendation}")
    confidence = "n/a" if record.confidence is None else f"{record.confidence:.2f}"
    print(f"Confidence:     {confidence}")
    print(f"Decided by:     {record.decided_by}")
    print(f"Stop reason:    {record.stop_reason}")
    cost = f"${record.cost_usd:.4f}" + ("" if record.cost_complete else " (some prices unknown)")
    print(f"Calls / cost:   {record.calls} / {cost}")
    if record.positions:
        print("Positions:")
        for position in record.positions:
            conf = "" if position.confidence is None else f" ({position.confidence:.2f})"
            print(f"  - {position.agent}: {position.recommendation}{conf}")
    if record.dissent:
        print("Dissent: " + ", ".join(p.agent for p in record.dissent))
    if record.peer_ranking and record.peer_ranking.ranking:
        print("Peer ranking (blind, best first):")
        for i, entry in enumerate(record.peer_ranking.ranking, 1):
            avg = "unranked" if entry.average_rank is None else f"average rank {entry.average_rank:.2f}"
            print(f"  {i}. {entry.agent}: {avg}")
    if record.frame and record.frame.question:
        _print_frame(record.frame)
    if record.rationale:
        print("\nRationale:\n" + record.rationale)


def _print_frame(frame) -> None:
    print(f"Eigenquestion: {frame.question}")
    q = frame.quadrants
    if frame.x_axis and frame.y_axis and q:
        mark = {k: (" (today)" if k == frame.current else "") for k in ("tl", "tr", "bl", "br")}
        print(f"  {frame.y_axis[-1]} ↑   {q.get('tl', '')}{mark['tl']}  |  {q.get('tr', '')}{mark['tr']}")
        print(f"  {frame.y_axis[0]} ↓   {q.get('bl', '')}{mark['bl']}  |  {q.get('br', '')}{mark['br']}")
        print(f"  {frame.x_axis[0]} ← → {frame.x_axis[-1]}")
    if frame.resolution:
        kind = (frame.resolution_type or "").replace("_", " ")
        print(f"  Resolution{' (' + kind + ')' if kind else ''}: {frame.resolution}")
    if frame.cascade:
        print("  Settles: " + "; ".join(frame.cascade))
    if frame.gates:
        failed = [name for name, ok in frame.gates.items() if not ok]
        print(f"  Tests: {len(frame.gates) - len(failed)}/{len(frame.gates)} passed"
              + (f" (failed: {', '.join(failed)})" if failed else ""))


def _session(args) -> Dict[str, Any]:
    from .session import detect_session

    return detect_session(harness=getattr(args, "harness", None),
                          session_id=getattr(args, "session", None),
                          label=getattr(args, "label", None))


def _save_run(runs: RunStore, store: FlowStore, ref: str, question: str, result, source: str,
              rehearsal: bool, quiet: bool, session: Optional[Dict[str, Any]] = None,
              registry: Optional[ModelRegistry] = None) -> Optional[str]:
    try:
        raw_flow, _ = store.load_raw(ref)
        path = runs.save(
            result.record.run_id, raw_flow, question,
            json.loads(result.record.model_dump_json()),
            [json.loads(e.model_dump_json()) for e in result.events],
            source=source, rehearsal=rehearsal, session=session,
        )
    except (OSError, KeyError) as exc:
        print(f"warning: run not saved to history: {exc}", file=sys.stderr)
        return None
    if not quiet:
        print(f"Saved to history: {path}", file=sys.stderr)
    _auto_otel(runs, result.record.run_id, registry, quiet)
    return str(path)


def _auto_otel(runs: RunStore, run_id: str, registry, quiet: bool) -> None:
    from . import otel

    if not otel.auto_export_target():
        return
    try:
        note = otel.auto_export(runs.get(run_id), registry)
    except Exception as exc:  # telemetry must never break a run
        print(f"warning: OpenTelemetry export failed: {exc}", file=sys.stderr)
        return
    if note and not quiet:
        print(f"OpenTelemetry: {note}", file=sys.stderr)


def _session_args(command: argparse.ArgumentParser) -> None:
    command.add_argument("--harness", help="claude, codex, pi, opencode... (detected if omitted)")
    command.add_argument("--session", help="the agent session id this run belongs to")
    command.add_argument("--label", help="a name for the session, shown in the dashboard")


def _decision_args(command: argparse.ArgumentParser) -> None:
    command.add_argument("--style", help="a decision style instead of FLOW (see `styles`)")
    command.add_argument("--type", dest="decision_type",
                         help="kind of decision (hiring, strategy...): picks your profile's style")
    command.add_argument("--profile",
                         help="decision profile: a name, a .yaml path, or none (default: "
                              "$CRITIQUE_PROFILE, then HOME/profile.yaml)")


def _flow_args(command: argparse.ArgumentParser, question: bool = True,
               styled: bool = False) -> None:
    if styled:
        command.add_argument("flow", nargs="?", help="flow id or path (or use --style)")
        _decision_args(command)
    else:
        command.add_argument("flow", help="flow id or path to a .yaml file")
    if question:
        command.add_argument("-q", "--question")
        command.add_argument("-f", "--file", help="read the question from a file")
    command.add_argument("--json", action="store_true", help="print JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="critique-flow",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--home", help="data folder (default: $CRITIQUE_HOME or ~/.critique)")
    parser.add_argument("--flows-dir", help="directory for your own flows (default: HOME/flows)")
    parser.add_argument("--models", help="path to a models.yaml (default: built-in)")
    parser.add_argument("--route", choices=ROUTES,
                        help="how models are reached: account (your logins, then keys), key, "
                             "gateway (everything through HOME/gateway.yaml, only when chosen), "
                             "or off. Default: $CRITIQUE_ROUTE, else account")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list flows, personas, models and primitives").add_argument(
        "--json", action="store_true", help="print JSON")

    _flow_args(sub.add_parser("validate", help="validate a flow"), question=False)

    est = sub.add_parser("estimate", help="calls, rough cost, models and missing keys")
    _flow_args(est, question=False, styled=True)
    est.add_argument("--fake", action="store_true", help="estimate with the fake model")
    est.add_argument("--model", help="use this model alias for every agent")
    est.add_argument("--agent-model", action="append", help="agent=model override")
    est.add_argument("--budget", type=float, help="cost cap in USD for this run")

    sug = sub.add_parser("suggest", help="the flows that fit a question best")
    sug.add_argument("-q", "--question")
    sug.add_argument("-f", "--file", help="read the question from a file")
    sug.add_argument("-n", type=int, default=3, help="how many flows to return")
    sug.add_argument("--json", action="store_true", help="print JSON")

    for name in ("run", "compare"):
        command = sub.add_parser(name, help=f"{name} flows")
        flow_help = "flow ids or paths, comma separated" if name == "compare" else "flow id or path"
        command.add_argument("flow", help=flow_help, nargs="?" if name == "run" else None)
        command.add_argument("-q", "--question")
        command.add_argument("-f", "--file", help="read the question from a file")
        command.add_argument("--fake", action="store_true", help="use the offline fake model")
        command.add_argument("--model", help="use this model alias for every agent")
        command.add_argument("--json", action="store_true", help="print JSON")
        if name == "run":
            command.add_argument("--agent-model", action="append", help="agent=model override")
            command.add_argument("--budget", type=float, help="cost cap in USD for this run")
            command.add_argument("--events", help="write the event log to this JSONL file")
            command.add_argument("--no-save", action="store_true",
                                 help="don't save this run to the local history")
            command.add_argument("--pause", action="store_true",
                                 help="stop at checkpoints and ask at the terminal")
            _decision_args(command)
            _session_args(command)

    plan = sub.add_parser("plan", help="host mode: the next calls for you to answer")
    _flow_args(plan, styled=True)
    plan.add_argument("--answers", help="your answers so far (=== call N · agent === blocks)")

    rec = sub.add_parser("record", help="host mode: build the decision record from your answers")
    _flow_args(rec, styled=True)
    rec.add_argument("--answers", required=True, help="your answers to every call")
    rec.add_argument("--no-save", action="store_true",
                     help="don't save this run to the local history")
    _session_args(rec)

    sty = sub.add_parser("styles", help="decision styles and the flows behind them")
    sty.add_argument("--profile", help="decision profile whose defaults to show")
    sty.add_argument("--type", dest="decision_type", help="show the style picked for this kind")
    sty.add_argument("--json", action="store_true", help="print JSON")

    gw = sub.add_parser("gateway",
                        help="your LLM gateway (Bifrost, LiteLLM...): show, set up, test")
    gw.add_argument("--init", action="store_true", help="write a starter HOME/gateway.yaml")
    gw.add_argument("--url", help="with --init: the gateway's OpenAI-compatible base URL")
    gw.add_argument("--name", default="bifrost", help="with --init: a name for it")
    gw.add_argument("--prefer", action="store_true",
                    help="with --init: send every model through it by default")
    gw.add_argument("--force", action="store_true", help="with --init: replace an existing file")
    gw.add_argument("--test", metavar="MODEL",
                    help="make one short call to MODEL (an alias) through the gateway")
    gw.add_argument("--json", action="store_true", help="print JSON")

    prof = sub.add_parser("profile", help="show your decision profile, or --init a starter")
    prof.add_argument("--profile", help="a name or .yaml path (default: the active profile)")
    prof.add_argument("--init", action="store_true", help="write a starter profile to edit")
    prof.add_argument("--name", default="profile",
                      help="with --init: HOME/profiles/NAME.yaml instead of HOME/profile.yaml")
    prof.add_argument("--force", action="store_true", help="with --init: replace an existing one")
    prof.add_argument("--json", action="store_true", help="print JSON")

    save = sub.add_parser("save", help="validate a flow file and add it to your library")
    save.add_argument("file")
    save.add_argument("--force", action="store_true", help="replace a flow with the same id")
    save.add_argument("--json", action="store_true", help="print JSON")

    history = sub.add_parser("history", help="list recent runs saved on this machine")
    history.add_argument("--flow", help="only runs of this flow id")
    history.add_argument("-n", type=int, default=20, help="how many runs to show")
    history.add_argument("--json", action="store_true", help="print JSON")

    ses = sub.add_parser("sessions", help="runs grouped by the agent session that made them")
    ses.add_argument("-n", type=int, default=20, help="how many sessions to show")
    ses.add_argument("--json", action="store_true", help="print JSON")

    dec = sub.add_parser("decision", help="move a decision along and record how it turned out")
    dec.add_argument("run_id")
    dec.add_argument("--status", choices=list(DECISION_STATUSES))
    dec.add_argument("--note", help="why (kept with the decision and in the audit log)")
    dec.add_argument("--expect", help="the outcome you expect, to check later")
    dec.add_argument("--review-by", help="date to look back at it, YYYY-MM-DD")
    dec.add_argument("--superseded-by", help="the run that replaced this decision")
    dec.add_argument("--outcome", choices=list(OUTCOME_RESULTS), help="how it turned out")
    dec.add_argument("--outcome-note", help="what happened")
    dec.add_argument("--outcome-source", choices=list(OUTCOME_SOURCES), default="human")
    dec.add_argument("--json", action="store_true", help="print JSON")

    rev = sub.add_parser("review", help="decisions whose review date has come")
    rev.add_argument("--today", help="pretend today is this date, YYYY-MM-DD")
    rev.add_argument("--json", action="store_true", help="print JSON")

    aud = sub.add_parser("audit", help="the audit log, or --verify its hash chain and records")
    aud.add_argument("--run", help="only entries for this run")
    aud.add_argument("-n", type=int, default=30, help="how many entries to show")
    aud.add_argument("--verify", action="store_true",
                     help="check the log's hash chain and every saved record's hash")
    aud.add_argument("--json", action="store_true", help="print JSON")

    ot = sub.add_parser("otel", help="export runs as OpenTelemetry traces (OTLP/JSON)")
    ot.add_argument("run_ids", nargs="*", help="run ids (default: the latest run)")
    ot.add_argument("--all", action="store_true", help="every saved run")
    ot.add_argument("--endpoint", help="OTLP/HTTP endpoint (default: $OTEL_EXPORTER_OTLP_ENDPOINT)")
    ot.add_argument("--out", help="write the JSON to this file instead of sending it")
    ot.add_argument("--content", action="store_true",
                    help="include the question, prompts and answers (off by default)")
    ot.add_argument("--no-rehearsals", action="store_true", help="skip fake-model rehearsals")

    exp = sub.add_parser("export", help="back up runs, the audit log and your flows")
    exp.add_argument("--out", default=".", help="file or folder (default: this folder)")
    exp.add_argument("--format", choices=["zip", "jsonl", "jsonl-full", "madr"], default="zip",
                     help="zip: full backup; jsonl: one summary per run; madr: Markdown records")
    exp.add_argument("--since", help="only runs started on or after this date, YYYY-MM-DD")
    exp.add_argument("--no-rehearsals", action="store_true", help="skip fake-model rehearsals")
    exp.add_argument("--json", action="store_true", help="print JSON")

    imp = sub.add_parser("import", help="restore a backup zip (adds what's missing)")
    imp.add_argument("file")
    imp.add_argument("--dry-run", action="store_true", help="show what would be added")
    imp.add_argument("--json", action="store_true", help="print JSON")

    sub.add_parser("doctor", help="what is installed, configured and ready").add_argument(
        "--json", action="store_true", help="print JSON")
    sub.add_parser("schema", help="the flow schema, primitives, personas and models").add_argument(
        "--json", action="store_true", help="print JSON (always JSON; kept for symmetry)")

    skill = sub.add_parser("install-skill", help="install the /decision and decision-flow skills")
    skill.add_argument("--skill", choices=["decision", "decision-flow", "all"], default="all",
                       help="which skill (default: both)")
    skill.add_argument("--target", choices=["claude", "codex", "pi", "opencode", "both", "all"],
                       default="all",
                       help="which harness (default all; Claude Code is the primary one)")
    skill.add_argument("--scope", choices=["user", "project"], default="user",
                       help="user: your home folder; project: the current folder")
    skill.add_argument("--link", action="store_true",
                       help="symlink to the installed package instead of copying")
    skill.add_argument("--dest", help="install into this skills folder instead")
    skill.add_argument("--zip", help="build a zip for uploading to claude.ai instead")
    skill.add_argument("--dry-run", action="store_true", help="show where it would go")
    skill.add_argument("--json", action="store_true", help="print JSON")

    ui = sub.add_parser("ui", help="start the app")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--no-browser", action="store_true")
    return parser


def _cmd_list(args, store, registry, personas) -> int:
    flows = [
        {k: item[k] for k in ("id", "name", "origin", "description", "use_when", "tags")}
        for item in store.list()
    ]
    models = [
        {"alias": m.alias, "provider": m.provider, "ready": m.is_available(),
         "api_key_env": m.api_key_env, "description": m.description}
        for m in registry.all()
    ]
    primitives = [{"name": d.name, "description": d.description} for d in REGISTRY.values()]
    if args.json:
        _emit({"flows": flows, "personas": personas.keys(), "models": models,
               "primitives": primitives})
        return 0
    print("Flows:")
    for item in flows:
        print(f"  {item['id']:<26} {item['origin']:<8} {item['name']}")
    print("\nPersonas:\n  " + ", ".join(personas.keys()))
    print("\nModels:")
    for model in models:
        state = "ready" if model["ready"] else f"needs {model['api_key_env']}"
        print(f"  {model['alias']:<14} {model['provider']:<18} {state}")
    print("\nPrimitives:")
    for item in primitives:
        print(f"  {item['name']:<14} {item['description']}")
    return 0


def _cmd_validate(args, store, registry, personas) -> int:
    flow, _, problems = _check(store, args.flow, registry, personas)
    info = estimate(flow, registry) if flow else None
    if args.json:
        _emit({"ok": flow is not None, "flow": flow.spec.id if flow else args.flow,
               "problems": problems, "estimate": info})
        return 0 if flow else EXIT_INVALID
    if flow is None:
        _load(store, args.flow, registry, personas)  # prints the problems and exits
    cost = info["rough_cost_usd"]
    print(f"{flow.spec.id}: valid. Up to {info['max_calls']} calls"
          + (f", roughly ${cost:.2f}" if cost is not None else ", cost unknown"))
    return 0


def _cmd_estimate(args, store, registry, personas) -> int:
    ref, style = _flow_ref(args, _active_profile(args))
    flow = _load(store, ref, registry, personas, as_json=args.json)
    override = "fake" if args.fake else args.model
    try:
        info = estimate(flow, registry, override, _agent_models(args.agent_model))
    except KeyError as exc:
        print(str(exc).strip("'\""), file=sys.stderr)
        return EXIT_INVALID
    info["flow"] = flow.spec.id
    info["style"] = style["style"] if style else None
    info["budget_usd"] = args.budget if args.budget is not None else info["cap_usd"]
    gateway_host = None
    if "gateway" in info["routes"].values():
        from .gateway import active

        gw = active()
        gateway_host = f"gateway:{gw.host()}" if gw else "gateway"
    info["sends_question_to"] = sorted({
        {"claude_code": "anthropic", "codex": "openai"}.get(p, p)
        for p in {registry.get(a).provider for a, r in info["routes"].items() if r != "gateway"}
        if p not in ("fake", "host")
    } | ({gateway_host} if gateway_host else set()))
    if args.json:
        _emit(info)
        return 0
    cost = info["rough_cost_usd"]
    print(f"{flow.spec.id}: {info['min_calls']} to {info['max_calls']} calls, "
          + (f"roughly ${info['min_cost_usd']:.2f} to ${cost:.2f}" if cost is not None
             else "cost unknown")
          + f", capped at ${info['budget_usd']:.2f}")
    print("Models: " + ", ".join(f"{a} -> {m}" for a, m in info["agent_models"].items()))
    for alias, route in info["routes"].items():
        print(f"  {alias}: " + (f"via {route_label(route) or route}" if route else "no route"))
    if info["missing_keys"]:
        print("Missing keys: " + ", ".join(info["missing_keys"]))
    return 0


def _cmd_suggest(args, store, registry, personas) -> int:
    from .suggest import suggest_flows

    question = _question(args)
    results = suggest_flows(question, store, registry, personas, limit=max(1, args.n))
    rows = []
    for item in results:
        row = {k: item[k] for k in ("id", "name", "description", "use_when", "score", "reason")}
        row["max_calls"] = item["estimate"]["max_calls"]
        row["rough_cost_usd"] = item["estimate"]["rough_cost_usd"]
        rows.append(row)
    if args.json:
        _emit(rows)
        return 0
    for row in rows:
        cost = row["rough_cost_usd"]
        print(f"{row['id']:<26} up to {row['max_calls']} calls"
              + (f", ~${cost:.2f}" if cost is not None else ""))
        print(f"  {row['reason']}")
    return 0


def _ask_at_terminal(info: Dict[str, Any]):
    print(f"\n— Checkpoint {info['checkpoint_index']}: {info['prompt']}", file=sys.stderr)
    frame = info.get("frame") or {}
    if frame.get("question"):
        print(f"  Eigenquestion: {frame['question']}", file=sys.stderr)
    for pos in info.get("positions") or []:
        if pos.get("recommendation"):
            print(f"  {pos['agent']}: {pos['recommendation']}", file=sys.stderr)
    try:
        said = input("Your steer (Enter to continue): ")
    except EOFError:
        said = ""
    return said, "ask"


def _cmd_run(args, store, registry, personas, runs) -> int:
    question = _question(args)
    override = "fake" if args.fake else args.model
    profile = _active_profile(args)
    ref, style = _flow_ref(args, profile)
    flow = _load(store, ref, registry, personas)
    agent_models = _agent_models(args.agent_model)
    try:
        info = estimate(flow, registry, override, agent_models)
    except KeyError as exc:
        print(str(exc).strip("'\""), file=sys.stderr)
        return EXIT_INVALID
    if info["missing_keys"]:
        print("Missing API key(s): " + ", ".join(info["missing_keys"])
              + ". Set them in the environment or a keys file (see `doctor`), install and sign in "
              "to the claude or codex command, or use --fake or host mode.", file=sys.stderr)
        return EXIT_MISSING_KEY
    handler = None
    if args.pause and sys.stdin.isatty():
        async def handler(info):  # noqa: E306
            return _ask_at_terminal(info)
    result = run_flow_sync(
        flow, question, registry, personas,
        model_override=override,
        agent_models=agent_models,
        max_cost_usd=args.budget,
        on_event=None if args.json else _print_event,
        profile=profile,
        checkpoint_handler=handler,
    )
    if style:
        result.record.style = style["style"]
    if not args.no_save:
        _save_run(runs, store, ref, question, result, "cli", override == "fake", False,
                  session=_session(args), registry=registry)
    if args.events:
        with open(args.events, "w", encoding="utf-8") as handle:
            for event in result.events:
                handle.write(event.model_dump_json() + "\n")
    if args.json:
        print(result.record.model_dump_json(indent=2))
    else:
        _print_record(result.record)
    return EXIT_BUDGET if result.record.stop_reason.startswith("budget_exceeded") else 0


def _cmd_compare(args, store, registry, personas) -> int:
    question = _question(args)
    override = "fake" if args.fake else args.model
    flows: List[LoadedFlow] = [
        _load(store, ref.strip(), registry, personas) for ref in args.flow.split(",") if ref.strip()
    ]
    results = compare_flows_sync(flows, question, registry, personas, model_override=override)
    rows = summary_rows(results)
    if args.json:
        _emit(rows)
        return 0
    print(f"{'flow':<26} {'recommendation':<28} {'conf':>5} {'calls':>5} {'cost':>9}  stop")
    for row in rows:
        conf = "" if row["confidence"] is None else f"{row['confidence']:.2f}"
        rec = (row["recommendation"] or "")[:28]
        print(f"{row['flow']:<26} {rec:<28} {conf:>5} {row['calls']:>5} "
              f"${row['cost_usd']:>8.4f}  {row['stop_reason']}")
    return 0


def _print_plan(plan: Dict[str, Any]) -> None:
    if plan["status"] == "complete":
        print(f"All {plan['answered']} calls are answered. Run `record` for the decision.")
        return
    if plan["status"] == "needs_input":
        info = plan["checkpoint"]
        print(f"Checkpoint {info['checkpoint_index']}: ask the decision owner.")
        print(plan["how_to_answer"])
        print(f"\n{info['prompt']}")
        frame = info.get("frame") or {}
        if frame.get("question"):
            print(f"Eigenquestion: {frame['question']}")
        for pos in info.get("positions") or []:
            print(f"- {pos['agent']}: {pos.get('recommendation') or '(no recommendation)'}")
        return
    print(f"{len(plan['calls'])} call(s) to answer next ({plan['answered']} answered so far).")
    print(plan["how_to_answer"])
    for call in plan["calls"]:
        print(f"\n=== call {call['call_index']} · {call['agent']} ===")
        print(f"--- system ---\n{call['system']}\n--- prompt ---\n{call['prompt']}")


def _cmd_host(args, store, registry, personas, runs) -> int:
    from .host import AnswerError, load_host_file, plan_calls, record_from_answers

    question = _question(args)
    profile = _active_profile(args)
    ref, style = _flow_ref(args, profile)
    flow = _load(store, ref, registry, personas, as_json=args.json)
    try:
        answers, inputs = load_host_file(args.answers)
        if args.command == "plan":
            outcome = plan_calls(flow, question, registry, personas, answers, profile, inputs)
        else:
            outcome = record_from_answers(flow, question, registry, personas, answers, profile,
                                          inputs)
    except AnswerError as exc:
        if args.json:
            _emit({"status": "error", "error": str(exc)})
        else:
            print(f"Answers problem: {exc}", file=sys.stderr)
        return EXIT_INVALID
    if isinstance(outcome, dict):
        if style:
            outcome["style"] = style["style"]
            outcome["style_chosen_by"] = style["chosen_by"]
        if args.json:
            _emit(outcome)
        else:
            _print_plan(outcome)
        if args.command == "record" and outcome["status"] != "complete":
            print("Some calls or a checkpoint still need answers; nothing was recorded.",
                  file=sys.stderr)
            return EXIT_NEEDS_ANSWERS
        return 0
    saved = None
    if style:
        outcome.record.style = style["style"]
    if not args.no_save:
        saved = _save_run(runs, store, ref, question, outcome, "skill-host", False, args.json,
                          session=_session(args), registry=registry)
    if args.json:
        data = json.loads(outcome.record.model_dump_json())
        data["saved_to"] = saved
        _emit(data)
    else:
        _print_record(outcome.record)
    return 0


def _cmd_save(args, store, registry, personas) -> int:
    flow, raw, problems = _check(store, args.file, registry, personas)
    if flow is None:
        if args.json:
            _emit({"ok": False, "problems": problems})
        else:
            _load(store, args.file, registry, personas)
        return EXIT_INVALID
    existing = next((f for f in store.list() if f["id"] == flow.spec.id), None)
    if existing and existing["origin"] == "user" and not args.force:
        message = f"Your library already has '{flow.spec.id}'. Use --force to replace it."
        if args.json:
            _emit({"ok": False, "error": message})
        else:
            print(message, file=sys.stderr)
        return EXIT_INVALID
    path = store.save(raw)
    overrides = bool(existing and existing["origin"] == "builtin")
    if args.json:
        _emit({"ok": True, "id": flow.spec.id, "path": str(path), "overrides_builtin": overrides})
    else:
        print(f"Saved {flow.spec.id} to {path}"
              + (" (it overrides the built-in flow with that id)" if overrides else ""))
    return 0


def _cmd_history(args, runs) -> int:
    items = runs.list(flow_id=args.flow, limit=args.n)
    if args.json:
        _emit(items)
        return 0
    if not items:
        print(f"No runs saved yet in {runs.dir}")
        return 0
    for item in items:
        conf = "" if item["confidence"] is None else f"{item['confidence']:.2f}"
        mode = "rehearsal" if item["rehearsal"] else ("host" if item.get("mode") == "host"
                                                      else "live")
        print(f"{(item['started_at'] or '')[:16]:<17} {item['run_id']}  {item['flow_id']:<24} "
              f"{(item['recommendation'] or '')[:26]:<26} {conf:>5} ${item['cost_usd']:.4f} "
              f"{mode}")
    return 0


def doctor_report(store: FlowStore, registry: ModelRegistry, runs: RunStore,
                  keys_report: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    from . import skillpkg

    def has_module(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            return False

    from . import gateway as gateway_module
    from .keys import key_commands, key_commands_path

    key_cmds = key_commands()
    gateway_info: Optional[Dict[str, Any]] = None
    try:
        gw = gateway_module.load()
        if gw is not None:
            gateway_info = gw.summary()
            gateway_info["serves"] = gateway_module.served(gw, registry.all())
    except gateway_module.GatewayError as exc:
        gateway_info = {"error": str(exc)}
    models = []
    for m in registry.all():
        route = m.route()
        sdk = SDK_MODULES.get(m.provider) if route == "key" else None
        sdk_ok = True if sdk is None else has_module(sdk)
        models.append({
            "alias": m.alias, "provider": m.provider, "api_key_env": m.api_key_env,
            "key_present": bool(m.api_key_env and os.getenv(m.api_key_env)),
            "key_command": bool(m.api_key_env and m.api_key_env in key_cmds),
            "route": route, "via": route_label(route),
            "sdk_package": SDK_MODULES.get(m.provider), "sdk_installed": sdk_ok,
            "ready": route is not None and sdk_ok,
        })
    live = [m for m in models if m["provider"] not in ("fake", "host")]
    try:
        from importlib.metadata import version as _version

        version: Optional[str] = _version("llm-critique")
    except Exception:
        version = None
    skills = {}
    for target in skillpkg.TARGETS:
        path = skillpkg.destination(target, "user")
        skills[target] = {"path": str(path), "installed": (path / "SKILL.md").exists()}
    return {
        "python": platform.python_version(),
        "package_version": version,
        "home": str(runs.home),
        "flows_dir": str(store.user_dir) if store.user_dir else None,
        "runs_dir": str(runs.dir),
        "flows": len(store.list()),
        "runs_saved": len(runs.list(limit=100000)),
        "models": models,
        "engine_ready": any(m["ready"] for m in live),
        "accounts": {name: cli_path(name) for name in ("claude", "codex")},
        "route_preference": route_preference(),
        "gateway": gateway_info,
        "key_commands": {"file": str(key_commands_path()), "names": sorted(key_cmds)},
        "keys_files": keys_report or [],
        "ready_models": [m["alias"] for m in live if m["ready"]],
        "host_mode_ready": True,
        "skill": skills,
        "note": "API keys are reported as present or not; their values are never read.",
    }


def _cmd_gateway(args, registry) -> int:
    from . import gateway as gateway_module
    from .providers import GatewayProvider, ProviderError

    if args.init:
        try:
            path = gateway_module.write_starter(
                url=args.url or "https://bifrost.example.com/v1", name=args.name,
                prefer=args.prefer, force=args.force)
        except (gateway_module.GatewayError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_INVALID
        if args.json:
            _emit({"written": str(path)})
        else:
            print(f"Wrote {path}. Set its url and how to get the key, then run "
                  "`critique-flow gateway --test haiku`.")
        return 0
    try:
        gw = gateway_module.load()
    except gateway_module.GatewayError as exc:
        print(f"Gateway problem: {exc}", file=sys.stderr)
        return EXIT_INVALID
    if gw is None:
        message = ("No gateway configured. `critique-flow gateway --init --url URL` writes "
                   f"{gateway_module.path_for()}, or set CRITIQUE_GATEWAY_URL and "
                   "CRITIQUE_GATEWAY_KEY.")
        if args.json:
            _emit({"gateway": None, "message": message})
        else:
            print(message)
        return 0
    info = gw.summary()
    info["route_preference"] = route_preference()
    info["serves"] = gateway_module.served(gw, registry.all())
    if args.test:
        try:
            model = registry.get(args.test)
        except KeyError as exc:
            print(str(exc).strip("'\""), file=sys.stderr)
            return EXIT_INVALID
        started = time.perf_counter()
        try:
            completion = asyncio.run(GatewayProvider().complete(
                model, "You are a connection test.", "Reply with the single word: ready",
                None, 16))
            info["test"] = {"ok": True, "model": args.test, "gateway_model": gw.model_id(model),
                            "ms": int((time.perf_counter() - started) * 1000),
                            "reply": completion.text.strip()[:80],
                            "tokens": [completion.input_tokens, completion.output_tokens]}
        except ProviderError as exc:
            info["test"] = {"ok": False, "model": args.test, "error": str(exc)}
    if args.json:
        _emit(info)
        return 0 if not args.test or info["test"]["ok"] else EXIT_MISSING_KEY
    print(f"{gw.name}: {gw.url} (from {gw.source})")
    key_state = ("ready" if info["key_ready"] else
                 f"missing: set {gw.key_env} or key_cmd" if gw.key_env else "missing")
    print(f"Key: {key_state}" + (f", from {info['key_from']}" if info["key_from"] else "")
          + f"; sent as {gw.header}")
    print("Used: " + ("yes, for every model" if info["route_preference"] == "gateway"
                      else "no, off until you choose it (--route gateway or "
                           "CRITIQUE_ROUTE=gateway)"))
    for alias, name in info["serves"].items():
        print(f"  {alias:<14} {name or 'not served'}")
    test = info.get("test")
    if test and test["ok"]:
        print(f"Test: {test['gateway_model']} answered \"{test['reply']}\" in {test['ms']} ms")
    elif test:
        print(f"Test failed: {test['error']}", file=sys.stderr)
        return EXIT_MISSING_KEY
    return 0


def _cmd_doctor(args, store, registry, runs, keys_report=None) -> int:
    report = doctor_report(store, registry, runs, keys_report)
    if args.json:
        _emit(report)
        return 0
    print(f"Python {report['python']}, package {report['package_version'] or 'not installed'}")
    print(f"Home: {report['home']} ({report['flows']} flows, {report['runs_saved']} saved runs)")
    for name, path in report["accounts"].items():
        print(f"{name} command: {path or 'not found'}")
    for item in report["keys_files"]:
        names = ", ".join(item["loaded"]) or "nothing new"
        print(f"Keys file {item['source']}: loaded {names}")
    if report["key_commands"]["names"]:
        print(f"Key commands ({report['key_commands']['file']}): "
              + ", ".join(report["key_commands"]["names"]) + " (run when a call needs them)")
    gw = report.get("gateway")
    if gw and gw.get("error"):
        print(f"Gateway problem: {gw['error']}")
    elif gw:
        key = ("key ready" if gw["key_ready"] else "no key yet")
        print(f"Gateway: {gw['name']} at {gw['url']} ({key}"
              + (", in use" if report["route_preference"] == "gateway" else
                 ", off until you pass --route gateway") + ")")
    print(f"Route preference: {report['route_preference']}")
    for m in report["models"]:
        if m["provider"] in ("fake", "host"):
            continue
        if m["ready"]:
            state = f"ready, via {m['via']}"
        elif m["route"] is None:
            state = f"needs {m['api_key_env']}" if m["api_key_env"] else "its command isn't installed"
        else:
            pip_name = PIP_NAMES.get(m["sdk_package"], m["sdk_package"])
            state = f"needs pip install {pip_name}"
        print(f"  {m['alias']:<14} {state}")
    print("Engine mode: " + ("ready" if report["engine_ready"] else "no live model ready")
          + ". Host mode: always available.")
    for target, info in report["skill"].items():
        print(f"Skill for {target}: " + ("installed" if info["installed"] else "not installed")
              + f" ({info['path']})")
    return 0


def schema_report(registry: ModelRegistry, personas: PersonaLibrary) -> Dict[str, Any]:
    return {
        "flow_schema": FlowSpec.model_json_schema(),
        "steps": "Each step is a mapping with exactly one key, the primitive name, whose value "
                 "is that primitive's arguments (or the shorthand value).",
        "primitives": [
            {"name": d.name, "description": d.description, "shorthand": d.shorthand,
             "nests_steps": d.nests_steps, "arguments": d.args_model.model_json_schema()}
            for d in REGISTRY.values()
        ],
        "personas": personas.keys(),
        "models": [{"alias": m.alias, "provider": m.provider, "description": m.description}
                   for m in registry.all()],
        "answer_contract": ["RECOMMENDATION", "CONFIDENCE", "SCORE", "VOTE (in a vote)"],
    }


def _cmd_install_skill(args) -> int:
    from . import skillpkg

    skills = skillpkg.expand_skills(args.skill)
    if args.zip:
        zip_dir = args.zip
        if len(skills) > 1 and str(zip_dir).lower().endswith(".zip"):
            zip_dir = str(Path(zip_dir).parent)  # one zip per skill: claude.ai takes one at a time
        ordered = sorted(skills, key=lambda name: name != "decision-flow")
        paths = [skillpkg.make_zip(zip_dir, skill) for skill in ordered]
        if args.json:
            _emit({"zip": str(paths[0]), "zips": [str(p) for p in paths]})
        else:
            for path in paths:
                print(f"Built {path}.")
            print("Upload each on claude.ai under Settings > Capabilities > Skills.")
            print("There they run in host mode unless provider calls are allowed.")
        return 0
    targets = skillpkg.expand_targets(args.target)
    results = skillpkg.install(targets, scope=args.scope, link=args.link, dest_override=args.dest,
                               dry_run=args.dry_run, skills=skills)
    if args.json:
        _emit(results)
        return 0
    verb = "Would install" if args.dry_run else ("Linked" if args.link else "Installed")
    for item in results:
        if item.get("covered_by"):
            print(f"{item['target']}: reads {item['path']}, installed for {item['covered_by']}")
            continue
        if item.get("shared_with"):
            print(f"{item['target']}: shares {item['path']} with {item['shared_with']}")
            continue
        print(f"{verb} the {item['skill']} skill for {item['target']} at {item['path']}")
        if item["backup"]:
            print(f"  the previous copy is in {item['backup']}")
    if "claude" in targets:
        print("Claude Code: start a new session and type /decision (or /decision-flow to build "
              "flows).")
    if "codex" in targets:
        print("Codex: restart it and check /skills, then use $decision. If it doesn't show,")
        print("  run again with --target codex --dest ~/.codex/skills.")
        print("  Engine mode in Codex needs network access approved for the command.")
    if "pi" in targets:
        print("pi: start a new session; the skill loads from the .agents/skills folder.")
    if "opencode" in targets:
        print("opencode: restart it; the skill shows in its skill tool.")
    return 0


def _cmd_styles(args) -> int:
    from . import styles

    profile = _active_profile(args)
    rows = styles.listing(profile)
    picked = styles.pick(None, args.decision_type, profile) if args.decision_type else None
    if args.json:
        _emit({"styles": rows, "stages": styles.STAGES,
               "profile": profile.summary() if profile else None, "picked": picked})
        return 0
    for row in rows:
        mark = " (default)" if row["default"] else ""
        print(f"{row['style']:<20} {row['flow']:<24} {' > '.join(row['stages'])}{mark}")
        print(f"  {row['summary']}")
        if row["variants"]:
            print("  variants: " + ", ".join(row["variants"]))
        if row["default_for"]:
            print("  your profile uses it for: " + ", ".join(row["default_for"]))
    if picked:
        print(f"\nFor '{args.decision_type}': {picked['style']} ({picked['chosen_by']})")
    return 0


def _cmd_profile(args) -> int:
    from .profile import ProfileError, resolve_path, write_starter

    if args.init:
        try:
            path = write_starter(args.home_dir, args.name, args.force)
        except ProfileError as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_INVALID
        if args.json:
            _emit({"written": str(path)})
        else:
            print(f"Wrote a starter profile to {path}. Edit it; every run reads it from now on.")
        return 0
    profile = _active_profile(args)
    if profile is None:
        try:
            looked = resolve_path(args.profile, args.home_dir)
        except ProfileError:
            looked = None
        if args.json:
            _emit({"profile": None, "path": str(looked) if looked else None})
        else:
            print("No decision profile. `critique-flow profile --init` writes one to edit.")
        return 0
    if args.json:
        _emit({"profile": profile.summary(), "path": profile.source,
               "data": profile.model_dump(), "short_block": profile.block(False),
               "full_block": profile.block(True)})
        return 0
    print(f"{profile.name} ({profile.fingerprint()}) from {profile.source}\n")
    print(profile.block(True))
    return 0


def _cmd_sessions(args, runs: RunStore) -> int:
    sessions = runs.sessions()[: args.n]
    if args.json:
        _emit(sessions)
        return 0
    if not sessions:
        print("No saved runs yet.")
        return 0
    for item in sessions:
        name = item.get("label") or item.get("harness") or item["key"]
        outcomes = ", ".join(f"{k} {v}" for k, v in item.get("outcomes", {}).items()) or "none yet"
        print(f"{name}  ({item['key']})")
        print(f"  {item['count']} runs, last {(item.get('last_at') or '')[:16]}, "
              f"${item.get('cost_usd', 0):.4f}; outcomes: {outcomes}")
        for run in item["runs"][:5]:
            status = (run.get("decision") or {}).get("status", "proposed")
            print(f"    {run['run_id']}  {status:<10} {run.get('flow_id', ''):<24} "
                  f"{(run.get('question') or '')[:50]}")
    return 0


def _cmd_decision(args, runs: RunStore) -> int:
    patch: Dict[str, Any] = {}
    for key, value in (("status", args.status), ("note", args.note),
                       ("expected_outcome", args.expect), ("review_by", args.review_by),
                       ("superseded_by", args.superseded_by)):
        if value is not None:
            patch[key] = value
    if args.outcome or args.outcome_note:
        patch["outcome"] = {"result": args.outcome or "unknown", "note": args.outcome_note or "",
                            "source": args.outcome_source}
    session = _session(args)
    try:
        decision = runs.set_decision(args.run_id, patch, actor=_cli_actor(session))
    except KeyError:
        print(f"No saved run {args.run_id}.", file=sys.stderr)
        return EXIT_INVALID
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INVALID
    if args.json:
        _emit(decision)
    else:
        outcome = (decision.get("outcome") or {}).get("result")
        print(f"{args.run_id}: {decision['status']}" + (f", turned out {outcome}" if outcome else "")
              + (f", review by {decision['review_by']}" if decision.get("review_by") else ""))
    return 0


def _cli_actor(session: Dict[str, Any]) -> Dict[str, Any]:
    return {k: session.get(k) for k in ("actor", "harness", "session_id") if session.get(k)} | {
        "via": "cli"}


def _cmd_review(args, runs: RunStore) -> int:
    due = runs.due_for_review(args.today)
    if args.json:
        _emit(due)
        return 0
    if not due:
        print("Nothing is due for review.")
        return 0
    print(f"{len(due)} decision(s) due for review:")
    for item in due:
        decision = item.get("decision") or {}
        print(f"  {item['run_id']}  due {decision.get('review_by')}  {item.get('question', '')[:60]}")
        if decision.get("expected_outcome"):
            print(f"    expected: {decision['expected_outcome'][:100]}")
    print("Record how each turned out with: critique-flow decision RUN --outcome right|partly|wrong")
    return 0


def _cmd_audit(args, runs: RunStore) -> int:
    if args.verify:
        report = runs.audit.verify()
        records = {"checked": 0, "ok": 0, "changed": [], "unhashed": 0}
        for summary in runs.list(limit=10_000_000):
            verdict = runs.verify_record(summary["run_id"])
            records["checked"] += 1
            if verdict is None:
                records["unhashed"] += 1
            elif verdict:
                records["ok"] += 1
            else:
                records["changed"].append(summary["run_id"])
        report["records"] = records
        ok = report.get("ok") and not records["changed"]
        if args.json:
            _emit(report)
        else:
            if report.get("ok"):
                print(f"Audit log: {report.get('entries', 0)} entries, hash chain intact.")
            else:
                print(f"Audit log: problem at line {report.get('line')}: {report.get('problem')}")
            print(f"Records: {records['ok']} of {records['checked']} match the hash taken when "
                  f"saved" + (f", {records['unhashed']} saved before hashing" if records["unhashed"]
                              else "") + ".")
            for run_id in records["changed"]:
                print(f"  changed since it was saved: {run_id}")
        return 0 if ok else EXIT_INVALID
    entries = (list(runs.audit.entries(args.run))[-args.n:] if args.run
               else runs.audit.tail(args.n))
    if args.json:
        _emit(entries)
        return 0
    if not entries:
        print("The audit log is empty.")
        return 0
    for entry in entries:
        actor = entry.get("actor") or {}
        who = actor.get("harness") or actor.get("via") or actor.get("source") or ""
        print(f"{entry['ts'][:19]}  {entry['action']:<17} {entry.get('run_id') or '':<16} "
              f"{who:<10} {entry.get('summary', '')}")
    return 0


def _cmd_otel(args, runs: RunStore, registry: ModelRegistry) -> int:
    from . import otel

    if args.all:
        ids = [s["run_id"] for s in runs.list(limit=10_000_000)]
    elif args.run_ids:
        ids = args.run_ids
    else:
        latest = runs.list(limit=1)
        ids = [latest[0]["run_id"]] if latest else []
    datas = []
    for run_id in ids:
        try:
            data = runs.get(run_id)
        except KeyError:
            print(f"No saved run {run_id}.", file=sys.stderr)
            return EXIT_INVALID
        if args.no_rehearsals and data.get("rehearsal"):
            continue
        datas.append(data)
    if not datas:
        print("No runs to export.", file=sys.stderr)
        return EXIT_INVALID
    payload = otel.to_otlp(datas, registry, content=True if args.content else None)
    spans = sum(len(s["spans"]) for r in payload["resourceSpans"] for s in r["scopeSpans"])
    endpoint = args.endpoint or (None if args.out else otel.endpoint_from_env())
    if args.out or not endpoint:
        text = json.dumps(payload, indent=2)
        if args.out and args.out != "-":
            Path(args.out).expanduser().write_text(text, encoding="utf-8")
            print(f"Wrote {len(datas)} run(s), {spans} spans to {args.out}", file=sys.stderr)
        else:
            print(text)
        return 0
    try:
        status = otel.send(payload, endpoint, otel.headers_from_env())
    except (RuntimeError, ValueError) as exc:
        print(f"OpenTelemetry export failed: {exc}", file=sys.stderr)
        return EXIT_INVALID
    print(f"Sent {len(datas)} run(s), {spans} spans to {otel.traces_url(endpoint)} ({status}).")
    return 0


def _cmd_backup(args, runs: RunStore, store: FlowStore) -> int:
    from . import backup

    actor = _cli_actor(_session(args))
    if args.command == "import":
        try:
            report = backup.import_zip(runs, args.file, store.user_dir, dry_run=args.dry_run,
                                       actor=actor)
        except (backup.BackupError, OSError) as exc:
            print(f"Import failed: {exc}", file=sys.stderr)
            return EXIT_INVALID
        if args.json:
            _emit(report)
        else:
            verb = "Would add" if args.dry_run else "Added"
            print(f"{verb} {len(report['added'])} runs and {len(report['flows_added'])} flows. "
                  f"{len(report['same'])} already here, {len(report['conflicts'])} differ from "
                  f"yours (kept yours), {len(report['bad'])} failed checks.")
            for item in report["bad"]:
                print(f"  {item['path']}: {item['reason']}")
        return 0 if not report["bad"] else EXIT_INVALID
    since = args.since
    rehearsals = not args.no_rehearsals
    out = Path(args.out).expanduser()
    stamp = time.strftime("%Y-%m-%d")
    if args.format == "zip":
        result = backup.export_zip(runs, out, store.user_dir, rehearsals, since, actor=actor)
    elif args.format in ("jsonl", "jsonl-full"):
        target = out if out.suffix.lower() in (".jsonl", ".json") else (
            out / f"critique-runs-{stamp}.jsonl")
        result = backup.export_jsonl(runs, target, args.format == "jsonl-full", rehearsals, since)
    else:
        target = out / f"critique-decisions-{stamp}" if out.exists() else out
        result = backup.export_madr(runs, target, rehearsals, since)
    if args.json:
        _emit(result)
    else:
        print(f"Exported {result['runs']} runs to {result['path']}")
    return 0


def personas_for(home: Path) -> PersonaLibrary:
    """The built-in personas plus your own in HOME/personas (yours win on a name clash)."""
    from .personas import DEFAULT_PERSONAS_DIR

    return PersonaLibrary(directories=[DEFAULT_PERSONAS_DIR, home / "personas"])


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "install-skill":
        return _cmd_install_skill(args)
    home = critique_home(args.home)
    args.home_dir = home
    if getattr(args, "route", None):
        os.environ["CRITIQUE_ROUTE"] = args.route
    from . import gateway as gateway_module

    gateway_module.set_home(home)
    if args.command == "styles":
        return _cmd_styles(args)
    if args.command == "profile":
        return _cmd_profile(args)
    registry = ModelRegistry.load(args.models)
    keys_report = load_keys([m.api_key_env for m in registry.all() if m.api_key_env])
    personas = personas_for(home)
    store = FlowStore(args.flows_dir or home / "flows")
    runs = RunStore(home)

    if args.command == "gateway":
        return _cmd_gateway(args, registry)
    if args.command == "list":
        return _cmd_list(args, store, registry, personas)
    if args.command == "validate":
        return _cmd_validate(args, store, registry, personas)
    if args.command == "estimate":
        return _cmd_estimate(args, store, registry, personas)
    if args.command == "suggest":
        return _cmd_suggest(args, store, registry, personas)
    if args.command == "history":
        return _cmd_history(args, runs)
    if args.command == "sessions":
        return _cmd_sessions(args, runs)
    if args.command == "decision":
        return _cmd_decision(args, runs)
    if args.command == "review":
        return _cmd_review(args, runs)
    if args.command == "audit":
        return _cmd_audit(args, runs)
    if args.command == "otel":
        return _cmd_otel(args, runs, registry)
    if args.command in ("export", "import"):
        return _cmd_backup(args, runs, store)
    if args.command == "doctor":
        return _cmd_doctor(args, store, registry, runs, keys_report)
    if args.command == "schema":
        _emit(schema_report(registry, personas))
        return 0
    if args.command == "save":
        return _cmd_save(args, store, registry, personas)
    if args.command in ("plan", "record"):
        return _cmd_host(args, store, registry, personas, runs)
    if args.command == "ui":
        from .server import serve

        serve(store, registry, personas, host=args.host, port=args.port,
              open_browser=not args.no_browser, runs=runs)
        return 0
    if args.command == "run":
        return _cmd_run(args, store, registry, personas, runs)
    return _cmd_compare(args, store, registry, personas)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
