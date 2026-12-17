"""critique-flow: command line for the decision flow framework.

  critique-flow list                       flows, personas, models and primitives
  critique-flow suggest -q "question"      the flows that fit a question best
  critique-flow validate FLOW              check a flow without running it
  critique-flow estimate FLOW              calls, rough cost, models and missing keys
  critique-flow run FLOW -q "question"     run a flow and print the decision record
  critique-flow compare A,B -q "question"  run several flows on one question
  critique-flow plan FLOW -f q.txt         host mode: the next calls for you to answer
  critique-flow record FLOW -f q.txt       host mode: the decision record from your answers
  critique-flow save FILE                  validate a flow and add it to your library
  critique-flow history                    recent runs saved on this machine
  critique-flow doctor                     what is installed, configured and ready
  critique-flow schema                     the flow schema, for writing flows
  critique-flow install-skill              install the decision-flow skill (Claude, Codex)
  critique-flow ui                         open the app in a browser

FLOW is a flow id (built-in or in your library) or a path to a .yaml file.
Add --fake to run any flow offline with the deterministic fake model. Most commands take --json.
Your flows and run history live under CRITIQUE_HOME (default ~/.critique).

Exit codes: 0 ok, 2 invalid flow or input, 3 stopped by the budget or call limit,
4 a model's API key is missing, 5 host mode still needs answers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .compare import compare_flows_sync, summary_rows
from .engine import run_flow_sync
from .keys import load_keys
from .models import ROUTE_LABELS, ModelRegistry, cli_path, route_preference
from .personas import PersonaLibrary
from .primitives import REGISTRY
from .record import Event
from .runstore import RunStore, critique_home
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


def _save_run(runs: RunStore, store: FlowStore, ref: str, question: str, result, source: str,
              rehearsal: bool, quiet: bool) -> Optional[str]:
    try:
        raw_flow, _ = store.load_raw(ref)
        path = runs.save(
            result.record.run_id, raw_flow, question,
            json.loads(result.record.model_dump_json()),
            [json.loads(e.model_dump_json()) for e in result.events],
            source=source, rehearsal=rehearsal,
        )
    except (OSError, KeyError) as exc:
        print(f"warning: run not saved to history: {exc}", file=sys.stderr)
        return None
    if not quiet:
        print(f"Saved to history: {path}", file=sys.stderr)
    return str(path)


def _flow_args(command: argparse.ArgumentParser, question: bool = True) -> None:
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
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list flows, personas, models and primitives").add_argument(
        "--json", action="store_true", help="print JSON")

    _flow_args(sub.add_parser("validate", help="validate a flow"), question=False)

    est = sub.add_parser("estimate", help="calls, rough cost, models and missing keys")
    _flow_args(est, question=False)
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
        command.add_argument("flow", help=flow_help)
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

    plan = sub.add_parser("plan", help="host mode: the next calls for you to answer")
    _flow_args(plan)
    plan.add_argument("--answers", help="your answers so far (=== call N · agent === blocks)")

    rec = sub.add_parser("record", help="host mode: build the decision record from your answers")
    _flow_args(rec)
    rec.add_argument("--answers", required=True, help="your answers to every call")
    rec.add_argument("--no-save", action="store_true",
                     help="don't save this run to the local history")

    save = sub.add_parser("save", help="validate a flow file and add it to your library")
    save.add_argument("file")
    save.add_argument("--force", action="store_true", help="replace a flow with the same id")
    save.add_argument("--json", action="store_true", help="print JSON")

    history = sub.add_parser("history", help="list recent runs saved on this machine")
    history.add_argument("--flow", help="only runs of this flow id")
    history.add_argument("-n", type=int, default=20, help="how many runs to show")
    history.add_argument("--json", action="store_true", help="print JSON")

    sub.add_parser("doctor", help="what is installed, configured and ready").add_argument(
        "--json", action="store_true", help="print JSON")
    sub.add_parser("schema", help="the flow schema, primitives, personas and models").add_argument(
        "--json", action="store_true", help="print JSON (always JSON; kept for symmetry)")

    skill = sub.add_parser("install-skill", help="install the decision-flow skill")
    skill.add_argument("--target", choices=["claude", "codex", "both"], default="both")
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
    flow = _load(store, args.flow, registry, personas, as_json=args.json)
    override = "fake" if args.fake else args.model
    try:
        info = estimate(flow, registry, override, _agent_models(args.agent_model))
    except KeyError as exc:
        print(str(exc).strip("'\""), file=sys.stderr)
        return EXIT_INVALID
    info["flow"] = flow.spec.id
    info["budget_usd"] = args.budget if args.budget is not None else info["cap_usd"]
    info["sends_question_to"] = sorted({
        {"claude_code": "anthropic", "codex": "openai"}.get(p, p)
        for p in info["providers"] if p not in ("fake", "host")
    })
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
        print(f"  {alias}: " + (f"via {ROUTE_LABELS.get(route, route)}" if route else "no route"))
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


def _cmd_run(args, store, registry, personas, runs) -> int:
    question = _question(args)
    override = "fake" if args.fake else args.model
    flow = _load(store, args.flow, registry, personas)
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
    result = run_flow_sync(
        flow, question, registry, personas,
        model_override=override,
        agent_models=agent_models,
        max_cost_usd=args.budget,
        on_event=None if args.json else _print_event,
    )
    if not args.no_save:
        _save_run(runs, store, args.flow, question, result, "cli", override == "fake", False)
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
    print(f"{len(plan['calls'])} call(s) to answer next ({plan['answered']} answered so far).")
    print(plan["how_to_answer"])
    for call in plan["calls"]:
        print(f"\n=== call {call['call_index']} · {call['agent']} ===")
        print(f"--- system ---\n{call['system']}\n--- prompt ---\n{call['prompt']}")


def _cmd_host(args, store, registry, personas, runs) -> int:
    from .host import AnswerError, load_answers, plan_calls, record_from_answers

    question = _question(args)
    flow = _load(store, args.flow, registry, personas, as_json=args.json)
    try:
        answers = load_answers(args.answers)
        if args.command == "plan":
            outcome = plan_calls(flow, question, registry, personas, answers)
        else:
            outcome = record_from_answers(flow, question, registry, personas, answers)
    except AnswerError as exc:
        if args.json:
            _emit({"status": "error", "error": str(exc)})
        else:
            print(f"Answers problem: {exc}", file=sys.stderr)
        return EXIT_INVALID
    if isinstance(outcome, dict):
        if args.json:
            _emit(outcome)
        else:
            _print_plan(outcome)
        if args.command == "record" and outcome["status"] != "complete":
            print("Some calls still need answers; nothing was recorded.", file=sys.stderr)
            return EXIT_NEEDS_ANSWERS
        return 0
    saved = None
    if not args.no_save:
        saved = _save_run(runs, store, args.flow, question, outcome, "skill-host", False, args.json)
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

    models = []
    for m in registry.all():
        route = m.route()
        sdk = SDK_MODULES.get(m.provider) if route == "key" else None
        sdk_ok = True if sdk is None else has_module(sdk)
        models.append({
            "alias": m.alias, "provider": m.provider, "api_key_env": m.api_key_env,
            "key_present": bool(m.api_key_env and os.getenv(m.api_key_env)),
            "route": route, "via": ROUTE_LABELS.get(route or "", None),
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
        "keys_files": keys_report or [],
        "ready_models": [m["alias"] for m in live if m["ready"]],
        "host_mode_ready": True,
        "skill": skills,
        "note": "API keys are reported as present or not; their values are never read.",
    }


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

    if args.zip:
        path = skillpkg.make_zip(args.zip)
        if args.json:
            _emit({"zip": str(path)})
        else:
            print(f"Built {path}. Upload it on claude.ai under Settings > Capabilities > Skills.")
            print("There it runs in host mode unless provider calls are allowed.")
        return 0
    targets = ["claude", "codex"] if args.target == "both" else [args.target]
    results = skillpkg.install(targets, scope=args.scope, link=args.link, dest_override=args.dest,
                               dry_run=args.dry_run)
    if args.json:
        _emit(results)
        return 0
    verb = "Would install" if args.dry_run else ("Linked" if args.link else "Installed")
    for item in results:
        print(f"{verb} the decision-flow skill for {item['target']} at {item['path']}")
        if item["backup"]:
            print(f"  the previous copy is in {item['backup']}")
    if "claude" in targets:
        print("Claude Code: start a new session and type /decision-flow, or ask for a decision.")
    if "codex" in targets:
        print("Codex: restart it and check /skills, then use $decision-flow. If it doesn't show,")
        print("  run again with --target codex --dest ~/.codex/skills.")
        print("  Engine mode in Codex needs network access approved for the command.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "install-skill":
        return _cmd_install_skill(args)
    registry = ModelRegistry.load(args.models)
    keys_report = load_keys([m.api_key_env for m in registry.all() if m.api_key_env])
    personas = PersonaLibrary()
    home = critique_home(args.home)
    store = FlowStore(args.flows_dir or home / "flows")
    runs = RunStore(home)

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
