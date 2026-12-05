"""critique-flow: command line for the decision flow framework.

  critique-flow list                       flows, personas, models and primitives
  critique-flow validate FLOW              check a flow without running it
  critique-flow run FLOW -q "question"     run a flow and print the decision record
  critique-flow compare A,B -q "question"  run several flows on one question
  critique-flow history                    recent runs saved on this machine
  critique-flow ui                         open the flow builder in a browser

FLOW is a flow id (built-in or in --flows-dir) or a path to a .yaml file.
Add --fake to run any flow offline with the deterministic fake model.
Your flows and run history live under CRITIQUE_HOME (default ~/.critique).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .compare import compare_flows_sync, summary_rows
from .engine import run_flow_sync
from .models import ModelRegistry
from .personas import PersonaLibrary
from .primitives import REGISTRY
from .record import Event
from .runstore import RunStore, critique_home
from .spec import FlowStore, LoadedFlow, estimate, validate_flow


def _load(store: FlowStore, ref: str, registry: ModelRegistry, personas: PersonaLibrary):
    raw, source = store.load_raw(ref)
    report = validate_flow(raw, registry, personas, source)
    if not report.ok:
        print(f"{ref}: invalid flow", file=sys.stderr)
        for error in report.errors:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(2)
    return report.flow


def _question(args: argparse.Namespace) -> str:
    if args.question:
        return args.question
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    print("Give a question with -q or a file with -f", file=sys.stderr)
    raise SystemExit(2)


def _agent_models(pairs: Optional[List[str]]) -> Dict[str, str]:
    result = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--agent-model expects agent=model, got '{pair}'")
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
    if record.rationale:
        print("\nRationale:\n" + record.rationale)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="critique-flow",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--home", help="data folder (default: $CRITIQUE_HOME or ~/.critique)")
    parser.add_argument("--flows-dir", help="directory for your own flows (default: HOME/flows)")
    parser.add_argument("--models", help="path to a models.yaml (default: built-in)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list flows, personas, models and primitives")

    validate = sub.add_parser("validate", help="validate a flow")
    validate.add_argument("flow")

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

    history = sub.add_parser("history", help="list recent runs saved on this machine")
    history.add_argument("--flow", help="only runs of this flow id")
    history.add_argument("-n", type=int, default=20, help="how many runs to show")
    history.add_argument("--json", action="store_true", help="print JSON")

    ui = sub.add_parser("ui", help="start the flow builder")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8765)
    ui.add_argument("--no-browser", action="store_true")

    args = parser.parse_args(argv)
    registry = ModelRegistry.load(args.models)
    personas = PersonaLibrary()
    home = critique_home(args.home)
    store = FlowStore(args.flows_dir or home / "flows")
    runs = RunStore(home)

    if args.command == "history":
        items = runs.list(flow_id=args.flow, limit=args.n)
        if args.json:
            print(json.dumps(items, indent=2))
            return 0
        if not items:
            print(f"No runs saved yet in {runs.dir}")
            return 0
        for item in items:
            conf = "" if item["confidence"] is None else f"{item['confidence']:.2f}"
            mode = "rehearsal" if item["rehearsal"] else "live"
            print(f"{(item['started_at'] or '')[:16]:<17} {item['run_id']}  {item['flow_id']:<24} "
                  f"{(item['recommendation'] or '')[:26]:<26} {conf:>5} ${item['cost_usd']:.4f} "
                  f"{mode}")
        return 0

    if args.command == "list":
        print("Flows:")
        for item in store.list():
            print(f"  {item['id']:<26} {item['origin']:<8} {item['name']}")
        print("\nPersonas:\n  " + ", ".join(personas.keys()))
        print("\nModels:")
        for model in registry.all():
            state = "ready" if model.is_available() else f"needs {model.api_key_env}"
            print(f"  {model.alias:<14} {model.provider:<18} {state}")
        print("\nPrimitives:")
        for definition in REGISTRY.values():
            print(f"  {definition.name:<14} {definition.description}")
        return 0

    if args.command == "validate":
        flow = _load(store, args.flow, registry, personas)
        info = estimate(flow, registry)
        cost = info["rough_cost_usd"]
        print(f"{flow.spec.id}: valid. Up to {info['max_calls']} calls"
              + (f", roughly ${cost:.2f}" if cost is not None else ", cost unknown"))
        return 0

    if args.command == "ui":
        from .server import serve

        serve(store, registry, personas, host=args.host, port=args.port,
              open_browser=not args.no_browser, runs=runs)
        return 0

    question = _question(args)
    override = "fake" if args.fake else args.model

    if args.command == "run":
        flow = _load(store, args.flow, registry, personas)
        result = run_flow_sync(
            flow, question, registry, personas,
            model_override=override,
            agent_models=_agent_models(args.agent_model),
            max_cost_usd=args.budget,
            on_event=None if args.json else _print_event,
        )
        if not args.no_save:
            try:
                raw_flow, _ = store.load_raw(args.flow)
                runs.save(
                    result.record.run_id, raw_flow, question,
                    json.loads(result.record.model_dump_json()),
                    [json.loads(e.model_dump_json()) for e in result.events],
                    source="cli", rehearsal=override == "fake",
                )
            except (OSError, KeyError) as exc:
                print(f"warning: run not saved to history: {exc}", file=sys.stderr)
        if args.events:
            with open(args.events, "w", encoding="utf-8") as handle:
                for event in result.events:
                    handle.write(event.model_dump_json() + "\n")
        if args.json:
            print(result.record.model_dump_json(indent=2))
        else:
            _print_record(result.record)
        return 0

    flows: List[LoadedFlow] = [
        _load(store, ref.strip(), registry, personas) for ref in args.flow.split(",") if ref.strip()
    ]
    results = compare_flows_sync(flows, question, registry, personas, model_override=override)
    rows = summary_rows(results)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        header = f"{'flow':<26} {'recommendation':<28} {'conf':>5} {'calls':>5} {'cost':>9}  stop"
        print(header)
        for row in rows:
            conf = "" if row["confidence"] is None else f"{row['confidence']:.2f}"
            rec = (row["recommendation"] or "")[:28]
            print(f"{row['flow']:<26} {rec:<28} {conf:>5} {row['calls']:>5} "
                  f"${row['cost_usd']:>8.4f}  {row['stop_reason']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
