# Changelog

All notable changes to this project. Dates are when the change landed on its branch.

## Unreleased: documentation overhaul and Claude 5.5 models (2026-12-08)

### Changed
- **Claude aliases now point to the 5.5 family.** `opus` → `claude-opus-5-5` ($4/$20 per 1M
  tokens), `sonnet` → `claude-sonnet-5-5` ($2/$10), `haiku` → `claude-haiku-5-5` ($0.10/$0.50
  for prompts up to 100K tokens). Every flow that uses these aliases moves with them.
- `FRAMEWORK.md` is now a short overview that links to the new documentation set.
- The README leads with the decision flow framework.

### Added
- Pinned aliases `opus-4-6`, `sonnet-4-6` and `haiku-4-5`, for flows that must not move.
- `docs/framework/`: getting started, concepts (including how the shared blackboard works), a
  cookbook of decision patterns with diagrams and measured costs, writing flows (every primitive,
  step instructions, YAML gotchas), reading a decision record (what confidence, dissent and cost
  mean), models and logins, a full CLI reference, the app, the skill, troubleshooting and
  development.
- `examples/`: nine flows from real sessions (expert panels; bull/bear debate, red team,
  Delphi, pre-mortem, sub-panels, meta chair and an all-in-one comparison), their questions, and
  `meta_synthesis.py`, which packs several decision records into one question for a meta chair.

### Documented behaviour (no code change)
- Only each agent's **latest** answer stays on the blackboard. Context entries are cut to 4,000
  characters.
- A vote's confidence is the winner's **vote share**. `dissent` is filled only for flows ending
  in `vote` or `peer_review`.
- The default `stop.max_calls` is 50. Large panels and multi-stage flows need more.
- Real runs commonly cost 2–4× `estimate`.
- Framework tests need `--noconftest --no-cov`.

## 2026-12-05
- **Ask screen.** Question box up top; recent decisions shown as readable cards.
- **Watch agents talk.** The `council` flow with blind `peer_review`, a Stages view in replay,
  and runs listed everywhere.
- **Run on your Claude Code or Codex login.** Claude models route through `claude -p` and `gpt`
  through `codex exec`, with no API key needed. Keys are also read from `~/.critique/keys.env`,
  `~/dev-keys` and `/dev-keys`. Added `CRITIQUE_ROUTE`.
- **decision-flow skill** for Claude Code and Codex (`critique-flow install-skill`), with engine
  and host modes.
- **Visual replay, local run history, notebook,** and a redesigned app.

## 2026-12-04
- Setup steps in the framework quick start; `.venv` ignored.

## 2026-11-30
- **Decision flow framework** with a browser flow builder: flows in YAML, primitives, model
  registry, personas, decision records, `critique-flow` CLI.
- Model registry prices corrected; grok-3 retired in favour of grok-4.3.
