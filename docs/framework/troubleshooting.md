# Troubleshooting

## Validation and flow errors

**`flow.agents.X.<some words>: Extra inputs are not permitted`**
A comma or colon inside an unquoted flow-style value split it into a new key. Quote the value:
`role: "Analyze cost, speed and risk."`. See [YAML gotchas](writing-flows.md#yaml-gotchas).

**`unknown agent 'X'` at `steps[i]…`**
A step names an agent that isn't defined under `agents`. Agent ids are case-sensitive.

**`unknown model 'X'`**
The alias isn't in the registry this command is using. If you added it in a custom
`models.yaml`, pass `--models` on **every** command, including `validate`, `estimate` and `save`.

## Runs that stop early

**`budget_exceeded: call limit of 50 reached`**
The default `stop.max_calls` is 50. Big panels with a vote, Delphi, or multi-stage flows exceed
it. Set `stop: {max_calls: 150}` (up to 500) in the flow. A `--fake` run shows the real call
count for free.

**`budget_exceeded: cost cap …`**
Real runs commonly cost 2–4× the estimate. Re-run with a larger `--budget`. The partial record is
still saved.

**`completed; loop stopped at the 3-iteration limit without converging`**
This isn't an error: the red team or critics never scored the plan high enough. Read their last
objections. Lower `gte`, switch `aggregate` from `min` to `mean`, or raise `max` if you want it
to converge.

## Login and key problems

**Exit code 4: a model has neither an API key nor a login.** Run `critique-flow doctor`. Either
sign in (`claude`, or `codex login`) or add the key to `~/.critique/keys.env`. To run everything
on the login you have: `--model claude-code` or `--model codex`.

**Agents fail with a login or auth error.** Sign in again to that command in a terminal and
retry. Errors are recorded per agent, and the rest of the flow carries on.

**A model you expect isn't used.** `CRITIQUE_ROUTE` may be set to `key` or `off`. `doctor` shows
each model's route.

## Results that look wrong

**"Confidence 1.0" from a vote.** That's vote share, not certainty. See
[Reading a decision record](reading-results.md#confidence-means-different-things).

**`dissent: []` but the chair names dissenters.** Dissent is only computed for flows ending on
`vote` or `peer_review`.

**Every expert says the same thing.** They're on one model. Mix vendors or use a debate or red
team.

**A later step ignored an earlier stage's conclusion.** The stage's decider spoke again later
and replaced its own answer on the blackboard. Give each stage its own judge agent.

**Precise prices, dates or incidents in the answer.** These come from model memory, not live
data. Verify them.

## The app

**The app doesn't show new runs or code changes.** Restart it: stop the `critique-flow ui`
process (Ctrl-C, or `pkill -f "llm_critique.framework ui"`) and start it again.

**Port 8765 in use.** `critique-flow ui --port 8766`.

## The skill

**`/decision-flow` doesn't appear.** Start a new Claude Code session after installing. In Codex,
restart and check `/skills`, or install with `--dest ~/.codex/skills`.

**The launcher fails after moving the repo.** The copied launcher points at the old checkout and
`.venv`. Run `critique-flow install-skill` again.

## Tests

**`ModuleNotFoundError: pydantic_settings` (or `pydantic`) when running pytest.** The root
`tests/conftest.py` imports the older critique app. Run only the framework tests, without that
conftest and without coverage flags:

```bash
python -m pytest tests/framework --noconftest --no-cov -p no:cacheprovider
```

If `pytest` isn't in the virtual environment:
`uv run --no-project --python .venv/bin/python --with pytest --with pytest-asyncio --with pytest-cov python -m pytest tests/framework --noconftest --no-cov`
(run from the repo root with `PYTHONPATH=.`).
