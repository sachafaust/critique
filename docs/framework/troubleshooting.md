# Troubleshooting

## Installing

Most install problems come from running pip outside the virtual environment. Check that your
prompt starts with `(.venv)` (run `source .venv/bin/activate` in the repo), and install with
`python -m pip`, not `pip3`. `./scripts/setup.sh` does all of this for you.

**`ModuleNotFoundError: No module named 'setuptools'` during `pip install -e .`.** The venv's
pip is too old for an editable install. Run `python -m pip install --upgrade pip setuptools
wheel`, then install again.

**`Permission denied: '/Library/Python'` or `/Library/Developer/CommandLineTools/...` in the
error.** pip ran with the Mac's built-in Python, not the venv's. Activate `.venv` and use
`python -m pip`.

**The venv uses Python 3.9.** It was made with `/usr/bin/python3`. Rebuild it with a newer one:
`rm -rf .venv && /opt/homebrew/bin/python3 -m venv .venv`, or run `./scripts/setup.sh`, which
moves an old `.venv` aside.

**`critique-flow: command not found`.** The venv isn't active, or the install didn't finish.
`python -m llm_critique.framework <command>` works from the repo root either way.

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

**A model you expect isn't used.** `CRITIQUE_ROUTE` may be set to `key`, `gateway` or `off`.
`doctor` shows each model's route.

**The gateway test fails.** `critique-flow gateway --test haiku` shows the gateway's own error.
HTTP 401 means the key is wrong or missing (check `key_env` or `key_cmd`). A "model not found"
error usually means your gateway names models differently: set `prefixes` (for example
`anthropic: bedrock`) or exact `models:` names in `~/.critique/gateway.yaml`.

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

**`OSError: [Errno 48] Address already in use` (port 8765 in use).** An earlier copy of the
app is still running, probably with older code. Stop it with `lsof -ti tcp:8765 | xargs kill`
and start again, or use another port: `critique-flow ui --port 8766`.

## The skill

**`/decision` or `/decision-flow` doesn't appear.** Run `critique-flow install-skill` (it
installs both), then start a new Claude Code session. In Codex,
restart and check `/skills`, or install with `--dest ~/.codex/skills`.

**The launcher fails after moving the repo.** The copied launcher points at the old checkout and
`.venv`. Run `critique-flow install-skill` again.

## Tests

**`ModuleNotFoundError: pydantic_settings` (or `pydantic`) when running pytest.** The root
`tests/conftest.py` imports the older critique app. Run only the framework tests, without that
conftest (`--confcutdir` keeps the framework's own) and without coverage flags:

```bash
python -m pytest tests/framework --confcutdir=tests/framework --no-cov -p no:cacheprovider
```

`--no-cov` needs pytest-cov; `./scripts/setup.sh --dev` installs it and pytest.

If `pytest` isn't in the virtual environment:
`uv run --no-project --python .venv/bin/python --with pytest --with pytest-asyncio --with pytest-cov python -m pytest tests/framework --noconftest --no-cov`
(run from the repo root with `PYTHONPATH=.`).
