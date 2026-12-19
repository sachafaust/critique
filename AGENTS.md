# Working in this repo (for coding agents)

This repo holds two tools:

- **`llm-critique`**, the original creator-critic CLI (`llm_critique/` outside `framework/`).
  Leave it alone unless the task is about it.
- **The decision-flow framework** (`llm_critique/framework/`): YAML decision flows, the
  `critique-flow` command, a local web app, and the `/decision` and `decision-flow` skills.
  Most work happens here. Docs: `docs/framework/README.md`.

## Set up

```bash
./scripts/setup.sh            # .venv with Python 3.10+, pip install -e ., doctor, a free rehearsal
source .venv/bin/activate     # in every new shell; the prompt then starts with (.venv)
```

Done by hand: `python3 -m venv .venv && source .venv/bin/activate && python -m pip install
--upgrade pip setuptools wheel && python -m pip install -e .`. Use Python 3.10 or later; the
Mac's built-in `/usr/bin/python3` is 3.9 with an old pip that can't do the editable install.
Always call pip as `python -m pip` inside the venv, never a bare `pip3`.

Without installing, `python -m llm_critique.framework <command>` works from the repo root with
only `pydantic` and `pyyaml`.

## Check it works

```bash
critique-flow doctor                                         # what can run, and how
critique-flow run --style council -q "Should we X?" --fake   # free, offline, no keys
critique-flow ui --no-browser --port 8765                    # the app; stop it when done
```

Use `--fake` (the offline model) for anything you run yourself. A real run sends the question to
model vendors or a gateway and costs money: show `critique-flow estimate` and get the user's yes
first.

## Tests

```bash
./scripts/setup.sh --dev      # once: adds pytest, pytest-cov and the linters
python -m pytest tests/framework -q -p no:cacheprovider --no-cov --confcutdir=tests/framework
```

`--confcutdir` skips the root `tests/conftest.py` (it imports the older app) but keeps
`tests/framework/conftest.py`. Everything is offline. The UI smoke test needs Node with `jsdom`
on `NODE_PATH`, and is skipped otherwise. CI (`.github/workflows/ci.yml`) runs the whole suite on
Python 3.10 and 3.11.

## Rules

- Never put API keys in code, flows, commands or logs. Keys come from the environment,
  `~/.critique/keys.env`, `~/.critique/key-commands.yaml` or a gateway; `doctor` shows names only.
- Personas are perspectives modelled on public figures; don't present output as their views.
- After changing a built-in flow, run it with `--fake` and check the stop reason and call count.
- User-facing changes get a line in `CHANGELOG.md` and an update to the page in `docs/framework/`.
