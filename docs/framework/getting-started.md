# Getting started

This walks you from a fresh checkout to a real decision, a saved record and a replay.

## 1. Install

The framework needs Python 3.9 or later.

```bash
git clone https://github.com/sachafaust/critique.git && cd critique
python3 -m venv .venv
source .venv/bin/activate
pip install -e .                      # gives you the critique-flow command
# or, minimal: pip install pydantic pyyaml
# SDKs, only needed for models you'll call with an API key:
pip install anthropic openai google-generativeai
```

Without `pip install -e .`, every `critique-flow …` below works as
`python -m llm_critique.framework …` from the repo root.

## 2. Check what's ready

```bash
critique-flow doctor
```

`doctor` lists each model alias and how it would run:

- `via your Claude Code login`: the `claude` command is installed and signed in. Claude models
  (`opus`, `sonnet`, `haiku`) need no API key.
- `via your Codex login`: same for OpenAI's `gpt` through the `codex` command.
- `via ANTHROPIC_API_KEY` (or another key name): a key was found in your shell or a keys file.
- `needs …`: nothing to run it on yet.

It never prints key values. The `fake` model is always ready and costs nothing. See
[Models, logins and keys](models-and-accounts.md).

## 3. Frame the question in a file

Always pass the question as a file. It avoids shell quoting problems and keeps long questions
readable.

```bash
cat > q.txt <<'EOF'
Should we rewrite the billing service in Go or keep extending the Python one?
Constraints: 3 engineers, 6 months, PCI scope must not grow.
Give a clear recommendation, the main risks, and what would change the call.
EOF
```

A good question names the options, the constraints, and the shape of answer you want. Asking
for "what would change your mind" gets you the signals to watch afterwards.

## 4. Pick a flow

```bash
critique-flow suggest -f q.txt
```

`suggest` ranks flows by keyword fit and gives a reason for each. Treat it as a starting point.
The [cookbook](cookbook.md) explains which method fits which kind of question. For a first run,
`expert-panel-synthesis` is a good default: three experts in parallel, then a neutral chair.

## 5. Rehearse for free

```bash
critique-flow run expert-panel-synthesis -f q.txt --fake
```

The fake model answers instantly with placeholder text. Use it to check that a flow is wired
correctly: the right calls in the right order, no errors, and a stop reason of `completed`.
Rehearsals cost nothing.

## 6. Estimate, then run for real

```bash
critique-flow estimate expert-panel-synthesis
critique-flow run expert-panel-synthesis -f q.txt --budget 2
```

The estimate assumes about 2,000 input and 800 output tokens per call. Real runs with strong
models and long answers usually cost **2–4× the estimate**, and later steps that read many
earlier answers cost more still. Set `--budget` with that headroom. If the cap is hit, the run
stops cleanly, keeps what it has and exits with code 3.

Calls that go through your Claude Code or Codex login count against your plan, not an API bill.
The cost in the record is what the same tokens would cost on the API.

## 7. Read the record

The run prints the decision record: recommendation, confidence, who decided, each agent's
one-line position, dissent, stop reason, calls, tokens and cost. Add `--json` for the full
record, including every agent's complete answer.

Before you act on it, read [Reading a decision record](reading-results.md). In particular, a
vote's "confidence" is the winner's vote share, not how sure anyone was.

## 8. Replay it

```bash
critique-flow history          # runs saved on this machine
critique-flow ui               # opens http://127.0.0.1:8765
```

Every run is saved under `~/.critique/runs/<run_id>.json`. The app replays it step by step: who
read whom, what each agent said, the vote tallies and the final ruling. See [The app](app.md).

## 9. Make it yours

- Use a different panel: copy a built-in flow, change the `persona` fields, then run
  `critique-flow validate my-flow.yaml`. See [Writing flows](writing-flows.md).
- Save it to your library with `critique-flow save my-flow.yaml`, so it shows up in `list`,
  `suggest` and the app.
- Run several methods on the same question and synthesize them. See
  [Multi-framework comparison](cookbook.md#multi-framework-comparison-with-a-meta-chair).
