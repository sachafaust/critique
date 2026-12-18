# The decision-flow skill (Claude Code, Codex, pi and opencode)

Two skills ship. **`/decision`** is for making a decision in a chosen style, shaped by your
profile; see [The /decision skill](decision-skill.md). **`decision-flow`**, on this page, is for
building, editing, running and comparing flows. `install-skill` installs both unless you pass
`--skill`.

The skill lets you run decision flows by asking: "should we…", "red-team this plan", "get a few
expert views on this", or `/decision-flow <question>` in Claude Code. Claude Code is the primary
harness; Codex, pi and opencode read the same skill folder format.

## Install

```bash
critique-flow install-skill                     # every harness, your home folder
```

| Where | Command | Folder |
| --- | --- | --- |
| Every harness | `install-skill` (same as `--target all`) | `~/.claude/skills/decision-flow` and `~/.agents/skills/decision-flow` |
| Claude Code | `install-skill --target claude` | `~/.claude/skills/decision-flow` |
| Codex | `install-skill --target codex` | `~/.agents/skills/decision-flow` |
| pi | `install-skill --target pi` | `~/.agents/skills/decision-flow` (shared with Codex) |
| opencode | `install-skill --target opencode` | `~/.config/opencode/skills/decision-flow` |
| This project only | `install-skill --scope project` | `.claude/skills/` and `.agents/skills/` here |
| Codex builds that read `~/.codex/skills` | `install-skill --target codex --dest ~/.codex/skills` | that folder |
| claude.ai | `install-skill --zip dist/`, then upload under Settings › Capabilities › Skills | |

opencode also reads `~/.claude/skills` and `~/.agents/skills`, so with `--target all` it uses
the Claude Code copy and gets no folder of its own (two copies would load as duplicates). Install
it alone with `--target opencode` if you don't use Claude Code.

In Claude Code, start a new session and type `/decision-flow`, or just ask. In Codex, restart it,
check `/skills`, and use `$decision-flow`. In pi, start a new session. In opencode, restart it;
the skill shows in its skill tool. Reinstalling moves the previous copy to
`~/.critique/skill-backups/`. `--link` symlinks to the package, so edits in the repo show up at
once.

Runs the skill makes are saved with the session that made them: Claude Code is detected from its
environment, the others from the process that started `critique-flow`, and the skill passes
`--harness` and `--label` where it can. After the user decides, the skill records the decision and
later its outcome. See [Sessions, audit, telemetry and backups](audit-and-telemetry.md).

A copied install includes `scripts/critique-flow`, which runs this checkout with its own Python.
The skill therefore works from a plain virtual environment without `pip install -e .`. If you
move the checkout or delete its `.venv`, reinstall the skill.

## What a session looks like

1. **Frame.** The assistant restates the decision, options and constraints, and writes the
   question to a file.
2. **Mode.** It runs `doctor`. If no model is ready it falls back to host mode and says why.
3. **Pick a flow.** It runs `suggest` and recommends one of the top two or three, or drafts a
   custom flow and validates it.
4. **Estimate and confirm.** It shows calls, rough cost, routes (your login or an API key) and
   which providers will receive the question, then **waits for your yes** before any real-model
   run. Fake runs and host mode need no yes.
5. **Run and report.** It leads with the recommendation and confidence, then who decided, each
   position, dissent, stop reason, calls and cost, and where the run is saved.

### Guided choices

In Claude Code, you can ask the assistant to "use ask-user-question". It then turns each choice
into a short multiple-choice prompt: the flow (with a recommended option), the personas (the full
list, split across several questions because each question holds at most four options), the
model, the budget cap, and whether to save the flow. This works well for building a custom panel
quickly. Ask for "the full list of personas" if a shortened list was offered.

### Custom models in the skill

The skill uses the built-in registry. To have it run a model the registry doesn't define, ask it
to use a `--models` file (see [Models](models-and-accounts.md#using-your-own-registry)). The
`opus`, `sonnet` and `haiku` aliases already point to the Claude 5.5 family.

## Modes

- **Engine mode:** real models, one independent call per agent, through your login or API keys.
  In Codex, the command needs network access approved.
- **Host mode:** no keys, no network. The assistant plays every agent: `plan` gives it the next
  calls, it answers each from that agent's prompt only, and `record` builds the record
  (`mode: host`). Use it for rehearsal or for structured thinking. One model played everyone, and
  the report says so.

Runs from the skill go to the same local history, so `critique-flow ui` replays them.

## Rules the skill follows

- It never puts API keys in commands, files or flows, and never prints a keys file.
- It never raises a flow's cost cap or `--budget` without your yes.
- It treats a flow from someone else as untrusted prompt text, and reads its roles before
  running it.
- It doesn't add its own verdict unless you ask, and labels it when it does.
