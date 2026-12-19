# The app

```bash
critique-flow ui                 # http://127.0.0.1:8765, opens your browser
critique-flow ui --port 9000 --no-browser
```

The app is a small local web server (Python standard library only). It reads and writes the
same `~/.critique` folder as the CLI and the skill, so every run from any of them shows up here.
Stop it with Ctrl-C. To pick up new runs or code changes, restart it: stop the process and run
`critique-flow ui` again.

## A two-minute tour

```bash
critique-flow run --style frame-then-council -q "Should we rewrite billing this quarter?" --fake
critique-flow ui
```

1. **Runs** lists the rehearsal you just made. Open it: the **Replay** shows the diagram lighting
   up step by step beside the conversation, the 2x2 frame, a checkpoint card, and the decision
   card at the end.
2. Press play, or switch **Conversation** to **Stages** to see one card per step.
3. On the decision card, accept the decision and set a review date. **Sessions** now shows it
   under the session that made it.
4. **Ask** a new question, pick a suggested flow and **Rehearse free**, or open it on the canvas
   and change a persona.
5. **Notebook** shows your decisions over time; **Insights** compares flows, decision styles and
   models once you have a few runs (turn on rehearsals to include fake runs).

## Areas

- **Ask.** Type the decision you face. The app suggests the flows that fit it best, each as a
  small diagram with its agents, calls and cost. With a live model it can also draft a custom
  flow that you refine by chatting. From any suggestion you can **Rehearse free** (fake model),
  **Run live**, or open it on the canvas. Recent decisions appear below as cards: the question,
  the answer, and buttons to replay the run or ask again.
- **Library.** Every flow, built-in and your own, with its "use when" line. Open one to edit it.
- **Canvas editor.** The flow is laid out as a diagram, with loops drawn as frames. Each agent
  is an avatar chip, and each step says what its agents read (the question, everyone so far, or
  the anonymous answers they review). Click a step or agent to edit it in the inspector, add steps
  from the palette, and see validation problems and the call and cost estimate as you go. The
  YAML tab shows exactly what will be saved. **▶ Run and watch** is the first toolbar button.
  **Runs of this flow** lists past runs, and the canvas can paint the last run onto the diagram:
  answers, confidences, who agreed with the decision, vote counts and peer ranks.
- **Replay.** Every run opens as a visual replay. The diagram lights up step by step, with links
  from the agents being read to the agent reading them. Next to it is the whole conversation as
  chat bubbles:
  - who spoke (persona and model);
  - what each agent saw (click a context chip to jump to the message it came from);
  - what it said, with "What it was asked" to see the full prompt;
  - the outcome of each step (vote tallies, loop rounds, the judge's ruling, the decision).

  Switch from **Conversation** to **Stages** to see each step as one card, with each agent's
  answer a tab away or all of them side by side. Play turn by turn or in real time at 1–8×, scrub
  the timeline (one lane per agent), or follow a run while it's still going. Under the
  conversation, the decision card lets you accept, reject or supersede the decision, write the
  outcome you expect and a date to review it, later say whether it turned out right, partly or
  wrong, and rate it. It also lists the run's audit trail and offers its OpenTelemetry trace.

  When agents write a decision frame (the `eigenquestion-*` flows), each one is drawn as a 2x2
  under its message: the eigenquestion, a name for each quadrant, ★ where things stand today, a
  dashed "heading here" quadrant for the resolution, the resolution type, and the tests it passed
  or failed. The decision card shows the final frame with the decisions it settles.

  Runs started from `/decision` or with `--style` show their **Style** and **Profile** in the
  header. Each checkpoint is a card in the conversation, marked "steered" with the owner's words
  when they changed the course. When your profile sets delegation rules, the decision card says
  whether an agent may **decide** alone, should **propose** it for your yes, or must **escalate**,
  with the chair's reason. Runs from the app use your default profile.
- **Runs.** Every run on this machine, newest first, with search, a filter by flow, and a switch
  to hide rehearsals.
- **Sessions.** Decisions grouped by the agent session that made them (Claude Code, Codex, pi,
  opencode, the app): how many were accepted, how many turned out right, what's due for review,
  a status bar per session and recent changes from the audit log. **Download backup** saves
  everything as one zip, and **Check the audit log** verifies nothing was edited. See
  [Sessions, audit, telemetry and backups](audit-and-telemetry.md).
- **Notebook.** Your decisions over time. Each question groups its runs, with a confidence chart,
  a table of runs and a side-by-side compare. **Insights** sums cost, calls, time and feedback by
  flow, decision style, model and agent.

Rehearsals with the fake model take simulated thinking time in the app, so the replay has
something to show. The CLI fake model stays instant.

## Local history

Each run is one JSON file, `~/.critique/runs/<run_id>.json`, holding the full conversation,
prompts, timings and cost. `critique-flow history` lists runs, and `--no-save` skips saving one.
Saved flows live in `~/.critique/flows/<id>.yaml`.

## Security

The app is meant for your own machine. It listens on 127.0.0.1 by default and:

- rejects requests whose Host header isn't a loopback name, which blocks DNS rebinding;
- accepts POSTs only as JSON, only from its own origin, with a 1 MB body limit;
- serves a fixed list of static files with a strict Content-Security-Policy and no framing;
- saves flows only with safe ids, only into the flows folder;
- never accepts API keys from the browser.

All text from models and personas is inserted into the page as text, never as HTML. Don't run it
with `--host 0.0.0.0` on a shared network.
