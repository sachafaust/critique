# Host mode: playing a flow yourself

In host mode you answer every agent's call. The CLI decides the order, builds each agent's
prompt (persona, role, the question, what the agent is allowed to see), and turns your answers
into the same decision record a real run produces: vote tallies, loop thresholds, dissent.

## With the CLI

1. Write the question to `q.txt`. Create an empty `answers.md`.
2. Run:

   ```
   critique-flow plan <flow> -f q.txt --answers answers.md --json
   ```

   The result has `status` and `calls`. Each call has `call_index`, `agent`, `persona`, `role`,
   `step`, `iteration`, `instruction`, `options`, `system` and `prompt`.
3. For each call, take on the `system` text as your identity and answer the `prompt`. Use only
   what the prompt shows: it already contains the contributions this agent is allowed to see.
   Calls returned together are independent. Answer each one fresh, without reusing another
   call's reasoning. Where the harness has subagents (Claude Code's Agent or Task tool,
   opencode's subagents), give each call to its own subagent with the system text and the
   prompt, which keeps the answers independent. In Codex and pi, answer them one at a time.
4. End every answer with these lines:

   ```
   RECOMMENDATION: <the decision, in one line>
   CONFIDENCE: <0 to 1>
   SCORE: <0 to 1, the quality of the proposal under review, if any>
   VOTE: <exactly one of the options>      (only when the call lists options)
   ```

   Be honest with CONFIDENCE and SCORE: loops (`iterate_until`) stop when they reach a
   threshold, so inflated numbers end the review early.
5. Append the answers to `answers.md`, each under its own header:

   ```
   === call 3 · skeptic ===
   Your answer as the skeptic...
   RECOMMENDATION: Wait for the pilot results
   CONFIDENCE: 0.6
   SCORE: 0.5
   ```

   `answers.md` can also be JSON lines: `{"call_index": 3, "agent": "skeptic", "text": "..."}`.
6. Run `plan` again. Repeat until `status` is `complete`. Later calls depend on earlier answers,
   so you only ever get the next batch.
7. Build and save the record:

   ```
   critique-flow record <flow> -f q.txt --answers answers.md --json
   ```

   The record has `mode: "host"` and is saved to the local history, where
   `critique-flow ui` can replay it. Use `--no-save` to skip saving.

Keep the question file unchanged between calls: the prompts, and so the call numbers, depend on
it. If you change an earlier answer, every later call may change too, so ask for the plan again.

## Without the CLI

When `critique-flow` isn't installed (for example on claude.ai), work from the files next to
this one: `flows/<id>.yaml` for the built-in flows and `personas.md` for each persona's
identity. Pick a flow the same way, then run it by hand:

- **Context:** each agent sees the question plus the latest answer from every agent that has
  spoken so far. Agents in one `parallel` step all see the same snapshot from before the step.
- **single / synthesize:** one agent answers (synthesize: weighs all contributions and decides).
- **sequential:** agents answer in order, each seeing the ones before it.
- **parallel:** agents answer independently from the same snapshot.
- **debate_judge:** for each round, the `for` agents argue for, then the `against` agents argue
  against; then the judge decides.
- **vote:** each agent votes for one option. `majority` counts votes; `confidence_weighted`
  adds up each voter's confidence. A tie goes to `tie_break` if set.
- **iterate_until:** repeat the `do` steps; after each round, average (`mean`) or take the
  lowest (`min`) `confidence` or `score` of the `until` agents, and stop when it reaches `gte`,
  or after `max` rounds.

The decision is the vote winner if the flow ends with a vote, otherwise the last agent's
recommendation. Report it with the format in SKILL.md section 7, and say that the flow was run
by hand by one model, without the engine.
