# The host loop in detail

## Files

- `q.md`: the question and context. Don't change it once the run starts: every prompt, and so
  every call number, depends on it.
- `answers.md`: starts empty. You append to it; you never rewrite earlier blocks.

## Plan

```
critique-flow plan --style <style> -f q.md --answers answers.md --json
```

The result has `status`, `style`, `style_chosen_by` and `profile`, plus:

- `calls` (when `needs_answers`): each has `call_index`, `agent`, `persona`, `role`, `step`,
  `iteration`, `instruction`, `options`, `system` and `prompt`.
- `checkpoint` (when `needs_input`): `checkpoint_index`, `prompt`, `positions` (each agent's
  latest recommendation and confidence) and `frame` (the latest eigenquestion and 2x2, if any).

## Answering calls

One subagent per call, with the `system` text as its identity and the `prompt` verbatim. The
prompt already holds everything this agent is allowed to see; the subagent may add facts from
files or docs about the question, but not other agents' answers. Every answer ends with the
lines its prompt asks for:

```
RECOMMENDATION: <the decision, in one line>
CONFIDENCE: <0 to 1>
SCORE: <0 to 1>
```

plus `VOTE:` when the call lists options, `RANKING:` for a peer review, the `EIGENQUESTION`
frame lines when the prompt asks for a frame, and `DELEGATION:` when the prompt asks for it
(only the chair, and only when the profile has delegation rules).

Append in call order:

```
=== call 4 · chair ===
<the chair's answer>
RECOMMENDATION: Sequence: stabilize billing for a quarter, then rewrite the ledger
CONFIDENCE: 0.7
SCORE: 0.6
DELEGATION: propose: touches customers' invoices
```

## Checkpoints

Show the user the checkpoint and wait for them. Append:

```
=== checkpoint 1 ===
The real tradeoff is reliability vs speed of change, not rewrite vs patch.
```

or `continue` when they have nothing to add. What they say is shown to every later agent as the
owner's steer.

## Record

```
critique-flow record --style <style> -f q.md --answers answers.md --json
```

Exit code 5 means a call or checkpoint still needs an answer; nothing was saved. The record is
saved to the local history with `mode: "host"`, the style, the profile's name and fingerprint,
the checkpoints and the delegation.

## Answers as JSON

`answers.md` can instead hold JSON lines: `{"call_index": 4, "agent": "chair", "text": "..."}`
and `{"checkpoint": 1, "text": "..."}`.
