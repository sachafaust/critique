# Reading a decision record

A record looks precise: a recommendation, a confidence to three decimals, a tally. This page is
about how much weight each part can bear.

## Confidence means different things

| How the flow ended | What `confidence` is | How to read it |
| --- | --- | --- |
| `vote` | The winner's share of the tally | **Agreement, not certainty.** 10 of 11 votes gives 0.91 even if every voter said 0.72. Look at `positions[].confidence` for how sure they were. |
| `peer_review` | The best-ranked answer's own confidence | One agent's self-rating, picked by peers. |
| `synthesize`, `debate_judge`, `single` | The final agent's own `CONFIDENCE:` line | The decider's self-rating after reading everyone. Often the best-calibrated of the three. |

A 0.66 from a meta chair that weighed five methods can be stronger evidence than a 1.0 from a
vote.

## Dissent may be empty even when there is disagreement

The `dissent` field is filled only when the flow ends with a `vote` (agents who voted for another
option) or a `peer_review` (agents whose recommendation differs from the winner). A
`synthesize`-ended flow always shows `dissent: []`. The chair's rationale usually names the
dissenters, so read it.

## Agreement on one model is correlated evidence

When every persona runs on the same model, the answers share that model's knowledge, blind
spots and habits. In practice you'll see near-identical numbers in nearly the same words across
"different" experts. Treat a panel on one model as **one model's view through several lenses**:

- useful for coverage (the panel surfaces considerations one prompt would miss);
- weak as independent confirmation.

To get real independence, mix vendors (`gpt` through a Codex login or key, `gemini-flash`,
`grok`), or use adversarial methods (debate, red team) that force a counter-case.

## Labels vs substance

Votes force a choice among labels such as `buy-now`, `wait` and `dont-invest`. Two agents can
pick different labels and recommend nearly the same action: "don't, but at most 1–2% as
speculation" against "buy 1–3%". Read the positions before you conclude there was a real split.
A good judge or meta chair will point this out.

## Models don't have live data

Agents reason from what the model knows. They don't see today's prices, news, or your systems.
When a record contains precise current-looking figures (a price threshold, a date, an incident
detail), treat them as **unverified**. Good deciders say so in an "Assumptions" section; check
for it.

## Cost: estimate vs actual

`estimate` assumes about 2,000 input and 800 output tokens per call. Real runs with strong models
writing full analyses commonly come in **2–4× higher**, and more for flows where later steps read
many long answers. The record's `cost_usd` is the real figure:

- **API key:** what you're billed (standard rates, no caching discounts assumed).
- **Claude Code login:** the API-equivalent figure Claude Code reports. The usage counts against
  your plan.
- **Codex login:** worked out from the prices in `models.yaml`.

`cost_complete: false` means some model had no price in the registry.

## The decision frame

Flows with framing agents add `frame` to the record: the eigenquestion, its 2x2, `current` and
`target` quadrants (`tl`, `tr`, `bl`, `br`), `resolution_type` (`prioritize`, `sequence` or
`forced_pick`), `cascade`, and when a gatekeeper ran, `scope` and `gates`. The record's frame is
the latest one written, usually the chair's; earlier frames are on each contribution. A failed
test in `gates` means the latest tested candidate failed it, which is worth reading before you
act on the frame. `recommendation` still holds the final agent's one-line recommendation.

## Stop reasons

| Stop reason | Meaning |
| --- | --- |
| `completed` | Ran every step. |
| `completed; loop converged after N iteration(s)` | An `iterate_until` reached its threshold. |
| `completed; loop stopped at the N-iteration limit without converging` | The critics never cleared the bar. The remaining objections are the useful output. |
| `budget_exceeded: cost cap …` / `call limit of N reached` | Stopped early. The record holds what ran. Exit code 3. |

## A short checklist before acting on a record

1. What decided it: a vote, a peer ranking, or a chair? (`decided_by`)
2. What does the confidence measure here? (table above)
3. Did the decider state its assumptions, and are any of them facts you can check?
4. Is the disagreement about substance, or only about labels?
5. Did every agent run on one model?
6. Did a different method, run separately, reach the same answer?
