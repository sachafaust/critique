# Cookbook of decision patterns

Each pattern below has a diagram, when to use it, the YAML shape, and real numbers from runs on
Opus 5.5 through a Claude Code login, re-priced at the current $4/$20 per million tokens. Your
costs will vary with question length and answer length.

Ready-to-run versions are in [`examples/flows/`](../../examples/flows/).

| Pattern | Best for | Typical calls | Built-in |
| --- | --- | --- | --- |
| [Expert panel + synthesis](#expert-panel--synthesis) | Open questions: "what are the risks?" | panel + 1 | `expert-panel-synthesis` |
| [Panel vote](#panel-vote) | Fixed answers: go / no-go / defer | 2 × panel (+1) | `panel-vote` |
| [Bull vs bear debate](#bull-vs-bear-debate) | Forcing a real counter-case | sides × rounds + 1 | `design-debate` |
| [Red team the plan](#red-team-the-plan) | Turning a "yes" into rules that hold | up to 1 + rounds × (reds + 1) + 1 | `red-blue-team` |
| [Delphi](#delphi) | Seeing who changes their mind | 3 × panel + 1 | example |
| [Pre-mortem, then vote](#pre-mortem-then-vote) | Risks and signals, beating groupthink | 2 × panel + 1 | example |
| [Sub-panels by lens](#sub-panels-by-lens) | Stopping a large faction from outvoting the rest | panel + lenses (+1) | example |
| [Council with blind peer review](#council-with-blind-peer-review) | Picking the best of several answers | 2 × panel + 1 | `council` |
| [Find the eigenquestion](#find-the-eigenquestion) | Stuck decisions where people answer different questions | 3 to 10 | `eigenquestion-*` (four) |
| [Creator and critics](#creator-and-critics) | Improving a draft | rounds × (1 + critics) | `creator-critic` |
| [Multi-framework + meta chair](#multi-framework-comparison-with-a-meta-chair) | High-stakes calls where method bias matters | sum + 1 | example |

---

## Expert panel + synthesis

```
 ┌────────┐ ┌────────┐ ┌────────┐
 │expert 1│ │expert 2│ │expert 3│   parallel: independent
 └───┬────┘ └───┬────┘ └───┬────┘
     └──────────┼──────────┘
                ▼
          ┌───────────┐
          │   chair   │──▶ one decision, agreements, disagreements, named dissent
          └───────────┘
```

Use it for open questions where you want a ranked answer, not a choice among options.

```yaml
steps:
  - parallel: [sima, russinovich, faust]
  - synthesize: chair
```

Observed: 3 experts + chair = 4 calls, ≈ $0.26. 9 experts + chair = 10 calls, ≈ $0.92. The
chair's text names dissent, but the record's `dissent` field stays empty because the flow
doesn't end on a vote.

## Panel vote

```
 ┌──────── all experts in parallel ────────┐
 └──────────────────┬──────────────────────┘
                    ▼
 ┌──────── each votes: buy | wait | no ─────┐──▶ tally (confidence-weighted)
 └──────────────────┬──────────────────────┘     tie? ──▶ chair breaks it
                    ▼
               winner + dissenters
```

Use it when the answer is one of a few options and you want to see the split.

```yaml
steps:
  - parallel: [a, b, c, d]
  - vote: {agents: [a, b, c, d], options: [go, no-go, defer], method: confidence_weighted, tie_break: chair}
```

Observed: 11 voters = 22 calls, ≈ $1.90. Watch out: the record's confidence is the winner's
**vote share**, so 10 of 11 votes reads as 0.91 even when every voter was only ~0.72 sure.

## Bull vs bear debate

```
   FOR side                                    AGAINST side
 ┌──────────────┐   round 1: open          ┌──────────────┐
 │ a, b, c, d   │ ───────────────────────▶ │ e, f, g, h   │
 │              │ ◀─────────────────────── │              │
 └──────┬───────┘   round 2: rebut         └──────┬───────┘
        └──────────────┐       ┌──────────────────┘
                       ▼       ▼
                    ┌─────────────┐
                    │    judge    │──▶ ruling + strongest unrefuted argument
                    └─────────────┘
```

Use it when a panel would otherwise agree too easily. It's the cheapest way to force a counter-case
when every agent runs on one model.

```yaml
steps:
  - debate_judge: {for: [andreessen, musk, dalio, jobs], against: [buffett, feynman, voss, pichai], judge: judge, rounds: 2}
```

Observed: 4 v 4, 2 rounds = 17 calls, ≈ $1.51. In practice the sides often converge on the
substance by round 2 while keeping different labels. A good judge says so.

## Red team the plan

```
 ┌──────────────────┐
 │ BLUE drafts plan │
 └────────┬─────────┘
          ▼
 ┌──────────────────┐     ┌───────────────────────────┐
 │ RED attacks,     │────▶│ every red SCORE ≥ 0.8 ?   │──yes──▶ judge signs off
 │ scores the plan  │     └────────────┬──────────────┘
 └────────▲─────────┘                no│ (max 3 rounds)
          │        BLUE hardens        │
          └────────────────────────────┘
```

Use it to turn a decision into a concrete, tested set of rules: size, entry, exit, custody,
kill switches.

```yaml
steps:
  - single: {agent: conrad, instruction: "Blue team: draft a concrete policy …"}
  - iterate_until:
      max: 3
      until: {agents: [buffett, feynman, voss, dalio], field: score, aggregate: min, gte: 0.8}
      do:
        - parallel: {agents: [buffett, feynman, voss, dalio], instruction: "Red team: attack the latest plan. SCORE is how well it holds (0 to 1)."}
        - single: {agent: conrad, instruction: "Blue team: harden the plan against every attack. Restate it in full."}
  - synthesize: judge
```

Observed: 17 calls, ≈ $1.86. With `aggregate: min` and four demanding red teamers, the loop
often hits the round limit without converging. The stop reason says so. Treat it as "these
risks remain", not as a failure. Red teams are also where models produce precise thresholds
(price levels, percentages) from memory. Check those before you rely on them.

## Delphi

```
 ROUND 1 (independent)       FEEDBACK                  ROUND 2 (revise)          VOTE
 ┌───────────────────┐   ┌────────────────────┐   ┌────────────────────────┐   ┌───────┐
 │ panel in parallel │──▶│ facilitator writes │──▶│ panel in parallel, each│──▶│ panel │
 └───────────────────┘   │ unattributed       │   │ revises or holds, says │   │ votes │
                         │ summary            │   │ what changed its mind  │   └───────┘
                         └────────────────────┘   └────────────────────────┘
```

Use it to see whether a dissent is answered or spreads, and who updates.

Limit: the summary is unattributed, but round-2 agents can still read colleagues' named round-1
answers on the blackboard. The engine can't hide them. This is Delphi-like, not truly
anonymous.

Observed: 11 panelists = 34 calls, ≈ $3.94. This is the most expensive single pattern here.

## Pre-mortem, then vote

```
 ┌───────────────────────────────────────────┐
 │ "It's 5 years later and this decision was │  panel in parallel
 │  a disaster. What happened?"              │
 └─────────────────────┬─────────────────────┘
                       ▼
 ┌───────────────────────────────────────────┐
 │ chair ranks failure modes                 │
 │ (likelihood × impact, avoidable or not)   │
 └─────────────────────┬─────────────────────┘
                       ▼
 ┌───────────────────────────────────────────┐
 │ panel votes, having seen the list         │──▶ decision
 └───────────────────────────────────────────┘
```

Use it when risks and change signals matter more than the headline. Ask about both directions:
"for having acted, and for having stayed out".

Observed: 11 panelists = 23 calls, ≈ $2.38.

## Sub-panels by lens

```
 ┌─ MACRO / VALUE ─┐   ┌─ TECH / ADOPTION ─┐   ┌─ BEHAVIOR ─┐
 │ 3 personas      │   │ 5 personas        │   │ 3 personas │      all 11 in parallel
 └───────┬─────────┘   └────────┬──────────┘   └─────┬──────┘
         ▼                      ▼                    ▼
   macro chair            tech chair          behavior chair       one single step each
         └──────────────┬───────┴────────────────────┘
                        ▼
                3-way vote (+ tie-break)  ──▶ each lens weighs the same
```

Use it when one group (say, five tech optimists) would outvote a smaller group by sheer numbers.

Limit: each sub-chair can see the whole panel. "Synthesize only your sub-panel" is an instruction,
not a boundary. Aggregating to three chairs can also erase individual dissent: one run reported
confidence 1.0 after a lone dissenter disappeared inside a sub-panel.

Observed: 11 panelists + 3 chairs = 17 calls, ≈ $1.46.

## Council with blind peer review

```
 answer A ─┐      each agent ranks A, B, C blind      ┌─▶ average ranks
 answer B ─┼─▶  (doesn't know who wrote which)  ──────┤
 answer C ─┘                                          └─▶ chair writes final answer
```

The built-in `council` flow follows the pattern popularised by Andrej Karpathy's llm-council.
Three models from different vendors answer, each ranks all three answers blind, and a chair
writes the final answer from the answers, reviews and ranking. Mixing vendors is what makes
this pattern work.

## Find the eigenquestion

```
 stuck decision ─▶ scope check ─▶ candidates ─▶ tests (first failure rejects) ─▶ 2x2 ─▶ resolution
```

Some decisions go round in circles because people are answering different questions. An
eigenquestion is the one question whose answer settles most of the others, framed as two
alternatives a reasonable person would defend: consistency vs comprehensiveness, delicious vs
nutritious, commit vs adapt. The flows ask framing agents for a decision frame (`frame: true`),
and the app draws it as a 2x2 with where things stand today, where the resolution heads, the
resolution type and the tests the frame passed.

Four built-in flows find one in different ways, so you can compare them on the same question:

| Flow | How it works | Calls |
| --- | --- | --- |
| `eigenquestion-explode` | One framer checks scope, explodes the decision into questions, clusters them and picks the cluster that causes the others. A gatekeeper runs the tests; a chair resolves. | 3 |
| `eigenquestion-stances` | Four framers look through different lenses at once (time horizon, fidelity vs scope, signal timing, standard of good), rank each other's candidates blind, and a chair resolves from the best-ranked. | 9 |
| `eigenquestion-gated` | A framer proposes and two gatekeepers (the tradeoff, the cascade) score it; the framer starts again from the failing test until both reach 0.8, up to three rounds. | up to 10 |
| `eigenquestion-debate` | A framer finds the poles, an advocate argues each for two rounds, and a chair picks the resolution type. | 6 |

The tests a gatekeeper runs: the two poles are independent; each has someone who would defend
it; all four quadrants are possible; answering it settles at least two named downstream
decisions; it faces customers or the world, not internal process; the losing pole stops a real
piece of work; it is still the decision that was asked about; and it is a cause, not an effect.
Decisions with a deadline within days, one owner with a clear mandate, or that can be reversed
within a week are out of scope: just decide.

The frame proposes; the people who own the decision commit.

## Creator and critics

A creator drafts, critics score, the creator revises, until the critics' score clears the bar.
Use it for documents and proposals, not decisions. Built-in: `creator-critic`.

---

## Multi-framework comparison with a meta chair

When the decision matters, run **several methods on the same question** and have a neutral
chair compare them. Agreement across methods that ran independently is stronger evidence than
any single method's confidence.

There are two ways to build it, and they give different answers.

### A. Separate flows + meta flow (recommended)

```
                   ┌─▶ debate ──────────▶ record 1 ─┐
                   ├─▶ red team ────────▶ record 2 ─┤
 same question ────┼─▶ Delphi ──────────▶ record 3 ─┼──▶ meta question ──▶ META CHAIR
 same panel        ├─▶ pre-mortem+vote ─▶ record 4 ─┤    (question + each      (1 call)
                   └─▶ sub-panels ──────▶ record 5 ─┘     record's decision,
                     each on its own blackboard           vote, dissent and
                                                          rationale)
```

Each method keeps its own blackboard, so later methods can't anchor on earlier ones. The engine
has no built-in way to feed one flow's output into another, so a small script packs the records
into the meta flow's question file:
[`examples/meta_synthesis.py`](../../examples/meta_synthesis.py).

```bash
for f in debate red-team delphi premortem subpanels; do
  critique-flow run examples/flows/btc-$f.yaml -f q.txt --budget 10 --json > out-$f.json
done
python examples/meta_synthesis.py q.txt out-*.json > meta_q.txt
critique-flow run examples/flows/btc-meta.yaml -f meta_q.txt --budget 2
```

### B. One flow with every method as a stage

```
 question ─▶ [debate] ─▶ [red team] ─▶ [Delphi] ─▶ [pre-mortem] ─▶ [sub-panels] ─▶ FINAL CHAIR
                 └── every stage reads every earlier stage's answers ──┘
```

Simpler to run: one record and one replay. But stages anchor on each other, context grows each
stage, and a budget stop cuts off everything after it. Give each stage its own judge or chair so
its conclusion stays on the blackboard, and raise `max_calls` above the 50 default.

### What a real comparison showed

Same question ("Is it time to invest in Bitcoin?"), same 11 personas, all on Opus 5.5:

| | A. Separate + meta | B. All-in-one |
| --- | --- | --- |
| Call | Buy now, small and staged (1–2% default, 5% cap) | Buy now **only if you pass the gate**; 0% for most people, 1% if you qualify, 3% cap |
| Calls | 109 | 109 |
| Cost (re-priced) | ≈ $11.30 | ≈ $17.90 |
| Time | ≈ 22 min | ≈ 24 min |

The all-in-one version grew **steadily more cautious**: the red-team stage moved the default to
0%, the pre-mortem shifted attention to investor behaviour, and later stages built on both. Its
own final chair listed where stages had anchored on earlier ones, such as stage 1's numbers that
were never challenged. Same number of calls, about 60% more cost, because each stage carried every
earlier stage's answers.

The finding that held in **both** designs is the one to trust.

Things the meta chair did well that are worth asking for in its instruction: separating
disagreements of *method* from disagreements of *substance*; discounting vote-share
"confidence"; noting that agents running on one model are correlated evidence.
