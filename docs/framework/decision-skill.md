# The /decision skill: styles, profiles, checkpoints and delegation

`/decision` is the everyday way in. You bring a decision; it picks a way of deciding (a
**style**), shapes every agent with how you like decisions made (your **profile**), can pause for
you partway (a **checkpoint**), and ends with a call that says whether an agent may act on it
alone (**delegation**). Every run is a normal decision record, so it replays in the app and shows
up in Sessions, the audit log, traces and backups.

The `decision-flow` skill is still there for building, editing and comparing flows. `/decision`
is for deciding.

```
/decision should we rewrite billing this quarter?
/decision frame: why does planning keep stalling?
/decision stress our plan to move to weekly releases
/decision council-blind --engine pick a vector database
```

## Install

```bash
critique-flow install-skill                        # both skills, every harness
critique-flow install-skill --skill decision       # just /decision
```

`--skill decision|decision-flow|all` (default all) works with every other `install-skill` option.
`--zip DIR` writes one zip per skill. See [The decision-flow skill](skill.md#install) for targets
and folders.

## Styles

A style is a named way of deciding, mapped to a flow. List them with `critique-flow styles`.

| Style | Flow | Stages | Use it when |
| --- | --- | --- | --- |
| `quick` | quick-advisor | converge | It's small or reversible and you want one strong second opinion. |
| `council` (default) | council-advisors | explore, converge | Most decisions: advisors answer alone, a chair writes the call with consensus, dissent, top actions and blind spots. |
| `council-blind` | council-advisors-blind | explore, converge | The council plus a blind peer ranking of the advisors' answers, so the chair sees which arguments held up. |
| `council-vendors` | council | explore, converge | Claude, GPT and Gemini answer and rank each other. Only meaningful in engine mode. |
| `frame` | eigenquestion-gated | frame, commit | You're stuck and suspect you're asking the wrong question. Variants: `frame:gated`, `frame:explode`, `frame:stances`, `frame:debate`. |
| `frame-then-council` | frame-then-council | frame, explore, converge, commit | Find the eigenquestion, pause for you, then advisors argue the two poles and a chair picks a resolution. |
| `stress` | stress-premortem | stress, commit | You've mostly decided: a pre-mortem and a red team attack it, and a chair says go, adjust or stop. Variant: `stress:red-team`. |

Any command that runs or plans takes `--style` in place of a flow id:

```bash
critique-flow run --style council-blind -f q.md --fake
critique-flow plan --style frame-then-council -f q.md --json
critique-flow estimate --style stress
```

How a style is picked: the one you name, else your profile's style for `--type` (strategy,
hiring...), else your profile's `default_style`, else `council`. `critique-flow styles --type
strategy` shows the pick and why. The record keeps the style, and Insights compares how often
each style's decisions turned out right once you record outcomes.

## Your decision profile

A profile is a short YAML file that says how you decide. Every agent reads a short form of it;
the deciders (a synthesizing chair, a debate judge, or the last agent of a flow without either)
read all of it.

```bash
critique-flow profile --init      # writes ~/.critique/profile.yaml to edit
critique-flow profile             # shows the active one and its fingerprint
```

```yaml
name: profile
owner: Your name or team
principles:
  - Prefer reversible moves; buy information before committing.
  - Optimize for the customer a year from now.
risk:
  posture: Moderate. Accept downside that is survivable and visible early.
  one_way_doors: Slow down, get a second view, write down what would make us stop.
  two_way_doors: Decide quickly and set a review date.
evidence:
  trust: [customer data, production metrics]
  discount: [vendor claims, anecdotes]
horizon: 12 months
output:
  - Lead with the call and a confidence.
  - Keep dissent visible; don't average it away.
delegation:
  decide: [reversible choices inside these principles that cost under $500]
  propose: [anything that touches customers, money over $500, or another team's work]
  escalate: [hiring, firing, legal, security incidents, anything hard to reverse]
styles:
  strategy: frame-then-council
  architecture: council-blind
default_style: council
```

Which profile is used: `--profile NAME|PATH|none`, else `$CRITIQUE_PROFILE`, else
`HOME/profile.yaml`. Named profiles live in `HOME/profiles/NAME.yaml`
(`critique-flow profile --init --name team`). The record stores the profile's name and a
fingerprint of its contents, so you can tell which version shaped a decision.

Your own personas go in `HOME/personas/` (same format as the built-in ones) and are available to
every flow and style, without adding them to the repository.

## Checkpoints

A `checkpoint` step pauses a flow so the owner can steer it:

```yaml
steps:
  - iterate_until: { do: [single: framer, single: gatekeeper], until: {...}, max: 3 }
  - checkpoint: "Is this the right eigenquestion? Correct it, or say continue."
  - parallel: [pole_a, pole_b, outsider]
  - synthesize: chair
```

It makes no model calls. What happens there depends on how the flow runs:

| How it runs | At a checkpoint |
| --- | --- |
| `run` (no flag), the app | Carries on by itself. The record notes the checkpoint as `auto`. |
| `run --pause` at a terminal | Prints the question and waits for your words. |
| Host mode (`plan`) | Stops with `status: needs_input`, the checkpoint's question, and what the agents have said so far. |

In host mode, answer in the answers file:

```
=== checkpoint 1 ===
The real question is speed vs. reversibility, not cost. Weigh that.
```

Anything but "continue" (or "ok", "go", "yes", "proceed") is kept as the owner's words and given to every
later agent as "The decision owner said, at a checkpoint...". The replay shows each checkpoint as
a card, marked when the owner steered it.

## Delegation

When the profile has a `delegation` section, the deciders end their answer with a line:

```
DELEGATION: propose: touches the pricing page customers see
```

`decide` means an agent may act on the call alone, `propose` means it should draft the change for
the owner's yes, and `escalate` means it goes to the owner before anything happens. The record
keeps the level and the reason; the replay shows them under the call; traces carry
`critique.delegation`. The skill reports the level and never acts beyond it.

## Host mode with subagents

`/decision` defaults to host mode: the harness plays every agent, so advisors can use what the
session can see and nothing leaves it. In Claude Code and opencode each call goes to its own
subagent with only that agent's prompt; calls listed together run in parallel. In Codex and pi
the assistant answers each call itself, one at a time. The loop:

```bash
critique-flow plan --style frame-then-council -f q.md --answers answers.md --json
#   needs_answers -> answer every call under "=== call N · agent ==="
#   needs_input   -> ask the owner, write "=== checkpoint N ===" with their words
#   ready         -> build the record
critique-flow record --style frame-then-council -f q.md --answers answers.md --json
```

Add `--engine` to `/decision` (or run `critique-flow run --style ...`) for engine mode, where each
agent is an independent model call through your login or API keys. Say "use my keys" for keys
(including keys fetched from a vault, see [Keys kept in a vault](models-and-accounts.md#keys-kept-in-a-vault)),
or `--gateway` / "use Bifrost" to send every call through your gateway
(see [Through a gateway](models-and-accounts.md#through-a-gateway-bifrost-litellm)). The gateway is
never used unless you ask. The skill shows the estimate, including where the question goes, and
waits for your yes first.
