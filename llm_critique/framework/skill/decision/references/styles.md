# Decision styles

`critique-flow styles` prints this list with your profile's defaults. Each style runs a flow;
the flow files are in `flows/` next to this file in a copied install.

Styles are built from five stages:

| Stage | What it does |
| --- | --- |
| frame | Find the question underneath and check its scope |
| explore | Independent views from several advisors |
| converge | Turn the views into one call |
| stress | Try to break the call before committing to it |
| commit | Resolution type, owner, clock and what stops |

| Style | Flow | Stages | Use it for |
| --- | --- | --- | --- |
| `quick` | quick-advisor | converge | Small or easy-to-reverse decisions where one good second opinion is enough. |
| `council` | council-advisors | explore, converge | Most decisions that deserve more than one view. Four advisors answer on their own; a chair writes the call with consensus, dissent, top 3 actions and blind spots. |
| `council-blind` | council-advisors-blind | explore, converge | When the strongest argument should win, not the loudest advisor. The council, plus a blind peer ranking before the chair. |
| `council-vendors` | council | explore, converge | Questions with nothing private in them, where model diversity matters. Claude, GPT and Gemini answer and rank each other blind. Engine mode only. |
| `frame` | eigenquestion-gated | frame, commit | Stuck or tangled decisions where the real question isn't clear. Finds the eigenquestion, draws its 2x2 and proposes a resolution. |
| `frame-then-council` | frame-then-council | frame, explore, converge, commit | Big, stuck, high-stakes decisions. Finds the eigenquestion, pauses for the owner, then advocates argue each pole and a chair picks a resolution. |
| `stress` | stress-premortem | stress, commit | A decision you have mostly made. Two pre-mortems and a red team attack it; a chair says go, go with changes, or stop, with tripwires. |

Variants, written `style:variant`:

- `frame:gated` (the default), `frame:explode` (explode into every open question and cluster),
  `frame:stances` (several framers from different stances, ranked blind), `frame:debate`
  (two framers debate, a judge picks).
- `stress:premortem` (the default) and `stress:red-team` (blue proposes and hardens, red attacks,
  for up to three rounds).

Choosing when the user doesn't say:

- Reversible, low stakes, or "what do you think": `quick`.
- A real choice between options with time to think: `council`; `council-blind` when a senior or
  persuasive voice could swamp the others.
- People keep arguing past each other, or it isn't clear what is being decided: `frame`.
- Large, slow to reverse, and stuck: `frame-then-council`.
- Already mostly decided, about to commit: `stress`.
