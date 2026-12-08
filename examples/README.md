# Examples

Flows and questions from real decision sessions, ready to rerun. Each flow uses the `opus` alias
(Claude Opus 5.5). Rehearse for free with `--fake`, and check the cost with `estimate` before a
real run.

## Flows

| Flow | Pattern | Panel | Calls |
| --- | --- | --- | --- |
| `longevity-panel` | Expert panel + synthesis | Musk, Sima, Andreessen + chair | 4 |
| `sdlc-risk-panel` | Expert panel + synthesis | 9 personas + chair | 10 |
| `btc-bull-bear` | Bull vs bear debate | 4 v 4 + judge | 17 |
| `btc-red-team` | Red team the plan | Conrad (blue), 4 red + judge | ≤ 17 |
| `btc-delphi` | Delphi, two rounds, then vote | 11 + facilitator | 34–35 |
| `btc-premortem` | Pre-mortem, then vote | 11 + chair | 23–24 |
| `btc-subpanels` | Sub-panels by lens, then vote | 11 + 3 sub-chairs | 17–18 |
| `btc-meta` | Meta chair over other records | 1 | 1 |
| `btc-all-in-one` | All five methods as stages of one flow | 11 + 8 deciders | ≈ 110 |

The `btc-*` flows were written for `questions/bitcoin.txt`, and some step instructions mention
Bitcoin. Swap the wording for your own question.

## Run one

```bash
critique-flow run examples/flows/longevity-panel.yaml -f examples/questions/longevity.txt --fake
critique-flow estimate examples/flows/longevity-panel.yaml
critique-flow run examples/flows/longevity-panel.yaml -f examples/questions/longevity.txt --budget 2
```

## Several methods, then a meta chair

```bash
Q=examples/questions/bitcoin.txt
for f in bull-bear red-team delphi premortem subpanels; do
  critique-flow run examples/flows/btc-$f.yaml -f $Q --budget 10 --json > out-$f.json
done
python examples/meta_synthesis.py $Q out-bull-bear.json out-red-team.json out-delphi.json \
  out-premortem.json out-subpanels.json > meta_q.txt
critique-flow run examples/flows/btc-meta.yaml -f meta_q.txt --budget 2
```

Expect about 110 calls in total. See the [cookbook](../docs/framework/cookbook.md#multi-framework-comparison-with-a-meta-chair)
for what this showed compared with the all-in-one flow.

These are examples of method, not advice. Personas are perspectives modelled on public figures,
not their views.
