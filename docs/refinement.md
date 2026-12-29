# More computation within one decision

A second call to the temporal cell changes what the agent remembers. To
compare candidates more than once without advancing time, keep that update
outside the loop. The default model uses zero extra rounds.

| Quantity | Across decisions | Within the current decision |
| --- | --- | --- |
| State | One 128-vector per agent | One 32-vector per legal candidate |
| Input | Observation, previous state and elapsed time | Original candidate score features and the last round's mean |
| Updates | One for an agent that is due | 0–4, chosen when training |
| Lifetime | Until the next update or reset | Discarded after scoring |

Each round takes a snapshot of the mean over legal candidates, including
wait. Each candidate combines its own vector with that mean through one
shared affine layer. An additive connection retains its original score
features. No other agent's candidates enter the mean. The same weights are
used at every round. See the [equations and binary layout](models.md#file-layout).

The idea of reusing a block across depth also appears in
[Universal Transformers](https://arxiv.org/abs/1807.03819) and
[recurrent depth language models](https://arxiv.org/abs/2502.05171).
This experiment uses a pooled action set and a fixed number of rounds.
There is no adaptive stopping rule or additional environment observation.

## Try two rounds

From the repository root with the training dependencies installed, run

```sh
python -m examples.train --refinement-steps 2 --output artifacts/two
python -m examples.evaluate --models artifacts/two --library "$EM_LIBRARY" --check-reference
```

Use the [current shared library](results.md#commands) for the second command.
Set `EM_LIBRARY` to its path. Export records the trained depth in the file.
The C caller continues to submit one observation per due agent.

| FP32 file | K = 0 | K = 1, 2, 3 or 4 |
| --- | ---: | ---: |
| Warehouse | 399,236 B | 407,556 B |
| Patrol | 397,444 B | 405,764 B |

One extra layer adds 2,080 parameters regardless of the positive depth.
The work per additional round grows by 2,048 multiply-accumulates and
32 tanh evaluations for each legal option, plus pooling and additions.

## Paired evaluation

```sh
python -m examples.compare --refinement
python -m examples.summary artifacts/refinement/results.json
```

These commands use the [same training seeds and schedules](comparison.md#evaluation)
as the clock experiment. Only the readout depth changes. Every depth trains
from scratch. Identically shaped initial weights and minibatches match within
each seed. K = 0 is the deployed baseline. K = 1 adds both a layer and one
round. The comparisons against K = 1 isolate the effect of reusing that
layer with the same parameter budget. Each seed measures deliveries and
coverage on the mixed schedule, then on four other schedules.

The first seed also produces models in `artifacts/refinement/{cfc,r1,r2,r4}/`.
Use `--resume` if interrupted. The two baseline model files should match
the distributed weights on the reference training setup.

## A decision that needs comparisons

Four agents share 4–8 available resources. Each receives a queue position
and its own permutation of the same eight slots. The agent in position
three must pick the third cheapest available resource. Only the cost, a
legality mask and the agent's own position are visible. Host IDs never
enter the network. A team succeeds only if **all four** choose correctly.

| Extra rounds | Perfect teams | Teams with a duplicate claim | Agent in position 1 correct | Agent in position 4 correct |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 70.63% | 26.00% | 99.97% | 86.73% |
| 1 | 86.75% | 11.09% | 100.00% | 94.03% |
| 2 | 96.23% | 3.14% | 99.99% | 98.51% |
| 4 | 99.27% | 0.70% | 100.00% | 99.77% |

The first choice was already easy. Extra rounds helped the other agents
identify their place in the list. With exactly the same number of parameters,
four rounds improved the perfect-team rate over one by **12.52 percentage
points** (paired 95% t interval +7.86 to +17.18). All five paired differences
were positive. Two rounds improved it by 9.48 points (+4.97 to +14.00).
Duplicate claims exclude waits. A wait always fails the perfect-team test.

This is a synthetic ranking diagnostic. A host that knows this rule can
sort the list directly and get 100%. The host supplies queue positions,
so the test covers rank selection and leaves negotiation untested.
Each observation starts with zero memory. The measured benefit here comes
from computation within a decision.

```sh
python -m examples.priority --library "$EM_LIBRARY"
```

[Per-seed results](data/priority.json) use seeds 21001–21005. Each depth
uses 4,096 training teams, 640 updates of 128 sampled agents, and 2,048
new teams per seed with seed offset 500,000. Costs are sampled without
replacement from 64 evenly spaced values. The first seed's exported models
returned the same host IDs in C and PyTorch on all 32,768 decisions.

## Cost on a shared desktop

The [full-batch benchmark](data/depth-wall.csv) uses the warehouse model
from the first seed, eight peers, fifteen candidates and wait. It measures
the C API with AVX2 and FMA on the [same Windows host](results.md#runtime-measurements).
Each row follows 1,000 warm-ups and 10,000 calls per batch size.

| Extra rounds | 20 agents P50 | 20 agents P99 | 50 agents P50 | 50 agents P99 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.627 ms | 1.276 ms | 1.666 ms | 4.226 ms |
| 1 | 1.039 ms | 1.944 ms | 2.830 ms | 7.316 ms |
| 2 | 0.939 ms | 1.876 ms | 2.553 ms | 5.024 ms |
| 4 | 2.070 ms | 7.721 ms | 4.883 ms | 17.386 ms |

The runs used below-normal priority in order 0, 2, 4, 1 while a separate
single-thread training job was running. Load varied and some calls stalled
for over 200 ms. These data describe that run only. They cannot support a
speed ranking between K = 1 and K = 2. All three positive depths missed
the 5 ms P99 budget at 50 agents. The four-round model made zero illegal
choices in 100,000 randomized mask trials.

For example, on the [refinement revision](https://github.com/AiTian09/flockstep/commit/f8109bf46940362d4e8fb6dff8095a51c2bffdf7)
run the comparison above and then

```sh
./build-avx/edge_bench artifacts/refinement/r4/warehouse.emrl 10000
./build-avx/edge_bench artifacts/refinement/r4/warehouse.emrl stress
```
