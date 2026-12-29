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
