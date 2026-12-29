# Does a per-agent time signal help?

The runtime needs correct per-agent clocks even if a particular problem can
be solved using the current observation alone. This experiment asks a
narrower question. On two synthetic imitation tasks, what changes when the
policy receives elapsed time?

## Matched training

| PyTorch policy | Memory module | Warehouse parameters | Patrol parameters |
| --- | --- | ---: | ---: |
| MLP | Two affine layers with tanh, width 438, no recurrent state | 99,721 | 99,273 |
| GRU | 92-wide input projection, 128-wide GRU cell | 99,713 | 99,265 |
| Fixed CfC | 128-wide cell, normalized time always 1 | 99,793 | 99,345 |
| CfC | Same cell, per-agent normalized time | 99,793 | 99,345 |

MLP and GRU receive elapsed time as an input. All four policies use the
same self, peer and action encoders and the same candidate scorer. Each
pair shares their initial weights, training records and minibatch draws.
Only the two CfC policies share the same initial memory module. The fixed
variant sets the time argument to one during **both** training and evaluation.

For each task the training seeds are 7921, 9021, 10121, 11221 and 12321.
The [training recipe](models.md) supplies 24,960 demonstrations per seed,
including solo and multi-agent examples. Each model uses 640 optimizer
updates of 48 five-decision windows. There is no tuning on the test worlds.
All policy sizes match to within 0.1%. Matching parameter counts and sample
budgets does not equalize compute or effective capacity. With a constant time
argument, the two affine terms in the time gate can be combined.

## Evaluation

Each trained policy controls four agents in 100 held-out worlds per schedule.
Each world runs for 80 ticks of 25 ms. World generation uses the training
seed plus 500,000. Schedule generation uses the training seed plus 600,000.
For a fixed seed and schedule, all controllers face the same exogenous events.
Their earlier decisions can change their later observations.

| Schedule | Host behavior |
| --- | --- |
| Mixed | Agent periods are 25, 50, 100 and 50 ms. |
| Fixed 50 | All agents act every other tick. |
| Jitter | Add −1, 0 or 1 tick to each interval, with a lower bound of one tick. |
| Missed | Independently suppress 20% of scheduled updates after tick zero. |
| Pause | Suppress ticks 25–44 while the world continues. Agents resume with reset memory after the gap exceeds 400 ms. |

Compare controllers **within** one schedule. A different schedule changes
the number of moves available, and clipping jitter at one tick also changes
the mean rate. The 100 worlds of each seed share one schedule realization.
The unit of replication for paired differences is therefore a training seed.

## Reproduce

From a checkout with the training dependencies installed, run

```sh
python -m examples.compare
python -m examples.summary
```

The comparison runs on one CPU thread. Results are saved to
`artifacts/comparison/results.json` after every model. Use
`python -m examples.compare --resume` with the same source, dependencies
and settings to skip completed fits. A short pipeline check uses

```sh
python -m examples.compare --seeds 1 --steps 2 --worlds 2 --out artifacts/smoke
python -m examples.summary artifacts/smoke/results.json
```

The summary rejects missing pairs, duplicate runs and mismatched decision
budgets. For five seeds, it gives two-sided 95% paired t intervals using
four degrees of freedom. The intervals are descriptive and unadjusted for
multiple comparisons. The JSON records process time for diagnostics,
including optimizer initialization and environment work. Use the
[native benchmark](results.md) for deployment latency.

The C runtime implements the standard CfC policy. The other architectures
are training-side controls. Both teachers use current observations and
explicit features of recent outcomes. These tasks can reveal differences
in imitation quality and robustness to timing changes. They cannot
establish how much memory helps on tasks requiring long-term inference.
