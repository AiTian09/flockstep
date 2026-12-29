# Does a per-agent time signal help?

The runtime needs correct per-agent clocks even if a particular problem can
be solved using the current observation alone. This experiment asks a
narrower question. On two synthetic imitation tasks, what changes when the
policy receives elapsed time?

## Results

Across [40 fits](data/comparison.json) and 3,119,200 simulated decisions,
neither task showed a consistent primary benefit from a variable clock.
The mixed schedule gave the following means over five training seeds.

| Four-agent outcome | MLP | GRU | Fixed CfC | CfC |
| --- | ---: | ---: | ---: | ---: |
| Warehouse deliveries per world | 32.636 | 32.630 | 32.622 | 32.634 |
| Rejected bids / bids | 7.50% | 6.94% | 7.13% | 7.07% |
| Patrol coverage | 92.02% | 92.07% | 92.08% | 92.09% |

For CfC minus fixed CfC the paired 95% interval was −0.022 to +0.046
deliveries, and −0.086 to +0.122 percentage points of coverage. Both
intervals include zero on all five schedules. The same applies to CfC
versus MLP and CfC versus GRU on these two mixed-schedule outcomes.
This experiment leaves small effects unresolved. Each teacher can make
its choice from the current frame.

<details>
<summary>All schedules and metrics, including paired 95% intervals</summary>

Rates and coverage are fractions. Each difference uses unrounded values.

| Task | Clock | Metric | MLP | GRU | Fixed CfC | CfC | CfC minus fixed |
|---|---|---|---:|---:|---:|---:|---:|
| warehouse | mixed | deliveries | 32.6360 | 32.6300 | 32.6220 | 32.6340 | +0.0120 [-0.0225, +0.0465] |
| warehouse | mixed | conflict_rate | 0.0750 | 0.0694 | 0.0713 | 0.0707 | -0.0006 [-0.0031, +0.0020] |
| warehouse | mixed | expired | 0.6160 | 0.6260 | 0.6340 | 0.6380 | +0.0040 [-0.0028, +0.0108] |
| warehouse | fixed50 | deliveries | 32.6680 | 32.6840 | 32.6680 | 32.6760 | +0.0080 [-0.0142, +0.0302] |
| warehouse | fixed50 | conflict_rate | 0.1011 | 0.0956 | 0.0990 | 0.1000 | +0.0010 [-0.0021, +0.0040] |
| warehouse | fixed50 | expired | 0.6400 | 0.6380 | 0.6480 | 0.6280 | -0.0200 [-0.0621, +0.0221] |
| warehouse | jitter | deliveries | 32.4940 | 32.5060 | 32.4960 | 32.5060 | +0.0100 [-0.0096, +0.0296] |
| warehouse | jitter | conflict_rate | 0.0511 | 0.0448 | 0.0458 | 0.0461 | +0.0003 [-0.0013, +0.0020] |
| warehouse | jitter | expired | 0.6940 | 0.6940 | 0.7020 | 0.6940 | -0.0080 [-0.0302, +0.0142] |
| warehouse | missed | deliveries | 32.2300 | 32.2420 | 32.2140 | 32.2120 | -0.0020 [-0.0426, +0.0386] |
| warehouse | missed | conflict_rate | 0.0535 | 0.0478 | 0.0501 | 0.0499 | -0.0002 [-0.0016, +0.0012] |
| warehouse | missed | expired | 0.7280 | 0.7300 | 0.7380 | 0.7500 | +0.0120 [-0.0016, +0.0256] |
| warehouse | pause | deliveries | 32.2000 | 32.2120 | 32.2080 | 32.2300 | +0.0220 [-0.0240, +0.0680] |
| warehouse | pause | conflict_rate | 0.0587 | 0.0543 | 0.0567 | 0.0569 | +0.0002 [-0.0027, +0.0031] |
| warehouse | pause | expired | 1.0080 | 1.0260 | 1.0260 | 1.0200 | -0.0060 [-0.0302, +0.0182] |
| patrol | mixed | coverage | 0.9202 | 0.9207 | 0.9208 | 0.9209 | +0.0002 [-0.0009, +0.0012] |
| patrol | mixed | revisit_rate | 0.1580 | 0.1576 | 0.1575 | 0.1573 | -0.0002 [-0.0011, +0.0008] |
| patrol | fixed50 | coverage | 0.8160 | 0.8165 | 0.8160 | 0.8168 | +0.0008 [-0.0010, +0.0027] |
| patrol | fixed50 | revisit_rate | 0.1628 | 0.1623 | 0.1629 | 0.1620 | -0.0009 [-0.0028, +0.0011] |
| patrol | jitter | coverage | 0.8803 | 0.8796 | 0.8792 | 0.8791 | -0.0001 [-0.0006, +0.0004] |
| patrol | jitter | revisit_rate | 0.1070 | 0.1077 | 0.1081 | 0.1082 | +0.0001 [-0.0004, +0.0007] |
| patrol | missed | coverage | 0.8070 | 0.8077 | 0.8073 | 0.8073 | +0.0001 [-0.0002, +0.0004] |
| patrol | missed | revisit_rate | 0.0713 | 0.0705 | 0.0710 | 0.0709 | -0.0001 [-0.0004, +0.0003] |
| patrol | pause | coverage | 0.7724 | 0.7721 | 0.7718 | 0.7721 | +0.0004 [-0.0011, +0.0018] |
| patrol | pause | revisit_rate | 0.0624 | 0.0628 | 0.0632 | 0.0628 | -0.0004 [-0.0022, +0.0014] |

</details>

Regenerate the detailed table with
`python -m examples.summary docs/data/comparison.json`.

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
