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

### Warehouse and patrol

The [40 fits](data/refinement.json) show why the default depth is zero.
All ten baseline fits reproduced the original clock study's metrics.
These are four-agent means over five seeds with mixed decision periods.

| Extra rounds | Deliveries per world | Rejected bids | Expired per world | Patrol coverage |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 32.634 | 7.07% | 0.638 | 92.09% |
| 1 | 32.564 | 6.72% | 0.684 | 91.95% |
| 2 | 32.574 | 7.00% | 0.680 | 92.03% |
| 4 | 32.578 | 6.90% | 0.698 | 91.82% |

Four rounds versus one gave +0.014 deliveries per world (paired 95% t
interval −0.082 to +0.110) and −0.131 percentage points of coverage
(−0.542 to +0.279). Neither outcome shows a clear gain. Against K = 0,
one round reduced conflicting bids slightly but let more orders expire.
Check both metrics before interpreting fewer conflicts as better teamwork.

<details>
<summary>All schedules and paired differences by training seed</summary>

Generate this table with `python -m examples.summary docs/data/refinement.json`.
Each final column compares the indicated depths. Rates use fractions and
intervals are unadjusted for multiple comparisons.

| Task | Clock | Metric | K=0 | K=1 | K=2 | K=4 | 1 - 0 | 2 - 1 | 4 - 1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| warehouse | mixed | deliveries | 32.6340 | 32.5640 | 32.5740 | 32.5780 | -0.0700 [-0.1408, +0.0008] | +0.0100 [-0.0608, +0.0808] | +0.0140 [-0.0816, +0.1096] |
| warehouse | mixed | conflict_rate | 0.0707 | 0.0672 | 0.0700 | 0.0690 | -0.0035 [-0.0067, -0.0003] | +0.0027 [-0.0027, +0.0082] | +0.0018 [-0.0036, +0.0072] |
| warehouse | mixed | expired | 0.6380 | 0.6840 | 0.6800 | 0.6980 | +0.0460 [+0.0125, +0.0795] | -0.0040 [-0.0751, +0.0671] | +0.0140 [-0.0440, +0.0720] |
| warehouse | fixed50 | deliveries | 32.6760 | 32.6540 | 32.6300 | 32.6280 | -0.0220 [-0.0680, +0.0240] | -0.0240 [-0.0826, +0.0346] | -0.0260 [-0.0713, +0.0193] |
| warehouse | fixed50 | conflict_rate | 0.1000 | 0.0940 | 0.0995 | 0.0989 | -0.0059 [-0.0104, -0.0015] | +0.0054 [-0.0045, +0.0153] | +0.0049 [-0.0020, +0.0118] |
| warehouse | fixed50 | expired | 0.6280 | 0.6560 | 0.6740 | 0.7000 | +0.0280 [-0.0053, +0.0613] | +0.0180 [-0.0236, +0.0596] | +0.0440 [-0.0091, +0.0971] |
| warehouse | jitter | deliveries | 32.5060 | 32.4460 | 32.4380 | 32.4420 | -0.0600 [-0.1589, +0.0389] | -0.0080 [-0.1102, +0.0942] | -0.0040 [-0.1239, +0.1159] |
| warehouse | jitter | conflict_rate | 0.0461 | 0.0453 | 0.0454 | 0.0479 | -0.0008 [-0.0064, +0.0047] | +0.0001 [-0.0023, +0.0026] | +0.0026 [-0.0010, +0.0062] |
| warehouse | jitter | expired | 0.6940 | 0.7540 | 0.7740 | 0.7700 | +0.0600 [-0.0119, +0.1319] | +0.0200 [-0.0540, +0.0940] | +0.0160 [-0.0716, +0.1036] |
| warehouse | missed | deliveries | 32.2120 | 32.1900 | 32.1780 | 32.2120 | -0.0220 [-0.1226, +0.0786] | -0.0120 [-0.1175, +0.0935] | +0.0220 [-0.0479, +0.0919] |
| warehouse | missed | conflict_rate | 0.0499 | 0.0510 | 0.0510 | 0.0506 | +0.0011 [-0.0043, +0.0064] | -0.0000 [-0.0037, +0.0037] | -0.0004 [-0.0057, +0.0050] |
| warehouse | missed | expired | 0.7500 | 0.7900 | 0.7980 | 0.8080 | +0.0400 [+0.0168, +0.0632] | +0.0080 [-0.0505, +0.0665] | +0.0180 [-0.0541, +0.0901] |
| warehouse | pause | deliveries | 32.2300 | 32.1440 | 32.1620 | 32.1000 | -0.0860 [-0.1775, +0.0055] | +0.0180 [-0.1109, +0.1469] | -0.0440 [-0.1833, +0.0953] |
| warehouse | pause | conflict_rate | 0.0569 | 0.0544 | 0.0559 | 0.0577 | -0.0026 [-0.0077, +0.0026] | +0.0015 [-0.0047, +0.0078] | +0.0034 [-0.0039, +0.0106] |
| warehouse | pause | expired | 1.0200 | 1.0940 | 1.0800 | 1.1240 | +0.0740 [+0.0195, +0.1285] | -0.0140 [-0.1210, +0.0930] | +0.0300 [-0.0514, +0.1114] |
| patrol | mixed | coverage | 0.9209 | 0.9195 | 0.9203 | 0.9182 | -0.0015 [-0.0040, +0.0011] | +0.0008 [-0.0023, +0.0038] | -0.0013 [-0.0054, +0.0028] |
| patrol | mixed | revisit_rate | 0.1573 | 0.1587 | 0.1580 | 0.1599 | +0.0014 [-0.0010, +0.0038] | -0.0007 [-0.0036, +0.0021] | +0.0012 [-0.0026, +0.0051] |
| patrol | fixed50 | coverage | 0.8168 | 0.8177 | 0.8214 | 0.8195 | +0.0009 [-0.0069, +0.0086] | +0.0037 [-0.0032, +0.0107] | +0.0018 [-0.0038, +0.0075] |
| patrol | fixed50 | revisit_rate | 0.1620 | 0.1611 | 0.1571 | 0.1591 | -0.0009 [-0.0091, +0.0073] | -0.0039 [-0.0113, +0.0034] | -0.0019 [-0.0079, +0.0040] |
| patrol | jitter | coverage | 0.8791 | 0.8804 | 0.8785 | 0.8792 | +0.0013 [-0.0022, +0.0048] | -0.0019 [-0.0027, -0.0011] | -0.0012 [-0.0041, +0.0016] |
| patrol | jitter | revisit_rate | 0.1082 | 0.1069 | 0.1089 | 0.1082 | -0.0013 [-0.0048, +0.0022] | +0.0020 [+0.0011, +0.0028] | +0.0013 [-0.0018, +0.0044] |
| patrol | missed | coverage | 0.8073 | 0.8082 | 0.8081 | 0.8082 | +0.0009 [-0.0016, +0.0035] | -0.0001 [-0.0019, +0.0017] | -0.0000 [-0.0034, +0.0033] |
| patrol | missed | revisit_rate | 0.0709 | 0.0698 | 0.0699 | 0.0698 | -0.0011 [-0.0042, +0.0019] | +0.0001 [-0.0020, +0.0023] | -0.0000 [-0.0040, +0.0040] |
| patrol | pause | coverage | 0.7721 | 0.7710 | 0.7720 | 0.7709 | -0.0011 [-0.0049, +0.0027] | +0.0010 [-0.0016, +0.0037] | -0.0001 [-0.0043, +0.0042] |
| patrol | pause | revisit_rate | 0.0628 | 0.0641 | 0.0629 | 0.0642 | +0.0014 [-0.0034, +0.0061] | -0.0013 [-0.0046, +0.0021] | +0.0001 [-0.0052, +0.0054] |

</details>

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

## Changing the number of rounds after training

Weight sharing makes the model size independent of the positive depth.
It does not guarantee useful decisions at a different depth. To check,
use a fresh set of seeds and test every saved set of parameters at one,
two and four rounds.

```sh
python -m examples.depth_transfer --library "$EM_LIBRARY"
```

[The experiment](../examples/depth_transfer.py) uses the same priority
task and training budget. Seeds 31001–31005 are disjoint from the initial
study. A fourth training condition samples one, two or four rounds uniformly
for each minibatch, using a separate random stream. All conditions use
the same initial parameters, demonstrations and minibatch indices within
a seed. Each exported file still runs at its specified depth.

**Match inference depth to training depth.** Each cell below is the
percentage of teams with all four choices correct. Within each row, the
three columns use exactly the same weights on the same teams.

| Training rounds | Run 1 round | Run 2 rounds | Run 4 rounds |
| --- | ---: | ---: | ---: |
| 1 | **83.70%** | 32.12% | 13.65% |
| 2 | 27.23% | **96.10%** | 47.51% |
| 4 | 1.25% | 21.72% | **98.94%** |
| Sample 1, 2 or 4 | 72.56% | 88.96% | 96.62% |

In all five seeds, running four rounds on a model trained for one made
team outcomes worse. The mean loss was 70.05 percentage points (paired
95% t interval 63.51 to 76.59). In the reverse direction, shortening
a four-round model to one round caused duplicate claims on 98.75% of
teams. A resource can be legal for each agent and still be contested.

Sampling training depth yielded weights that worked across several
budgets, with a cost at each fixed depth. At four rounds, sampled training
trailed dedicated training by 2.31 points (1.72 to 2.91). If the budget
is fixed, train and validate at that depth. If budgets vary, measure every
intended depth before exporting. This experiment does not validate switching
depths mid-trajectory or choosing a depth automatically.

The [raw results](data/depth-transfer.json) have one row per training seed,
training condition and inference depth. Each cell averages 2,048 teams per
seed. For the first seed, all three sampled-depth exports had identical
parameter payloads. C and PyTorch matched on all 24,576 resource IDs.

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
