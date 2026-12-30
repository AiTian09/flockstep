# Choosing an action, a task head and a retry budget

The shipped warehouse and patrol weights still use the base head. All
measurements below use synthetic data, CPU training and FP32 inference
unless a row explicitly says INT8.
Each agent updates its 128-float temporal state once per scheduled decision.

## When to wait

Use `Policy(schema, rank_value=True)` if an agent must both find its place
in a queue and decide whether that particular offer is worth accepting.
The [rank and value head](models.md#rank-and-value) ranks real options,
then uses their original attributes to score waiting. It adds 649 weights
and biases to the base head, 1,431 fewer than the tied refinement layer.
Ranking is quadratic in the number of valid alternatives.

In the [budget test](../examples/compare_value.py) four agents see different
permutations of four to eight legal jobs. Each sees its own queue position,
a common spending limit, distance and delay. The teacher orders jobs by
`(13 × distance + 7 × delay) / 20`, breaking exact ties by resource ID.
An agent waits when its assigned job exceeds the limit. The model receives
neither the ordering nor the combined cost. In the expensive test we replace
both attributes by `0.625 × x + 0.375`. This preserves ordering. We recompute
the affordability labels against unchanged limits. A known cost rule lets
a host solve this diagnostic exactly.

A perfect team gets all four decisions right, including waits. A collision
means at least two agents chose the same real job. Over-limit counts
the fraction of **all decisions** accepting a job above the limit.

| Readout | Perfect teams | Expensive teams | Collisions | Over-limit | Expensive over-limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 58.52% | 68.62% | 28.579% | 0.295% | 0.242% |
| Relative rank | 71.54% | 67.96% | 3.931% | 2.988% | 5.526% |
| Four refinement rounds | 90.03% | 88.55% | 3.884% | 0.491% | 0.649% |
| Rank, ×3 initialization | 70.94% | 67.46% | 3.618% | 3.035% | 5.576% |
| Four rounds, ×3 initialization | 90.46% | 88.92% | 4.021% | 0.482% | 0.598% |
| Absolute only | 61.23% | 71.49% | 28.264% | 0.452% | 0.267% |
| Relative only | 76.30% | 69.42% | 0.129% | 3.094% | 6.055% |
| Combined, unscaled wait | 89.08% | 90.55% | 3.621% | 0.804% | 1.023% |
| Combined, default initialization | 73.89% | 85.00% | 20.801% | 0.412% | 0.504% |
| **Rank and value** | **95.10%** | **94.35%** | **0.100%** | **0.495%** | **0.529%** |

The combined head improved perfect teams over four rounds by **5.06
percentage points** [4.36, 5.76], winning on all 20 seeds. On expensive
offers it gained **5.80 points** [4.54, 7.05], winning on 19 seeds. It
also beat the ×3 four-round control by 4.63 and 5.43 points. The benefit
came largely from assigning jobs to the right agents. In the original
condition, over-limit choices were nearly tied at 811 versus 804 out of
163,840 decisions. The single-representation controls illustrate why collision
rate alone can be misleading.

[Per-seed counts](data/rank-value.csv) cover seeds 56101–56120, each with
4,096 training teams and 2,048 fresh test teams. Each model uses the same
640 updates of 128 sampled agents. The two test conditions reuse the same
underlying teams. The two single-representation controls have identical
parameter counts to the combined model. Both branches receive either
absolute features or ranks. The ×3 controls apply the same initial gain
on the candidate part of the score matrix. The unscaled control uses a
wait multiplier of one. The default-initialization control omits the gain.

We selected the four-unit branch, wait scale and initialization on separate
development runs. Two of ten development runs with the standard
initialization produced frequent duplicate choices. We kept all confirmation
runs, including weak controls. Intervals in this document are two-sided 95%
paired Student t intervals over training seeds. They describe variation in
these controlled experiments.

In [327,680 C decisions](data/rank-value-native.csv) FP32 matched every
PyTorch action. INT8 changed 771 actions versus C FP32. The budget model
uses 397,032 bytes in FP32 or 104,612 bytes in INT8. The packed model
achieved 94.92% and 94.22% perfect teams respectively on the two tests.

**A conservative host can wait more often.** On [another set of
teams](data/margin.csv) with seed offset 735000, requiring a lead of
`ln(2)` over wait reduced over-limit decisions from 0.513% to 0.114%.
False waits rose from 0.664% to 1.653% of all decisions. Perfect teams
fell from 95.10% to 92.89%. For selector 4 the best real score is zero,
so the conservative check is `scores[0] >= -log(2)`. The exponential of a
score difference gives a ratio of softmax probabilities. Use the host's
legal mask for a strict spending limit.

### Closed-loop checks

The [warehouse and patrol runs](data/live.csv) use five training seeds
53101–53105, 48 training worlds per team size, 640 updates and 128 held-out
four-agent worlds per weight set. All three policies see the same scheduled
events and control their own actions for 80 ticks. Jitter perturbs each
agent's usual interval by up to one tick.

| Scenario | Base | Rank | Rank and value |
| --- | ---: | ---: | ---: |
| Warehouse deliveries, mixed clocks | 32.6578 | 32.5297 | 32.5656 |
| Warehouse deliveries, jitter | 32.4984 | 32.3656 | 32.4563 |
| Patrol coverage, mixed clocks | 91.988% | 91.653% | 91.846% |
| Patrol coverage, jitter | 86.933% | 86.960% | 87.010% |

The budget benefit did not consistently transfer. For example, the mixed
warehouse conflict rate rose from 7.263% with the base model to 8.131%
with the combined head. Keep the default for these two scenarios.

## Task-specific preferences

Two tasks can share their observation schema, clock and scoring layer
while assigning different importance to the same option features.
`task_policies` creates a fresh set of models. Each owns its `option`
projection and final `out` layer. Train them together with one optimizer
over `models.parameters()` so shared parameters get one update per batch.
The host selects the task. Each agent keeps separate state.

```python
import torch
from edge_marl.format import export_model
from edge_marl.policy import Policy, task_policies
from edge_marl.quantization import pack_head
from examples.compare_heads import SCHEMA, preferences, train

torch.set_num_threads(1)
torch.manual_seed(63301)
data, _ = preferences(4096, 63301)
models = task_policies(Policy(SCHEMA, relative_rank=True), 2)
batches = torch.randint(4 * 4096, (640, 128), generator=torch.Generator().manual_seed(63301))
train(models, data, batches, independent=False)
export_model(models[0], "distance.emrl")
export_model(models[1], "delay.emrl")
pack_head("distance.emrl", "delay.emrl", "delay.emh")
```

The [two-preference study](../examples/compare_heads.py) uses the same
four queue positions and jobs, with no budget. The two tasks weight
distance and delay by 13:7 and 7:13. Every model sees the same one-hot
task ID. A training step draws the same 128 indices for both tasks and
averages their losses in the shared models. Fully independent networks
use separate gradient clipping. The [five training seeds](data/task-heads.json)
63301–63305 each use 640 updates, 4,096 training teams and 2,048 new teams
per task. The table averages the two tasks equally.

| Training mode | Perfect teams | Collisions | Distinct parameters |
| --- | ---: | ---: | ---: |
| One shared network with a task ID | 98.56% | 0.947% | 98,625 |
| Shared with 162 extra parameters | 98.23% | 1.401% | 98,787 |
| Shared with 1,056 extra parameters | 79.54% | 20.244% | 99,681 |
| **Task-specific option and output** | **99.57%** | **0.205%** | **98,786** |
| Two independent networks | 99.58% | 0.181% | 197,250 |

The task heads improved perfect teams by 1.01 percentage points over one
shared network [0.40, 1.61] and 1.34 over the similar-size residual
control [0.70, 1.99]. Both differences were positive on all five
seeds. The gap to independent networks was −0.015 points [−0.148, 0.119].
That is close in this test, with roughly half the distinct parameters.
The larger residual control failed on both tasks at seed 63305. Its
other four runs scored above 99%, so its mean needs particular caution.

This is a single-decision task. In a separate pilot, splitting only the
late scoring weights after ranking was unstable. Splitting the late
scoring weights also showed no consistent improvement on the two closed
loops. The early projection can learn which attributes to compare before
forming ranks. The shared-backbone models trade task isolation for smaller
storage. Independent networks remain a useful accuracy control.

### Storage and deployment

With three option fields, a second task needs 128 option parameters and
33 output parameters. For wider inputs the count is
`32 × (option_width + 1) + 33`. Use one full file and one [EMH1 file](models.md#compact-task-heads)
per additional task. For INT8, pack from two quantized models.

| Precision | Full file | Extra head | Two full files | Base plus head | Combined owned model memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 394,564 B | 668 B | 789,128 B | 395,232 B | 396,056 B |
| INT8 | 103,960 B | 416 B | 207,920 B | 104,376 B | 105,200 B |

Memory is the sum of `em_model_bytes` on x64, excluding contexts, input
buffers and allocator overhead. Each extra model owns 456 bytes of metadata
on this build. The expanded descriptor adds 40 bytes to a previously loaded
full model on x64. Existing model files and agent state layouts are unchanged.

For each precision, all 40,960 second-task decisions matched a separately
loaded full file of that precision. Across both tasks, C FP32 matched all
81,920 PyTorch decisions. C INT8 differed on 79. Those differences come
from the precision change. The compact file copies its two layers exactly.

```python
from edge_marl.native import Runtime

library = "build/libedge_marl.so"  # or a Windows DLL
with Runtime(library, "distance.emrl", SCHEMA, 4) as distance:
    with distance.with_head("delay.emh", 4) as delay:
        print(distance.model_bytes + delay.model_bytes)
```

In C, call `em_model_load_head` and retain the base until the child models
and contexts are released. In Python the child retains the base weights.

## Contention feedback

Use the optional [resolver](runtime.md#simultaneous-resource-claims) when
several agents can request the same exclusive resource in one tick. A
patrol agent's local action might be “move east”. The resource is the
destination cell. Two different local actions can lead to the same cell.

```python
from edge_marl.coordination import Intent, Resolver

resolve = Resolver(library)
result = resolve([
    Intent(10, [1, 2], [0, 8, 7], [31, 32]),
    Intent(20, [5, 6], [0, 6, 2], [31, 33]),
], max_retries=1)
assert result.actions == (2, 5)
```

Both agents prefer cell 31. Agent 20 would lose four score units by
switching, while agent 10 would lose one. Agent 20 keeps its claim and
agent 10 takes cell 32. In a live host, supply the original scores and
legal masks from one batch. Group only agents due in the same resource
namespace. Scores need a comparable scale across agents.

Every round freezes the currently claimed resources. For each conflict,
the largest loss from switching to the best free option wins. Losers
simultaneously reselect. The helper stops when claims are unique, with a
maximum of three retries. At the cap any remaining losers wait. The helper
does not rerun the network or advance the clock. It handles neither
resources reserved on earlier ticks nor collisions along paths.

| Metric | Raw | Losers wait | One retry | Up to two | Up to three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Patrol coverage | 80.523% | 80.773% | 81.009% | 81.009% | 81.009% |
| Patrol, four agents on the same starting cell | 77.858% | 90.705% | 91.833% | 91.992% | 92.318% |
| Warehouse deliveries per world | 31.7160 | 31.6698 | 31.6953 | 31.6953 | 31.6953 |

On ordinary patrol starts, **one retry captured nearly all the gain**.
Three allowed retries added 6,313 visited cells over raw actions, or
0.486 percentage points [0.424, 0.549]. They added only eight cells over one
retry. The three rounds ran 5,472, 16 and zero times in 307,200 multi-agent
ticks. In the shared-start stress test the gain over one retry was 0.485
points [0.233, 0.737]. All 1,280 third rounds occurred at the initial tick.

The warehouse lost 159 deliveries against raw actions across the same run
count, with a decline for each weight set. Eliminating simultaneous
claims can change who receives an order and where agents end up. Keep
warehouse arbitration in the host unless the end-to-end metric improves.

[Per-block results](data/coordination.csv) use the five base weight sets,
two shared blocks of 256 maps and team sizes two, three and four. This is
7,680 paired episodes per scenario per method. Map blocks repeat across
weights. The separate shared-start test uses 256 additional maps per
weight set, with one distinct seed per block. All episodes last 80 ticks.
The reference policy computes scores. The C resolver handles contested
groups. Its complete action traces, conflict counts, retry counts and
metrics matched an independent batched implementation on all 325 runs.

## Reproduce

Install the training dependencies, build the shared library and run from
the repository root. Choose fresh output directories. On Windows replace
the library path with the DLL produced by CMake.

```sh
python -m pip install -e ".[train]"
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
python -m examples.coordination --library build/libedge_marl.so --common-start
python -m examples.compare_value --library build/libedge_marl.so
python -m examples.compare_heads --library build/libedge_marl.so
python -m examples.compare_live --library build/libedge_marl.so
```

The first example uses the bundled patrol model. The three full studies
train new CPU models and write to `artifacts/rank-value`, `artifacts/heads`
and `artifacts/live`. Use `--steps 2 --seeds 1` for a training smoke test
and add `--worlds 2` for a short closed loop. Use the full settings for
performance comparisons. Training results can vary with the PyTorch build.
