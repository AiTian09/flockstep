# When should an agent compare candidates?

Use the default head when absolute values such as distance, deadlines and
the cost of waiting matter. Try `--relative-rank` when the desired action
depends on a candidate's position among the alternatives. On our two-field
assignment test it raised the share of fully correct teams. In the warehouse
it increased contention and slightly reduced deliveries. The shipped example
weights still use the default head.

For a ranking task where some agents should wait, see the
[budget experiment](decisions.md#when-to-wait). The same study covers
[task-specific candidate projections](decisions.md#task-specific-preferences)
and [retries for simultaneous claims](decisions.md#contention-feedback).

## Design and open source references

- [Set Transformer](https://github.com/juho-lee/set_transformer/blob/master/modules.py#L30-L40)
  uses attention between set elements. We tested a single masked attention
  head as a size-matched control. This is a smaller experiment than the full
  Set Transformer.
- [EdgeConv](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/nn/conv/edge_conv.py#L55-L56)
  represents pairwise differences. [allRank](https://github.com/allegro/allRank/blob/master/allrank/models/losses/approxNDCG.py#L43)
  uses smooth comparisons to approximate positions in a ranking loss.
  FlockStep compares 32 learned channels with a clipped linear function
  **during inference**. It keeps absolute features in the clock update
  and skips wait in all pairwise comparisons.
- [Attention, Learn to Solve Routing Problems](https://github.com/wouterkool/attention-learn-to-route/blob/master/nets/attention_model.py#L284-L298)
  precomputes shared decoder context. In our FP32 scoring layer the same
  128 memory values appear in every candidate pair. The runtime now
  accumulates that part once per agent per call.

These are design references. Training uses PyTorch and the deployment
library remains C17. The [model format](models.md#relative-rank) specifies
the exact operation. The rank head has the same parameter count and saved
state as the base model. Its comparison cost grows quadratically with the
number of legal choices, up to 31 real choices.

## Four-agent assignments

Each agent knows its assigned queue position and sees a differently shuffled
list of four to eight available resources. A team succeeds only if all four
choose the right resource. Agents have no access to business IDs, each
other's decisions or a sorted list.

- **Priority** has one cost field with distinct values.
- **Dispatch** has independent distance and delay fields. The teacher orders
  by `13 * distance + 7 * delay`, using resource ID to break exact ties.
  The model receives the fields, with no combined score.
- **Shifted** applies `x' = 0.75 + x / 4` to every cost field at evaluation.
  This preserves the teacher's ordering. Training sees the original units.
- **Scaled** is a separate host-side control in both training and evaluation.
  Center each field at the midpoint of its legal range, then divide every
  field by the same largest half-range. This cancels the tested common
  change of units. Apply the same transform in the host if using these
  experimental weights. The model file does not encode preprocessing.

| Scoring method | Dispatch | Shifted dispatch | Priority | Shifted priority |
| --- | ---: | ---: | ---: | ---: |
| Base | 45.86% | 0.06% | 55.36% | 0.73% |
| One refinement round | 77.03% | 5.78% | 85.17% | 13.00% |
| Four refinement rounds | 94.63% | 41.87% | 99.11% | 49.89% |
| One attention head | 79.65% | 0.73% | 85.39% | 17.88% |
| Relative rank | 99.55% | 98.38% | 100% | 100% |
| Scaled base | 68.96% | 68.96% | 63.68% | 63.68% |
| Scaled four rounds | 94.33% | 94.33% | 99.18% | 99.18% |
| Scaled relative rank | 99.39% | 99.39% | 100% | 100% |

On shifted dispatch, scaling alone rescued much of the four-round model's
loss. With **the same scaling on both heads**, relative rank gained 5.07
percentage points over four rounds. The paired 95% interval across five
seeds was +2.76 to +7.38 points. Without scaling, relative rank improved
over four rounds by 4.92 points in the original units and 56.51 points
after the unit change. On shifted inputs, teams with any duplicate claim
fell from 56.05% to 0.91% without scaling.

The [80 training runs](data/relative-rank.json) use seeds 45001–45005.
Each used 4,096 training teams, 640 updates of 128 individual samples and
2,048 held-out teams with seed offset 500000. Shared layers start from
identical weights within a seed. Dispatch uses 98,561 parameters for base
and rank, 100,641 for the attention and tied refinement controls. Attention
is a Python research control. The other heads export to C.

We selected the comparison slope on a separate pilot seed. These are
synthetic diagnostics with known orderings. When a host knows the rule,
sorting solves both assignments exactly. The study measures how well a
policy learns that rule. It does not establish robustness to arbitrary
unit changes, unknown priorities or communication failures.

## Closed-loop check

We trained both heads again on the existing warehouse and patrol tasks,
with five seeds, 100 evaluation worlds per seed and five clock schedules.
All ten base runs reproduced the [earlier results](comparison.md). The
table shows four agents on the mixed schedule. Intervals use paired seed
differences and a Student t multiplier with four degrees of freedom.
They are descriptive and unadjusted for multiple comparisons.

| Metric | Base | Relative rank | Rank minus base, 95% interval |
| --- | ---: | ---: | ---: |
| Deliveries | 32.634 | 32.418 | −0.216 [−0.377, −0.055] |
| Lost bids | 7.07% | 8.47% | +1.40 pp [+0.20, +2.60] |
| Expired orders | 0.638 | 0.744 | +0.106 [+0.001, +0.211] |
| Patrol coverage | 92.09% | 92.03% | −0.06 pp [−0.77, +0.64] |

The rank head raised conflict rates on all five schedules. Patrol coverage
intervals included zero on every schedule. See the [full rollouts](data/rank-rollouts.json).

## Keeping close candidates distinguishable

If one input has magnitude 1, dynamic INT8 maps both 0.001 and 0.002
to zero. The [regression test](../tests/test_relative_rank.py) uses that
pair to show how a false tie changes the selected ID. For rank models the
runtime now multiplies each option weight by its scale and keeps that layer's
inputs and accumulation in FP32. The remaining affine layers use dynamic
INT8. This uses the same compressed file and needs no extra weight buffer.

We repeated each dispatch rank fit and checked that all ten PyTorch
outcomes reproduced. Native FP32 selected the same IDs as PyTorch on
all 81,920 decisions. Each column below compares 40,960 decisions and
10,240 teams across five seeds. Changes are individual actions differing
from native FP32 on exactly the same inputs.

| Storage and arithmetic | File bytes | Original changes | Shifted changes | Original perfect teams | Shifted perfect teams |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 394,308 | 0 | 0 | 99.55% | 98.38% |
| Rounded weights restored to FP32 | 394,308 | 38 | 57 | 99.42% | 98.24% |
| All affine inputs quantized | 103,896 | 153 | 645 | 98.94% | 96.08% |
| FP32 option inputs | 103,896 | 38 | 64 | 99.41% | 98.21% |

The two packed rows use identical files. The first uses the
[dynamic-input control](https://github.com/AiTian09/flockstep/commit/a1248ee3cb21d1c89e65fb3be9f19662fac3166f).
Keeping option inputs in FP32 reduced mismatches on shifted observations
by 90.1%. The original and shifted cases reuse the same teams.
[Per-seed precision data](data/rank-precision.json) includes collisions,
waits and each agent's accuracy. See also the
[first-seed native checks](data/rank-native.json) for both tasks and the
scaled models. Selector 4 also uses this projection. Selectors 1 and 2
keep their original INT8 behavior.

## CPU inference

The [paired benchmark](../bench/paired.py) runs two shared libraries in
one process. Each has its own recurrent state. Both receive identical
changing synthetic inputs with eight visible peers, fifteen legal
options plus wait, and 50 ms between calls. Caller order alternates every
batch. Timing includes the Python-to-C call and excludes input generation,
model loading and result comparison. These workloads measure cost only.

The table reports batch latency in **microseconds** on a shared Windows
desktop with an Intel Core i9-11900KF and MinGW GCC 16.2, release builds.
Each row compares [5132a2c](https://github.com/AiTian09/flockstep/commit/5132a2cd7482c13d19603d3c0a5cd57c9fb4ccea)
with [1b432ff](https://github.com/AiTian09/flockstep/commit/1b432ffa5425f957deba73988a5dd975741e3d90)
using the unchanged warehouse FP32 policy. Compare within a row because
system load varied between runs.

| Before → after | Agents | Median before → after | P99 before → after | Median speedup |
| --- | ---: | ---: | ---: | ---: |
| Portable → shared projection | 1 | 118.5 → 64.9 | 286.0 → 160.2 | 1.83× |
| Portable → shared projection | 20 | 2,982.8 → 1,597.0 | 5,981.9 → 3,023.4 | 1.87× |
| Portable → shared projection | 50 | 7,458.7 → 3,928.6 | 13,495.8 → 7,275.5 | 1.90× |
| AVX2 → shared projection | 1 | 32.4 → 30.3 | 89.8 → 86.4 | 1.07× |
| AVX2 → shared projection | 20 | 597.0 → 553.0 | 1,394.2 → 1,258.9 | 1.08× |
| AVX2 → shared projection | 50 | 1,384.1 → 1,284.4 | 2,573.8 → 2,265.8 | 1.08× |
| AVX2 → shared projection + fast tanh | 1 | 28.7 → 15.2 | 81.4 → 39.5 | 1.89× |
| AVX2 → shared projection + fast tanh | 20 | 570.0 → 281.3 | 1,395.2 → 631.5 | 2.03× |
| AVX2 → shared projection + fast tanh | 50 | 1,453.8 → 701.4 | 3,014.1 → 1,403.2 | 2.07× |

The portable run used 300 warmups and 3,000 measured calls per size.
AVX2 used 1,000 warmups and 10,000 measured calls per size. With the
standard activation, all scores, actions and final hidden states matched
on 213,000 portable and 710,000 AVX2 decisions. The optional approximation
changed scores by up to 7.28 × 10⁻⁶ on 710,000 AVX2 decisions. We observed
zero changed actions. This is a sample, and near ties may still flip.

A separate 20-agent test used the first warehouse **rank** policy, 500
warmups and 5,000 measured calls. Comparing the new AVX2 build with and
without fast tanh reduced median latency from 995.3 to 711.9 µs. No
action changed in 100,000 decisions. Maximum score difference was
1.22 × 10⁻⁵. [Raw timing reports](data/projection.json) include final
state differences, tails and binary hashes.

### Portable hidden layers

A [second change](https://github.com/AiTian09/flockstep/commit/bd52d9862e06a911e6e5b9519f1250c5ce501c52)
groups eight outputs of each 128-wide FP32 layer so the compiler can
reuse each input. The loader places weights in their final order without
a temporary transpose. The AVX2 loader also uses this direct packing.
The following **fresh pairs** compare the original portable build with
both optimizations enabled. The same 300 warmups and 3,000 measured
calls per size gave identical actions, scores and final states.

| Agents | Median before → after, µs | P99 before → after, µs | Median speedup |
| ---: | ---: | ---: | ---: |
| 1 | 125.0 → 55.3 | 260.2 → 131.1 | 2.26× |
| 20 | 2,803.2 → 1,206.4 | 5,559.6 → 2,355.8 | 2.32× |
| 50 | 6,586.9 → 2,787.7 | 13,231.6 → 5,797.7 | 2.36× |

In a separate 2,000-call comparison against the projection-only build,
grouping reduced the 50-agent median from 3,658.2 to 2,946.1 µs.
The final portable P99 in the main comparison still exceeded the 2 ms
and 5 ms targets at 20 and 50 agents. This was an x86 desktop test.
Measure on your target device before choosing a batch size.

## Reproduce

The CPU measurements used Python 3.12.10, PyTorch 2.16.0+cpu and NumPy
2.6.0. The following commands use Linux library names. With MinGW on
Windows use `libedge_marl.dll`. Set `EM_LIBRARY` in PowerShell with
`$env:EM_LIBRARY = 'build/libedge_marl.dll'`.

```sh
python -m pip install -e ".[train]"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build --config Release
ctest --test-dir build --output-on-failure
export EM_LIBRARY=build/libedge_marl.so
python -m unittest discover -s tests
python -m examples.compare_rank --library "$EM_LIBRARY"
python -m examples.compare --relative-rank
python -m examples.summary artifacts/rank-rollouts/results.json
python -m examples.evaluate --models artifacts/rank-rollouts/rank --library "$EM_LIBRARY" --check-reference
```

For a short check add `--seeds 1 --steps 2` to each training command and
choose a different `--out` directory for each. Use `--resume` with unchanged
settings to finish an interrupted comparison. Full training takes 80
assignment fits and 20 closed-loop fits. No GPU or hosted service is needed.

For the paired measurements use a full Git checkout. The commands below
build the original portable runtime and the control for dynamic INT8.
Run the AVX2 commands only on a CPU with AVX2 and FMA support.

```sh
git worktree add --detach ../flockstep-base 5132a2c
git worktree add --detach ../flockstep-control a1248ee
cmake -S ../flockstep-base -B build-base -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-base
python bench/paired.py build-base/libedge_marl.so "$EM_LIBRARY" --warmup 300 --runs 3000
cmake -S ../flockstep-control -B build-control -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DEM_AVX2=ON
cmake --build build-control
cmake -S . -B build-avx -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DEM_AVX2=ON
cmake --build build-avx
python -m bench.rank_precision build-avx/libedge_marl.so --control build-control/libedge_marl.so
cmake -S . -B build-fast -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DEM_AVX2=ON -DEM_FAST_TANH=ON
cmake --build build-fast
ctest --test-dir build-fast --output-on-failure
python bench/paired.py build-avx/libedge_marl.so build-fast/libedge_marl.so --agents 20 --runs 5000 --warmup 500 --model artifacts/rank-rollouts/rank/warehouse.emrl
```

To repeat the first CPU table, check out `1b432ff` in another worktree
and use that source for the after builds. Give each configuration its own
build directory. For the AVX2 rows compile the before library with
`-DEM_AVX2=ON` too. Pass both library paths to `bench/paired.py` with
its default 1,000 warmups and 10,000 calls. The `--json` option saves the
timings, binary hashes and numerical differences.
