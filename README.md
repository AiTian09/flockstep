# FlockStep

**One policy, independent clocks.** Run small recurrent agents on a CPU from C17.
Train in PyTorch, export once, then give each agent its own 512-byte hidden state.

[中文](README.zh-CN.md) · [First policy](docs/first-policy.md) · [C API](docs/runtime.md) · [Models](docs/models.md) · [Measurements](docs/results.md) · [MIT](LICENSE)

[![Patrol replay, world 1 of 32. Four agents with the same starting cells, controlled by a greedy rule and a learned policy.](docs/patrol.png)](docs/patrol.html)

Open [docs/patrol.html](docs/patrol.html) locally for an interactive replay.
It contains all 32 paired patrol worlds and runs offline. The preview shows
the first world. Across all 32, four agents covered 66.38% of the grid
with the greedy rule and 92.70% with the learned policy.

## Independent clocks

An agent might update every 25 ms while a teammate updates every 100 ms.
Submit only the agents due at a particular instant. The runtime computes
each time delta from that agent's last successful decision.

| Host time | A | B | C |
| ---: | ---: | ---: | ---: |
| 0 ms | initial | initial | initial |
| 25 ms | 25 ms | — | — |
| 50 ms | 25 ms | 50 ms | — |
| 75 ms | 25 ms | — | — |
| 100 ms | 25 ms | 50 ms | 100 ms |

At 100 ms the same call uses three time deltas. Every agent scores a
variable set of legal options, including wait. If one row fails, the
entire batch keeps its prior memory, timestamps and outputs.

## Run the C examples

Clone with Git and build from the project root. The two trained FP32 policies
are included. For this path all you need is CMake 3.20+ and a C17 compiler.

```sh
git clone https://github.com/AiTian09/flockstep.git
cd flockstep
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/edge_demo warehouse examples/models/warehouse.emrl
./build/edge_demo patrol examples/models/patrol.emrl
```

With Visual Studio's multi-configuration generator use
`.\build\Release\edge_demo.exe` for the last two commands.
For AVX2 and FMA targets, configure with `-DEM_AVX2=ON`.
This option is off by default and requires both instruction sets at run time.

Both demos run the same executable against fixed observations. The
[closed-loop examples](examples/worlds.py) simulate moving vehicles,
contention for orders and changing patrol coverage.

## Embed a policy

1. Define the units and order of your own, peer and option features.
2. Load the exported model and validate its [feature contract](docs/models.md).
3. Allocate one arena per world, add agents, and pass observations to
   [`em_step`](include/edge_marl.h) as agents become ready.
4. Apply the proposed actions in the host and feed the actual outcome back.

A model is read-only and shareable. The runtime starts no threads,
allocates no heap memory during a step, and has no Python or GPU dependency.
See the [complete host example](examples/demo.c) and [ownership rules](docs/runtime.md).

For a smaller starting point, [train a station selector](docs/first-policy.md).
The example maps training labels to host keys 17 and 42, masks unavailable
stations and returns zero for wait. It uses one self feature and no peers.

## Train and compare

Use a Python 3.10+ environment in the repository root.

```sh
python -m pip install -e ".[train]"
python -m examples.train
python -m examples.evaluate --models artifacts/models
python -m examples.replay
python -m unittest discover -s tests -v
```

Training writes both policies under `artifacts/models`. The default evaluation
without `--models` uses the checked-in weights. For the native comparison
configure a shared library with `-DBUILD_SHARED_LIBS=ON`, then supply its
file path to `--library` and add `--check-reference`. See the
[commands and raw measurements](docs/results.md).

The [controlled waiting experiment](docs/results.md#is-waiting-useful)
keeps the policy fixed and tests when an action should be deferred.
The [matched comparison](docs/comparison.md) runs MLP, GRU and two CfC
policies on the same synthetic demonstrations and five clock schedules.
Across five training seeds, the paired intervals for the effect of elapsed
time on deliveries and coverage included zero under every schedule.

An optional [candidate refinement loop](docs/refinement.md) runs up to
four rounds inside one decision. It updates the temporal state once and
reuses 2,080 additional weights across all rounds.
In a [four-agent ranking test](docs/refinement.md#a-decision-that-needs-comparisons),
all four chose correctly in 86.75% of teams with one round and 99.27% with
four. A known sorting rule solves this diagnostic exactly. Additional
rounds showed no clear gain in [deliveries or coverage](docs/refinement.md#warehouse-and-patrol).

Train at the depth you intend to deploy. In a [separate depth study](docs/refinement.md#changing-the-number-of-rounds-after-training),
running a one-round model for four rounds reduced perfect teams from
83.70% to 13.65%. The study also tests sampling the depth during training.

For choices that depend on relative order, try `python -m examples.train --relative-rank`.
On [two-field resource assignment](docs/architecture.md), with the same
input scaling, this raised fully correct teams from 94.33% with four
refinement rounds to 99.39% with no extra weights over the base head.
It increased contention in the warehouse, so the default stays unchanged.

## Waiting, task preferences and contention

| Decision | Optional feature | Result on a synthetic task |
| --- | --- | --- |
| Should I accept my ranked offer? | [Rank and value](docs/decisions.md#when-to-wait) | Perfect teams rose from 90.03% with four refinement rounds to 95.10%. 0.495% of decisions still exceeded the limit. |
| Which attributes matter for this task? | [Shared backbone and task heads](docs/decisions.md#task-specific-preferences) | Perfect teams rose from 98.56% to 99.57%. The second task added 668 bytes in FP32 or 416 bytes in INT8. |
| Who should choose again? | [Contention feedback](docs/decisions.md#contention-feedback) | Patrol coverage rose from 80.52% to 81.01%. Warehouse deliveries fell, so arbitration remains opt-in. |

Each result has its own paired control. Enforce hard limits with the
host's legality mask. The resolver reuses existing scores without
advancing the clock. See [the experiments and commands](docs/decisions.md#reproduce).

## Precision

The default examples use FP32. The optional [INT8 runtime](docs/precision.md)
stores the warehouse policy in 105,128 bytes and the patrol policy in 104,680.
Both paths use FP32 for clock gates and persistent memory. INT8 reduced
model and context memory by 64% for 50 agents. For throughput, compare
the [shared projection and optional vector tanh](docs/architecture.md#cpu-inference)
on your CPU. The faster activation can change scores and defaults to off.

## Scope

This is an early release for discrete candidate selection. The example
policies learn from synthetic demonstrations with a continuous-time recurrent
cell inspired by [CfC](https://www.nature.com/articles/s42256-022-00556-7).
The current evaluation covers teams of 1–4. Larger batch tests measure CPU
cost only. No claim of superiority over other recurrent architectures or
real-world control performance is implied.
