# Reproducing the first CPU run

For the newer [paired CPU measurements](architecture.md#cpu-inference),
see the side-by-side timings of the shared projection and optional vector
activation. The measurements below describe the original implementation.

These measurements cover the two example policies in this repository. Timing
and task outcomes answer different questions. A 50-agent batch exercises the
inference loop. The cooperative tasks use teams of one to four.

## Closed-loop evaluation

[All task measurements](data/tasks.json) use 32 new worlds for each team
size and scenario, 80 ticks per world and seed `19000 + team_size`.
The three controllers receive the same initial conditions and external event
streams. The learned policy imitates the expert. Training uses seed 7921.

| Four-agent task | Greedy | Expert | Policy |
| --- | ---: | ---: | ---: |
| Warehouse deliveries per world | 32.16 | 32.47 | 32.56 |
| Warehouse rejected bids / all bids | 40.77% | 6.63% | 6.37% |
| Warehouse unclaimed expirations per world | 0.78 | 0.88 | 0.88 |
| Patrol grid cells covered | 66.38% | 92.31% | 92.70% |
| Patrol revisits / all moves | 39.90% | 15.56% | 15.19% |

The warehouse agents made fewer conflicting bids than the nearest-job
rule, with little change in deliveries and slightly more expirations.
Patrol coverage counts each cell once. If two agents enter the same new cell
simultaneously, one move contributes to coverage and the other to revisits.
The small differences between expert and policy are descriptive. This run
uses one training seed and does not establish a general advantage for CfC.

Open the checked-in [replay](patrol.html) locally to inspect all 32
four-agent patrol worlds. `python -m examples.replay` records a fresh
copy in `artifacts/patrol.html`. Supply `--library` with the path to a shared
library to use C instead of the PyTorch reference. Both backends produced
the same positions at all 81 snapshots, including the starting positions.

### Is waiting useful?

The [paired wait study](data/wait-study.json) holds the learned policy fixed
and changes only how the host treats voluntary waits. The first arm always
bids on the highest-scoring legal order when one exists. The second accepts
the model's decision. The third overrides a wait only if a legal order expires
at the end of this simulation tick. In that case it bids on the highest-scoring
expiring order. No controller can override an action mask.

| Four vehicles, 256 paired worlds | Rejected bids / bids | Rejected per world | Deliveries | Expired |
| --- | ---: | ---: | ---: | ---: |
| Always bid if possible | 37.60% | 20.29 | 32.58 | 0.45 |
| Allow wait | 7.10% | 2.55 | 32.61 | 0.54 |
| Allow wait with a last-tick exception | 7.68% | 2.79 | 32.78 | 0.39 |

The wait option reduced duplicate bids. Its paired delivery difference
against forced bidding was only +0.035 orders per world (95% interval
−0.063 to +0.133). The last-tick exception gained 0.164 deliveries per
world over unrestricted waiting (0.109 to 0.223), with 0.238 more rejected
bids per world (0.129 to 0.348).

An exploratory run used seed 42100. The table uses a separate seed 90031
plus team size, 80 ticks and 2,000 paired bootstrap samples of entire worlds.
These intervals describe variation across synthetic worlds for one set of
weights. They do not include variation from retraining. The deadline rule
belongs to this example's host and has no effect on the C runtime.

Run `python -m examples.wait_study --json artifacts/wait-study.json` to
reproduce the 2-, 3- and 4-agent comparisons.

## Runtime measurements

Windows x64, Intel Core i9-11900KF, MinGW GCC 16.2, CMake Release, one
thread. Each row has 8 peers and 15 legal options plus wait. Each case
uses 1,000 warm-up calls and 10,000 measured calls. The wall clock spans
`em_step`, including validation, pooling, inference, selection and state
commit. It excludes the host simulation, input construction and logging.

| Agents due at once | AVX2 mean | AVX2 P99 | AVX2 max | Portable P99 | Model + arena |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.023 ms | 0.042 ms | 0.070 ms | 0.205 ms | 400,692 B |
| 2 | 0.046 ms | 0.078 ms | 0.157 ms | 0.669 ms | 401,884 B |
| 4 | 0.108 ms | 0.199 ms | 5.025 ms | 1.736 ms | 404,268 B |
| 20 | 0.446 ms | 0.844 ms | 1.120 ms | 8.102 ms | 423,340 B |
| 50 | 1.208 ms | 2.175 ms | 18.260 ms | 15.806 ms | 459,100 B |

[AVX2 + FMA CSV](data/avx-wall.csv) · [Portable CSV](data/portable-wall.csv)

These figures predate the optional refinement head. The two original model
files are unchanged. The x64 model descriptor has since grown by 32 bytes
for [refinement](refinement.md) and 88 more for [INT8](precision.md).
The builds were measured separately on a shared desktop under varying load.
The two P99 targets were met by the optimized build in this run. Latency
can spike, and the results do not guarantee a deadline. The four-phase CSV
rows split a 50 ms cycle into four calls. Each latency there is for one
subset of agents. Reported bytes exclude stack, inputs, outputs, allocator
overhead and process memory.

## Commands

Use an x86-64 host with AVX2 and FMA for the optimized build. The following
commands use a single-configuration generator. With multi-configuration
generators, build with `--config Release` and use the `Release` subdirectory.

```sh
cmake -S . -B build-avx -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DEM_AVX2=ON
cmake --build build-avx --config Release
ctest --test-dir build-avx -C Release --output-on-failure
./build-avx/edge_bench examples/models/warehouse.emrl 10000
./build-avx/edge_bench examples/models/warehouse.emrl stress
```

Repeat with a separate build directory and `-DEM_AVX2=OFF` to measure the
portable path. The stress run permuted IDs and varied availability on 100,000
decisions. It recorded 5,564 forced waits and zero illegal choices.

For Python checks, install `python -m pip install -e ".[train]"` at the project
root. The reference run used Python 3.12.10, PyTorch 2.16.0+cpu and NumPy 2.6.0.
Set `EM_LIBRARY` to the shared library file. For example on Linux use
`export EM_LIBRARY=./build-avx/libedge_marl.so` or in PowerShell with MinGW
use `$env:EM_LIBRARY = 'build-avx/libedge_marl.dll'`. Use `$env:EM_LIBRARY`
in place of `$EM_LIBRARY` in the following commands on PowerShell.

```sh
python -m unittest discover -s tests -v
python tests/parity.py "$EM_LIBRARY"
python -m examples.evaluate --library "$EM_LIBRARY" --check-reference --json artifacts/tasks.json
```

There were zero action differences across 33,280 closed-loop decisions
per C build and 11,687 additional randomized decisions per build.
The randomized test uses 127, 128 and 129 agents, intermittent clocks and
a long gap. Maximum absolute error against PyTorch across these randomized
runs was below 1.1e-7 in hidden state and 4.5e-8 in scores.

The [model guide](models.md) describes how to regenerate the weights.
Different library versions and processors may produce different weights.
