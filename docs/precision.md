# How much does INT8 save?

Both C builds support two file types. `EMRL` is the original FP32 model.
`EMQ8` keeps matrices in INT8 and usually quantizes each input vector just
before its matrix product. The [rank](models.md#relative-rank) and
[rank and value](models.md#rank-and-value) heads keep candidate inputs
in FP32 for the option projection. There is no calibration set. The existing FP32
examples remain the default.

**Choose INT8 for a smaller resident model.** In the latest 50-agent
comparison the FP32 and INT8 medians were 1.700 and 1.603 ms with standard
activations. With the optional approximate FP32 activation they were
0.797 and 1.513 ms. Measure the long tail under the intended load.

| Policy | FP32 file | INT8 file | Saved |
| --- | ---: | ---: | ---: |
| Warehouse | 399,236 B | 105,128 B | 73.7% |
| Patrol | 397,444 B | 104,680 B | 73.7% |
| Priority, four rounds | 402,500 B | 106,168 B | 73.6% |

## Convert and run

With the NumPy package dependencies installed, run these commands from
the repository root. Neither conversion nor C inference requires PyTorch.

```sh
python -m edge_marl.quantization examples/models/warehouse.emrl warehouse.emq8
./build/edge_demo warehouse warehouse.emq8
python -m edge_marl.quantization --restore warehouse.emq8 restored.emrl
```

The last command expands the stored rows into approximate FP32 weights.
Keep the original for reference. Re-expansion cannot recover discarded bits.
Use the same C API for both formats. The PyTorch loader accepts FP32 files.

## What changes in the decisions?

All three variants start from the same trained weights. Restored FP32
isolates weight rounding. For the three policies below, INT8 also rounds
every affine input. The [rank experiment](architecture.md#keeping-close-candidates-distinguishable)
separately evaluates mixed precision. In the common-stream check the FP32 policy drives the world.
Each runtime sees the same observations and maintains its own memory.

| Task | Decisions with an option besides wait | Restored actions changed | INT8 actions changed |
| --- | ---: | ---: | ---: |
| Warehouse | 9,961 | 9 (0.09%) | 33 (0.33%) |
| Patrol | 23,040 | 25 (0.11%) | 105 (0.46%) |
| Priority | 8,192 | 2 (0.02%) | 3 (0.04%) |

The warehouse had 23,040 decisions in total. Of the 33 changes under INT8,
25 switched to waiting, two switched from waiting to bidding, and six
selected a different job. Including forced waits would hide some changes.

Each variant then acts on its own in identically seeded worlds. The
[measurements](data/precision.json) use 128 four-agent worlds per task,
80 ticks each, seed 84623. Priority uses the [four-round model](refinement.md#a-decision-that-needs-comparisons)
from seed 21001 on 2,048 one-step teams. These results describe one set of
weights per task. The small score differences do not establish equivalence.

| Outcome | FP32 | Restored FP32 | INT8 |
| --- | ---: | ---: | ---: |
| Warehouse deliveries per world | 32.656 | 32.656 | 32.641 |
| Rejected bids | 7.16% | 7.26% | 7.06% |
| Patrol coverage | 91.818% | 91.882% | 91.813% |
| Perfect priority teams | 99.414% | 99.365% | 99.414% |

## Native latency and memory

One thread on Windows x64, i9-11900KF, MinGW GCC 16.2 Release with
AVX2 and FMA. The warehouse model sees eight peers, fifteen available
actions and wait. The times below include the complete `em_step` call.
The first two runs use below-normal process priority, 1,000 warm-up calls, then
10,000 measurements per configuration. The [first run](data/precision-busy.csv)
overlapped one single-thread training job. The [repeat](data/precision-repeat.csv)
started after that job ended. Other processes were still active.

| Run | Agents due | FP32 median | INT8 median | FP32 P99 | INT8 P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 20 | 0.897 ms | 0.883 ms | 2.242 ms | 2.251 ms |
| First | 50 | 2.331 ms | 2.294 ms | 8.290 ms | 7.868 ms |
| Repeat | 20 | 0.915 ms | 0.901 ms | 7.782 ms | 6.410 ms |
| Repeat | 50 | 2.055 ms | 2.008 ms | 11.983 ms | 11.155 ms |

The 50-agent model and context together used **459,220 B for FP32 and
165,112 B for INT8**. This excludes stack, inputs, outputs, allocator
overhead and process memory. Restored FP32 used the full FP32 allocation.

The worst stall exceeded one second. Neither path met the 5 ms P99
target for a simultaneous 50-agent batch in these runs. Background load
changed the tail more than the choice of arithmetic did. Splitting work
across four phases reduced the INT8 P99 per call to 1.514 ms and 0.825 ms
respectively, with just 12 or 13 agents due per call.

### After reusing the score projection

The [standard activation](data/precision-shared.csv) and
[approximate FP32 activation](data/precision-fast.csv) runs used the same
native benchmark with 1,000 warmups, 10,000 measurements per case and idle
process priority on a shared machine. Each run interleaves all three
variants. Load varied between runs, so compare FP32 and INT8 within a row.
The approximation only affects FP32. The separate
[projection experiment](architecture.md#cpu-inference) times old and new
FP32 builds on identical changing inputs.

| FP32 activation | Agents due | FP32 median | INT8 median | FP32 P99 | INT8 P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 20 | 0.697 ms | 0.648 ms | 1.562 ms | 1.601 ms |
| Standard | 50 | 1.700 ms | 1.603 ms | 3.284 ms | 3.626 ms |
| Fast | 20 | 0.280 ms | 0.522 ms | 0.612 ms | 1.345 ms |
| Fast | 50 | 0.797 ms | 1.513 ms | 1.537 ms | 3.580 ms |

## Reproduce

Use the [shared AVX2 build](results.md#commands) and set `EM_LIBRARY` to
the library file. The first command evaluates the two bundled models
using NumPy and the C runtime. The optional priority example needs PyTorch.

```sh
python -m examples.precision --library "$EM_LIBRARY"
python -m examples.priority --seeds 1
python -m examples.precision --library "$EM_LIBRARY" --priority artifacts/priority/r4.emrl
./build-avx/edge_bench --compare examples/models/warehouse.emrl artifacts/precision/warehouse.restored.emrl artifacts/precision/warehouse.emq8 10000
./build-avx/edge_bench artifacts/precision/warehouse.emq8 stress
```

The three benchmark arguments select CSV variants 0, 1 and 2 respectively.
Each has its own context. All see identical inputs and timestamps. The
first caller rotates every batch. Loading and input generation are outside
the timed region. The INT8 path includes dynamic quantization. The stress
run found zero illegal choices over 100,000 decisions.

## File layout

The 64-byte header retains the [EMRL fields](models.md#file-layout), with
magic `EMQ8`. The count at byte 48 is the original number of parameters,
including biases. CRC32 covers the first 60 bytes and the actual packed
payload. For each affine layer, store these contiguous arrays in order.

1. A row-major signed INT8 matrix, with entries in [−127, 127].
2. One positive finite little-endian FP32 scale per output.
3. One finite little-endian FP32 bias per output.

The weight scale for each row is its largest absolute value divided by
127. Each input vector uses the same rule with its own scale. A scale
that rounds to zero is replaced with one. With the default rounding mode
values round to the nearest integer with ties to even, then clamp to
[−127, 127]. Products accumulate in INT32. Bias, nonlinearities, pooling,
time deltas, gates, persistent state and candidate scores remain FP32.

Selector 3 makes one exception. The option encoder keeps its input in FP32,
multiplies each INT8 weight by its row scale and accumulates in FP32.
Quantizing two close input values into the same bin could erase their
ordering before comparison. This layer needs no expanded weight buffer.
Storage and the other layers follow the same EMQ8 rules as above.

The [C kernel](../runtime/int8.c) uses a portable scalar path or AVX2.
Its paired products sum to at most 2 × 127² = 32,258 in magnitude, within
a signed 16-bit lane. The longest dot product fits in INT32. For background
see [per-axis quantization](https://ai.google.dev/edge/litert/models/quantization_spec)
and [dynamic quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
EMQ8 is specific to FlockStep.
