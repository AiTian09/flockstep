# How much does INT8 save?

Both C builds support two file types. `EMRL` is the original FP32 model.
`EMQ8` keeps matrices in INT8 and quantizes each input vector immediately
before its matrix product. There is no calibration set. The existing FP32
examples remain the default.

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
isolates weight rounding. INT8 additionally rounds the input to every
affine layer. In the common-stream check the FP32 policy drives the world.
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

The [C kernel](../runtime/int8.c) uses a portable scalar path or AVX2.
Its paired products sum to at most 2 × 127² = 32,258 in magnitude, within
a signed 16-bit lane. The longest dot product fits in INT32. For background
see [per-axis quantization](https://ai.google.dev/edge/litert/models/quantization_spec)
and [dynamic quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
EMQ8 is specific to FlockStep.
