# Policies and EMRL v1

The [PyTorch policy](../python/edge_marl/policy.py) and
[C17 runtime](runtime.md) share a temporal cell and a scoring head. Each task supplies its own
feature contract and trained weights. One policy serves all agents in a task.

## Feature contract

The [example schemas](../examples/contracts.py) define the exact column
order. The `observe` methods in [worlds.py](../examples/worlds.py) define
units, normalization, visibility and legality. Preserve both when porting an
adapter.

| Model | Schema ID | Self / peer / option widths | Max peers / options including wait | FP32 parameters | File bytes |
| --- | --- | --- | --- | ---: | ---: |
| [warehouse-v1](../examples/models/warehouse.emrl) | `0xdec55e4f34fa501f` | 24 / 12 / 16 | 8 / 16 | 99,793 | 399,236 |
| [patrol-v1](../examples/models/patrol.emrl) | `0x0dbb9afadb661165` | 18 / 8 / 10 | 4 / 9 | 99,345 | 397,444 |

Both use a 50,000 µs model period and a 400,000 µs reset threshold.
Column zero of each submitted option is zero. Both backends prepend the
always-legal wait vector `[1, 0, …, 0]`. The PyTorch batch uses FP32 tensors
`own[B,S]`, `peers[B,P,R]`, `options[B,K,O]`, `hidden[B,128]` and `dt[B,1]`
in model periods. Supply boolean masks `peer_mask[B,P]` and `legal[B,K]`.
The returned logits have shape `[B,K+1]`. Index zero denotes wait. Convert
index `j+1` to the host ID of option `j`. Keep rows in ascending ID order
when comparing PyTorch argmax with C's smallest-ID tie break.

[`Schema.identifier`](../python/edge_marl/schema.py) takes the first eight
bytes of SHA-256 over the UTF-8 encoding of
`json.dumps(asdict(schema), sort_keys=True, separators=(",", ":"))` and
interprets them as an unsigned little-endian integer. This covers the name,
ordered column names, capacities and clocks. Bump the schema name whenever
the meaning or scale of a column changes. Those transformations live in the
adapter and cannot be inferred from the file.

## Training and evaluation

From the repository root in a Python 3.10+ environment, run

```sh
python -m pip install -e ".[train]"
python -m examples.train --seed 7921 --worlds 48 --steps 640 --batch 48 --output artifacts/models
python -m examples.evaluate --models artifacts/models --seed 19000 --worlds 32
```

These commands train both scenarios and evaluate the exported policies on
separate seeds alongside greedy and expert controllers. To train one, add
`--scenario warehouse` or `--scenario patrol` to the training command.
Evaluation expects both files in the chosen directory.

All demonstrations come from the two synthetic worlds in this repository.
Each episode lasts 80 ticks of 25 ms with teams of one to four agents.
Decision intervals are 1, 2, 4 and 2 ticks by agent position. The command
above generates 48 worlds per team size, or 24,960 agent decisions per task.

- **Warehouse** has eight renewable job slots. The expert yields to a closer
  visible idle peer, then ranks remaining jobs by distance, priority and age.
  The host awards a contested job to the nearest bidder.
- **Patrol** uses eight moves on a 13 × 13 grid. The expert weights new
  cells, nearby unexplored area, interest, peer spacing, motion continuity
  and borders. Moves outside the grid are masked.

[`examples.train`](../examples/train.py) chooses greedy behavior with 15%
probability during collection and always labels actions with the expert.
[`fit`](../python/edge_marl/imitation.py) uses AdamW and cross-entropy on
five-decision windows. Each starts with zero memory and `dt=1`. Steps with
only wait available update memory but contribute no direct loss. The models
imitate heuristics. Test longer histories, new team sizes and different clock
patterns in your own environment before deployment.

## File layout

This section describes FP32. The [EMQ8 layout](precision.md#file-layout)
uses the same dimensions, clocks, selector and depth with packed matrices.

The [writer](../python/edge_marl/format.py) and [loader](../runtime/model.c)
use a 64-byte header followed by contiguous, finite IEEE 754 binary32
parameters. All numbers are little-endian. Offsets are in bytes.

| Offset | Type | Field |
| ---: | --- | --- |
| 0 | 4 bytes | ASCII `EMRL` |
| 4, 8 | 2 × u32 | Version 1, selector 1 (base), 2 (refinement) or 3 (relative rank) |
| 12 | u64 | Schema ID |
| 20, 24, 28 | 3 × u32 | Self width S, peer width R, option width O |
| 32, 36 | 2 × u32 | Maximum peers, maximum options including wait |
| 40, 44 | 2 × u32 | `period_us`, `reset_us` |
| 48 | u32 | Parameter count N including biases |
| 52, 56 | 2 × u32 | Refinement depth K, then reserved zero |
| 60 | u32 | `zlib.crc32(data[:60] + data[64:])` |
| 64 | N × f32 | Weights and biases in the order below |

S and R range from 1 to 256, O from 2 to 256. Peer capacity is 0–32 and
option capacity is 1–32. Clocks satisfy `1 <= period_us <= reset_us`.
The file is exactly `64 + 4*N` bytes, at most 5,000,064 bytes. The CRC
detects accidental corruption. Obtain models from a trusted source.

Each affine layer stores its row-major weight matrix `[outputs, inputs]`
followed by `[outputs]` biases. Each contributes `outputs * (inputs + 1)`
floats. There are no tensor offsets or padding.

| Layer in file order | Inputs → outputs |
| --- | --- |
| `own`, `peer`, `option` | S → 32, R → 16, O → 32 |
| `trunk` | 210 → 128 |
| `left`, `right`, `time_a`, `time_b` | 128 → 128 each |
| `score`, `out` | 160 → 32, 32 → 1 |
| `refine` (selector 2 only) | 64 → 32 |

Selectors 1 and 3 require K = 0 and have the same parameter layout.
Selector 2 requires 1 ≤ K ≤ 4 and appends exactly 2,080 parameters.
All three share the same C API and per-agent state layout. Older runtimes
reject unknown selectors. Existing base and refinement files still load.

The three encoders use tanh. Concatenate the self encoding, mean visible
peer encoding, visible fraction of peer capacity, mean legal option encoding
including wait, and legal fraction of option capacity. Empty peers give a
zero mean and fraction. This yields 82 features `z`. For each legal option
embedding `e`, the network uses the same updated hidden state to score it.

```text
u = tanh(trunk(concat(z, previous_hidden)))
g = sigmoid(time_a(u) * dt + time_b(u))
h = (1 - g) * tanh(left(u)) + g * tanh(right(u))
anchor[i] = score(concat(h, e[i]))
v[i] = tanh(anchor[i])
repeat K times:
    m = mean(v[i] over legal candidates, including wait)
    v[i] = tanh(anchor[i] + refine(concat(v[i], m)))
logit[i] = out(v[i])
```

Only `h` persists until the next decision. All candidates in a round use
the same frozen mean, computed separately for each agent. The optional
rounds reuse one affine layer and never advance the clock. Training and
inference use the same fixed depth. See the [depth experiment](refinement.md).

### Relative rank

Train with `Policy(schema, relative_rank=True)` or the
[`--relative-rank` flag](architecture.md). Selector 3 keeps the same encoders, pooled input, clock
and wait embedding. For the score layer only, replace each real candidate's
32 channels with their soft positions among legal real candidates `L`.

```text
r[i,k] = sum(1 + clamp(256 * (e[i,k] - e[j,k]), -1, 1) for j in L)
         / (max_options - 1)
anchor[i] = score(concat(h, r[i]))
```

Each channel gives 1 for a tie, including the self-comparison. Differences
inside ±1/256 have a linear gradient. The denominator uses schema capacity,
so the same position is comparable across different set sizes. If only
wait is legal, skip the comparison. The C runtime evaluates each unordered
pair once and reuses score scratch space. With `m` legal real candidates
this costs `32 * m * (m - 1) / 2` channel comparisons. Train for the chosen
selector because the input to the score layer changes.

## Add a task

1. Define a versioned `Schema` with distinct column names per group and
   `"wait"` as the first option column. Document normalization and units.
2. Implement the observation adapter and host action resolver. For the
   supplied training loop, register a world in `WORLDS` and provide
   `Frame` labels as wait or one-based option indices. Keep each local
   trajectory length divisible by five or adapt the windowing code.
3. Train `Policy(schema)` and call `export_model`. Pin the expected schema ID
   and configuration in the C adapter. Compare both backends on identical
   snapshots, including missing peers, masked options and clock resets.
