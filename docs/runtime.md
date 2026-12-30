# C17 runtime

Include [edge_marl.h](../include/edge_marl.h) and link the CMake target
`edge_marl::edge_marl`. The complete [C demo](../examples/demo.c) runs three
agents on a fixed snapshot at 25, 50 and 100 ms intervals. From the repository
root, with a single-configuration build in `build`, run

```sh
./build/edge_demo warehouse examples/models/warehouse.emrl
./build/edge_demo patrol examples/models/patrol.emrl
```

The optional `-DEM_AVX2=ON` build requires AVX2 and FMA on the target CPU.
It has no runtime dispatch. The default build leaves this option off.
Both builds load the original FP32 files and [INT8 files](precision.md)
through the same API. The header selects the arithmetic path.

For [same-schema task heads](models.md#compact-task-heads), load one full
model and call `em_model_load_head(base, data, size, &task)` for each
additional task. Initialize separate contexts to keep independent clocks.
The task borrows the immutable backbone. Release all task contexts, free
their task models, then free the base after its own contexts are gone.
`em_model_bytes` counts only owned storage. Sum it once per loaded model.
The Python binding retains borrowed weights for the lifetime of each child.

The FP32 score layer computes the shared 128-channel projection once per
agent. It keeps the partial sums in their original order and adds the 32
candidate channels separately. With 15 legal choices plus wait, this reduces
that layer from 81,920 to 20,480 multiply-adds. INT8 still uses each full
pair to determine the input scale.

The portable build also computes the 128-output FP32 layers in groups of
eight, preserving the four partial sums per neuron. Both builds pack
weights directly into their final internal layout during model loading.
This removes the AVX2 loader's 32 KiB transpose buffer. The file layout
and the amount of persistent model storage stay the same. Always load
each file with the library that will execute it.

With AVX2 enabled, `-DEM_FAST_TANH=ON` also enables an approximate vector
`tanh` for FP32 hidden layers. This switch defaults to off. It leaves the
clock sigmoid and INT8 path unchanged. Rounding can affect close decisions,
so compare scores and actions on your own data before deployment. The
[activation test](../tests/activation.c) checks a grid against double-precision
`tanh` and tests signed zero, saturation and nonfinite inputs.

For a standalone CMake consumer, install the headers, library and package
configuration with `cmake --install build --config Release --prefix /path/to/prefix`.
Set `-DCMAKE_PREFIX_PATH=/path/to/prefix` when configuring your application
and link the exported target.

```cmake
find_package(edge_marl CONFIG REQUIRED)
add_executable(controller main.c)
target_link_libraries(controller PRIVATE edge_marl::edge_marl)
```

The installed header also works with C++ callers. If building a shared library,
make its runtime binary available to the application through the platform's
normal loader search path.

## Ownership and lifetime

1. Read the model into memory and call `em_model_load` with the nonzero
   [schema ID](models.md) expected by your adapter. The loader copies the
   weights. Release the file buffer after the call. On success, compare
   **all three widths, both capacities and both clock limits** returned by
   `em_model_config` with the adapter's contract. Reject mismatches before
   creating a context. The configuration belongs to the immutable model.
2. Choose a capacity of 1–65,535 agents. `em_context_bytes(capacity)` returns
   the required arena size or zero for an invalid capacity. Allocate that many
   bytes with `malloc` or provide equally aligned storage. Pass the arena to
   `em_context_init` and keep it at the same address throughout its lifetime.
3. Call `em_agent_add` for each agent. Keep the entire returned handle.
   `em_agent_remove` invalidates it even if another agent later uses the same
   slot. Use `em_agent_read` to copy the last timestamp, initialization flag
   and 128 hidden floats.
4. Release the arena after the last call and discard its handles. Call
   `em_model_free` once all contexts using that model are gone.

Threads can share a model. Serialize access to each context. The runtime
creates no worker threads and `em_step` makes no heap allocations. Budget
`em_model_bytes(model)` once per model and one arena per context. Account
separately for stack space, caller buffers and allocator overhead.

## One decision batch

Build one `em_observation` per due agent from the same world snapshot. Call
`em_step(ctx, now_us, rows, count, out)` with a nonempty batch. Keep inputs,
arena and output storage disjoint and valid throughout the call. Skip the
call if nobody is due. Omitted agents keep their state.

| Input | Host contract |
| --- | --- |
| `self` | Supply exactly `self_size` floats in schema order. |
| `peers` | Submit only visible peers, up to `max_peers`. |
| `options` | Submit up to `max_options - 1` candidates. Set feature zero to `0.0f`. The runtime adds wait. |
| `legal` | Supply one byte per submitted option, `0` or `1`, or pass `NULL` to allow all. |

An empty `em_set` can be zero-initialized. For a nonempty set, provide
`values` and `ids`. Set `width` to the corresponding model width and
`stride` to the row spacing in **floats**, from `width` through 256. IDs must
be nonzero and unique within each set, including masked candidates.

`out[i]` belongs to `rows[i]`. Read `scores[0]` for wait and `scores[j + 1]`
for `options.ids[j]`. These are raw scores in submission order. Masked
options receive `-FLT_MAX` and contribute nothing to pooling. The highest
legal score wins, with exact ties going to the smallest ID. An `id` of zero
means issue no new command. This is always available, even with no legal
candidate. The host resolves competing decisions and applies actions.

## Clocks and resets

Use a nondecreasing microsecond clock per context. Different agents can
step at the same timestamp. Each initialized agent requires a timestamp
strictly later than its own last successful step.

| Condition | Result flags | Prior memory | Model time step |
| --- | --- | --- | --- |
| First step after add or reset | `EM_FIRST` | Zero | 1 |
| Elapsed time exceeds `reset_us` | `EM_GAP` | Zero | 1 |
| Otherwise, including exactly `reset_us` | 0 | Previous state | `elapsed_us / period_us` |

`em_agent_reset` clears one agent and preserves the context clock.
`em_context_reset` clears all agent states and the context clock, retaining
active handles. Use it to restart an episode at time zero.

## Simultaneous resource claims

Call [`em_resolve`](decisions.md#contention-feedback) after a successful
`em_step` if due agents must avoid simultaneous claims on a shared resource.
Pass one team at one timestamp, using the same action order and legal mask
as the input. Provide the `em_result.scores` array including the wait score.
Each agent ID must be stable and unique in the team. Real action IDs must
be positive and unique within a row. Resource IDs must be positive for
legal actions. Set `resource_ids` to NULL if actions already identify the
same resources across agents. Multiple actions may target one resource.

The helper accepts 1–64 rows, 0–31 real actions per row and 0–3 retries.
Ties within a row prefer wait, then the smaller action ID. Contenders
with equal switching losses prefer the smaller agent ID. Scores should be
comparable across agents. Calls allocate no heap memory.

- `initial_conflicts` counts excess initial requests, one less than the
  number of claimants for each contested resource.
- `retries` counts rounds of simultaneous reselection for this team.
- `forced_waits` counts losers still blocked when the retry limit is reached.
  Voluntary waits are excluded.

Resolution has no access to model state. If it fails, both output buffers
stay unchanged and the earlier successful step remains committed. Fix the
intents and retry only resolution. Reservations last for one call. The
host still manages occupancy, travel times and any constraints spanning ticks.

## Failures and retry

Check for `EM_OK` before consuming results. On any `em_step` error, the
entire batch leaves agent states, the context clock and the caller's output
unchanged. Correct the input and resubmit the batch. The original timestamp
can be reused if it satisfies the clock rules.

| Status | Check |
| --- | --- |
| `EM_INVALID` | Pointers, alignment, dimensions, strides, zero IDs, mask bytes or reserved wait feature |
| `EM_FORMAT` | Model header, layout, file length or CRC |
| `EM_SCHEMA` | Adapter and model schema IDs |
| `EM_CAPACITY` | Available slots, batch size or set limits |
| `EM_HANDLE` | Removed agent or handle from another context |
| `EM_TIME` | Context and agent timestamps |
| `EM_DUPLICATE` | Repeated agent in a batch or repeated ID in a set |
| `EM_NUMERIC` | Nonfinite weights, active features or intermediate values |
| `EM_MEMORY` | Arena size or model allocation failure |

Use `em_status_string` for a short diagnostic.
