# Bring your own candidates

[`examples/first_policy.py`](../examples/first_policy.py) trains and deploys
a tiny station selector. It uses the same shared library as the two larger
examples. No task-specific code is compiled into the runtime.

## Try it

Use Python 3.10+ in a virtual environment with a C17 compiler and CMake.
From the repository root run

```sh
python -m pip install -e ".[train]"
cmake -S . -B build-shared -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-shared --config Release
python -m examples.first_policy --library build-shared/libedge_marl.so
```

Use `build-shared/Release/edge_marl.dll` for Visual Studio or
`build-shared/libedge_marl.dll` for MinGW with Ninja. The script generates
4,096 labeled records, runs 360 CPU updates, exports `artifacts/charger.emrl`
and asks the C library to score 2,048 independent held-out observations.

## Define the adapter

An agent can wait or pick one of two charging stations. A synthetic teacher
waits when the battery is at least half full or both stations are closed.
Otherwise it minimizes `0.6 × distance + 0.4 × queue` among available stations.

| Data | Shape for one decision | Convention |
| --- | --- | --- |
| Self | `[1]` | Battery fraction mapped to `2x − 1` |
| Peers | `[0, 1]` | No peer observations in this task |
| Options | `[2, 3]` | Each row is `[0, 2 × distance − 1, 2 × queue − 1]` |
| Legal mask | `[2]` | A closed station cannot be selected |
| Host keys | `[2]` | 17 and 42, independent of the training labels |

The training labels are zero for wait, one for the first option and two for
the second. The C library returns the host key. Keep the correct key attached
to each row if your host sorts the options.

## Send a new request

After running the training example, use the NumPy binding without importing
the training stack. The code below uses the same schema and assumes a
working directory at the repository root.

```python
import numpy as np
from edge_marl import Schema
from edge_marl.native import Observation, Runtime

schema = Schema("charger-v1", ("battery_centered",), ("unused",),
                ("wait", "distance_centered", "queue_centered"),
                max_peers=0, max_options=3)
row = Observation(
    agent=0,
    own=np.array([-0.6]),  # 20% battery
    peers=np.empty((0, 1)),
    peer_ids=np.empty(0, dtype=int),
    options=np.array([[0, -0.8, -0.4], [0, 0.6, 0.2]]),
    option_ids=np.array([17, 42]),
    legal=np.array([True, True]),
)
with Runtime("build-shared/libedge_marl.so", "artifacts/charger.emrl", schema, 1) as rt:
    print(rt.step(0, [row])[0].action)
```

The example trains on one-step observations. It illustrates feature scaling,
masking, export and ID mapping. Use trajectories with multiple steps when a
task requires memory. Keep the host responsible for executing decisions.

## Why center the features?

[Run the paired experiment](../examples/scaling_study.py) with
`python -m examples.scaling_study`. It compares raw fractions in [0, 1]
with the same inputs mapped to [−1, 1] using `2x − 1`. The reserved wait
flag and masks are unchanged. Each pair shares its network initialization,
4,096 training records, action labels, minibatch draws and 360 optimizer
updates. The ten initialization seeds run from 1001 to 1010. All use a
separate set of 4,096 evaluation records with seed 77003.

| Agreement with teacher | Raw median | Centered median |
| --- | ---: | ---: |
| All actions | 98.69% | 99.46% |
| Wait versus charge | 99.13% | 99.71% |
| Correct station when charging is due and both are open | 98.81% | 99.01% |

On seed 1005, the raw model chose wait on all 4,096 records. It matched
50.63% of the labels because the teacher waited that often. Its centered
counterpart matched 99.46% of the labels. Across all ten centered fits,
overall agreement ranged from 99.37% to 99.54%.

The third row counts abstentions as errors on the 1,509 two-station
decisions. Check the action distribution as well as overall agreement.
The [per-seed results](data/scaling.json) concern this synthetic threshold
task and a fixed optimizer. Scaling is part of the training contract. Always
retrain and revalidate after a change to the input representation.
