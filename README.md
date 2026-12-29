# edge-marl

A CPU-first framework for agents that share a neural policy and run on independent clocks.

[中文设计稿](DESIGN.zh-CN.md) · [MIT License](LICENSE)

The first milestone pairs a C17 inference library with a PyTorch reference.
Each agent keeps its own recurrent state. The host submits only agents that
are ready to act, along with their observations and available actions.

| Simulated time | Agent A | Agent B | Agent C |
| ---: | ---: | ---: | ---: |
| 0 ms | initial | initial | initial |
| 25 ms | 25 ms | — | — |
| 50 ms | 25 ms | 50 ms | — |
| 75 ms | 25 ms | — | — |
| 100 ms | 25 ms | 50 ms | 100 ms |

At 100 ms a single call advances three different clocks. Reordering the
batch must preserve each agent's decision and memory.

Two synthetic examples will exercise the same runtime with different
features and policies. Warehouse vehicles bid for orders. Patrol agents
choose directions to cover a changing area. The host resolves conflicts
and feeds execution results back to the policy.

**Status** — design draft. The budgets in the design document are targets.
