"""Compare raw actions with bounded retries on the same synthetic worlds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from edge_marl.coordination import Intent, Resolver
from edge_marl.format import load_model

from .evaluate import reference_scores
from .worlds import WORLDS, Patrol


def resources(world, frame, due):
    """Map local option slots to nonzero IDs in this world and tick only."""
    if isinstance(world, Patrol):
        target = world.xy[:, due, None] + world.moves
        ids = 1 + target[..., 0] * world.side + target[..., 1]
    else:
        # Each warehouse slot refers to one order for this tick.
        ids = np.arange(1, world.slots + 1)
    return np.where(frame.legal[:, due], ids, 0)


def arbitrate(resolve, world, frame, due, scores, actions, cap, stats):
    keys = resources(world, frame, due)
    proposals = actions[:, due]
    padded = np.pad(keys, ((0, 0), (0, 0), (1, 0)))
    chosen = np.take_along_axis(padded, proposals[..., None], axis=-1)[..., 0]
    ordered = np.sort(chosen, axis=1)
    clashes = (ordered[:, 1:] != 0) & (ordered[:, 1:] == ordered[:, :-1])
    stats["conflicts"] += int(clashes.sum())
    if cap < 0:
        return
    # The C helper can also take a whole uncontested team. Skip those calls here
    # to avoid packing many small Python objects in the batched simulation.
    ids = range(1, keys.shape[-1] + 1)
    for i in np.flatnonzero(clashes.any(axis=1)):
        intents = [
            Intent(agent, ids, scores[i, j], keys[i, j], frame.legal[i, agent])
            for j, agent in enumerate(due)
        ]
        result = resolve(intents, cap)
        actions[i, due] = result.actions
        stats["forced_waits"] += result.forced_waits
        for r in range(result.retries):
            stats["rounds"][r] += 1


@torch.inference_mode()
def episode(scenario, actor, resolve, count, agents, seed, cap, common_start=False):
    world = WORLDS[scenario](count, agents, seed)
    if common_start:
        if not isinstance(world, Patrol):
            raise ValueError("Shared starts are specific to patrol")
        world.xy[:] = world.xy[:, :1].copy()
        world.visited.fill(False)
        world.mark()
    memory = torch.zeros(*world.shape, actor.hidden_size)
    stats = {"conflicts": 0, "forced_waits": 0, "rounds": [0, 0, 0]}
    for _ in range(world.horizon):
        frame, due = world.observe(), world.due()
        actions = np.zeros(world.shape, int)
        if len(due):
            scores = reference_scores(world, frame, actor, memory, due).numpy()
            actions[:, due] = scores.argmax(-1)
            if len(due) > 1:
                arbitrate(resolve, world, frame, due, scores, actions, cap, stats)
        world.advance(actions, frame)
    return {**world.metrics(), **stats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("examples/models"))
    p.add_argument("--scenario", choices=WORLDS, default="patrol")
    p.add_argument("--agents", type=int, choices=(2, 3, 4), default=4)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--seed", type=int, default=941405)
    p.add_argument("--common-start", action="store_true")
    args = p.parse_args()
    if args.worlds < 1 or args.seed < 0:
        p.error("Expected a positive world count and nonnegative seed")
    if args.common_start and args.scenario != "patrol":
        p.error("--common-start requires patrol")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    resolve = Resolver(args.library)
    model = args.models / f"{args.scenario}.emrl"
    actor = load_model(model, WORLDS[args.scenario].schema)
    for cap in (-1, 0, 1, 2, 3):
        result = episode(
            args.scenario,
            actor,
            resolve,
            args.worlds,
            args.agents,
            args.seed,
            cap,
            args.common_start,
        )
        print(json.dumps({"retries": "raw" if cap < 0 else cap, **result}, allow_nan=False))


if __name__ == "__main__":
    main()
