"""Pair each controller with the same held-out synthetic worlds and event streams."""

import argparse
import json
from pathlib import Path

import numpy as np
from edge_marl.native import Observation, Runtime

from .worlds import WORLDS


def native_actions(world, frame, native):
    rows = []
    due = world.due()
    if not len(due):
        return np.zeros(world.shape, int)
    ids = np.arange(1, frame.options.shape[2] + 1, dtype=np.uint32)
    for w in range(world.worlds):
        for a in due:
            visible = frame.visible[w, a]
            rows.append(
                Observation(
                    int(w * world.agents + a),
                    frame.own[w, a],
                    frame.peers[w, a, visible],
                    world.other[a, visible] + 1,
                    frame.options[w, a],
                    ids,
                    frame.legal[w, a],
                )
            )
    results = native.step(world.t * 25000, rows)
    actions = np.zeros(world.shape, int)
    actions[:, due] = np.array([r.action for r in results]).reshape(world.worlds, len(due))
    return actions


def reference_scores(world, frame, actor, memory, due):
    """One evaluation per due agent, including the wait score."""
    import torch

    ids = torch.as_tensor(due)
    with torch.no_grad():
        elapsed = world.elapsed[world.t, due]
        reset = (elapsed == 0) | (elapsed > world.schema.reset_us)
        if reset.any():
            memory[:, ids[reset]] = 0
        periods = np.where(reset, 1, elapsed / world.schema.period_us)
        dt = np.tile(periods.astype(np.float32), (world.worlds, 1))
        scores, state = actor(
            *(torch.from_numpy(a[:, due]).flatten(0, 1) for a in frame.inputs()),
            memory[:, ids].flatten(0, 1),
            torch.from_numpy(dt.reshape(-1, 1)),
        )
        memory[:, ids] = state.reshape(world.worlds, len(due), -1)
        return scores.reshape(world.worlds, len(due), -1)


def reference_actions(world, frame, actor, memory):
    actions = np.zeros(world.shape, int)
    due = world.due()
    if len(due):
        actions[:, due] = reference_scores(world, frame, actor, memory, due).argmax(-1).numpy()
    return actions


def rollout(world, mode, native=None, actor=None):
    if actor is not None:
        import torch

        memory = torch.zeros(*world.shape, actor.hidden_size)
    if native is not None:
        native.reset()
    decisions = 0
    for _ in range(world.horizon):
        frame = world.observe()
        if mode in ("greedy", "expert"):
            actions = getattr(frame, mode).copy()
            actions[:, world.elapsed[world.t] < 0] = 0
        elif native is not None:
            actions = native_actions(world, frame, native)
            if actor is not None:
                expected = reference_actions(world, frame, actor, memory)
                np.testing.assert_array_equal(actions, expected, err_msg=f"tick {world.t}")
        elif actor is not None:
            actions = reference_actions(world, frame, actor, memory)
        else:
            raise ValueError("No policy backend")
        decisions += len(world.due()) * world.worlds
        world.advance(actions, frame)
    return {**world.metrics(), "decisions": decisions}


def evaluate(args):
    rows = []
    for name, cls in WORLDS.items():
        model = args.models / f"{name}.emrl"
        actor = None
        if args.check_reference or not args.library:
            import torch
            from edge_marl.format import load_model

            torch.set_num_threads(1)
            actor = load_model(model, cls.schema)
        for n in range(1, 5):
            for mode in ("greedy", "expert", "policy"):
                world = cls(args.worlds, n, args.seed + n)
                if mode != "policy":
                    result = rollout(world, mode)
                elif args.library:
                    with Runtime(args.library, model, cls.schema, n * args.worlds) as rt:
                        result = rollout(world, mode, native=rt, actor=actor)
                else:
                    result = rollout(world, mode, actor=actor)
                record = {"scenario": name, "agents": n, "mode": mode, **result}
                rows.append(record)
                print(json.dumps(record, allow_nan=False), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("examples/models"))
    parser.add_argument("--library", type=Path, help="Run the native shared library")
    parser.add_argument("--check-reference", action="store_true", help="Compare every action")
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=19000)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.check_reference and not args.library:
        parser.error("--check-reference requires --library")
    if args.worlds < 1:
        parser.error("--worlds must be positive")
    if args.library and 4 * args.worlds > 65535:
        parser.error("--library supports at most 16383 four-agent worlds")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    rows = evaluate(args)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"seed": args.seed, "worlds": args.worlds, "rows": rows}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
