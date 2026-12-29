"""Compare precision on a common stream and in independent closed loops."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from edge_marl.native import Runtime
from edge_marl.quantization import quantize, restore

from .evaluate import native_actions, rollout
from .worlds import WORLDS


def variants(original, folder, name):
    packed = folder / f"{name}.emq8"
    expanded = folder / f"{name}.restored.emrl"
    if original.resolve() == expanded.resolve():
        raise ValueError("Choose a separate output directory")
    quantize(original, packed)
    restore(packed, expanded)
    return {"fp32": original, "restored": expanded, "int8": packed}


def compare(world_type, paths, library, count, seed):
    world = world_type(count, 4, seed)
    report = {
        k: {"bytes": p.stat().st_size, "changed": 0, "to_wait": 0, "from_wait": 0}
        for k, p in paths.items()
    }
    total = choices = 0
    with ExitStack() as stack:
        agents = {
            k: stack.enter_context(Runtime(library, p, world_type.schema, 4 * count))
            for k, p in paths.items()
        }
        # All three see the same trajectory. Each retains its own recurrent state.
        for _ in range(world.horizon):
            frame = world.observe()
            active = world.elapsed[world.t] >= 0
            total += int(active.sum()) * count
            choices += int(frame.legal[:, active].any(-1).sum())
            ref = native_actions(world, frame, agents["fp32"])
            for name in ("restored", "int8"):
                actions = native_actions(world, frame, agents[name])
                world.verify(actions, frame)
                report[name]["changed"] += int((ref != actions).sum())
                report[name]["to_wait"] += int(((ref != 0) & (actions == 0)).sum())
                report[name]["from_wait"] += int(((ref == 0) & (actions != 0)).sum())
            world.advance(ref, frame)
        report["fp32"]["outcome"] = world.metrics()
        # Give each model control of the environment from the same starting state.
        for name in ("restored", "int8"):
            trial = world_type(count, 4, seed)
            outcome = rollout(trial, "policy", native=agents[name])
            if outcome.pop("decisions") != total:
                raise AssertionError("Decision schedules differ")
            report[name]["outcome"] = outcome
    return {"decisions": total, "with_options": choices, "models": report}


def priority_check(library, paths):
    import torch

    from .priority import PRIORITY, teams

    torch.set_num_threads(1)
    data, ids = teams(2048, 521001)
    return assignment_check(library, paths, PRIORITY, data, ids)


def assignment_check(library, paths, schema, data, ids, reference=None, control=None):
    from .priority import native_ids, outcomes

    decisions = {k: native_ids(library, p, data, ids, schema) for k, p in paths.items()}
    if control:
        paths = {**paths, "dynamic": paths["int8"]}
        decisions["dynamic"] = native_ids(control, paths["int8"], data, ids, schema)
    report = {}
    for name, actions in decisions.items():
        matches = ids == actions[:, None]
        if not matches.any(1).all():
            raise AssertionError("Unknown resource ID")
        selected = matches.long().argmax(1)
        report[name] = {
            "bytes": paths[name].stat().st_size,
            "changed": int((actions != decisions["fp32"]).sum()),
            **outcomes(selected, data, ids),
        }
    result = {"decisions": len(ids), "models": report}
    if reference is not None:
        result["fp32_vs_torch"] = int((decisions["fp32"] != reference).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("examples/models"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/precision"))
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--seed", type=int, default=84623)
    parser.add_argument("--priority", type=Path, help="Optional first-seed priority model")
    args = parser.parse_args()
    if not 1 <= args.worlds <= 16383 or args.seed < 0:
        parser.error("Expected 1–16383 worlds and a nonnegative seed")
    args.out.mkdir(exist_ok=True, parents=True)
    report = {"worlds": args.worlds, "seed": args.seed}
    for name, world in WORLDS.items():
        paths = variants(args.models / f"{name}.emrl", args.out, name)
        report[name] = compare(world, paths, args.library, args.worlds, args.seed)
        print(name, report[name], flush=True)
    if args.priority:
        paths = variants(args.priority, args.out, "priority")
        report["priority"] = priority_check(args.library, paths)
        print("priority", report["priority"], flush=True)
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "results.json").write_text(output + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
