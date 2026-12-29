"""Regenerate the standalone patrol replay from recorded actions."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from edge_marl.native import Runtime

from .evaluate import native_actions, reference_actions
from .worlds import Patrol

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs/patrol.html"
MODEL = ROOT / "examples/models/patrol.emrl"


def cells(world):
    x, y = world.xy[..., 0], world.xy[..., 1]
    return (world.side - 1 - y) * world.side + x


def record(seed, library=None):
    """Follow the same event sequence as the four-agent evaluation."""
    size = 32
    worlds = [Patrol(size, 4, seed) for _ in range(2)]
    if library:
        backend = Runtime(library, MODEL, Patrol.schema, size * 4)
    else:
        import torch
        from edge_marl.format import load_model

        torch.set_num_threads(1)
        policy = load_model(MODEL, Patrol.schema)
        memory = torch.zeros(size, 4, policy.hidden_size)
        backend = nullcontext()
    traces = []
    with backend as runtime:
        for i, world in enumerate(worlds):
            path = [cells(world)]
            for _ in range(world.horizon):
                frame = world.observe()
                if i == 0:
                    actions = frame.greedy.copy()
                    actions[:, world.t % world.period != 0] = 0
                elif library:
                    actions = native_actions(world, frame, runtime)
                else:
                    actions = reference_actions(world, frame, policy, memory)
                world.advance(actions, frame)
                path.append(cells(world))
            traces.append(np.stack(path, axis=1))
    return np.stack(traces, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--seed", type=int, default=19004)
    parser.add_argument("--output", type=Path, default=Path("artifacts/patrol.html"))
    args = parser.parse_args()
    traces = record(args.seed, args.library)
    page = PAGE.read_text(encoding="utf8")
    marker = '<script id="frames" type="application/json">'
    before, data = page.split(marker, 1)
    _, after = data.split("</script>", 1)
    rows = [json.dumps(world.tolist(), separators=(",", ":")) for world in traces]
    encoded = '{"seed":' + str(args.seed) + ',"worlds":[\n' + ",\n".join(rows) + "\n]}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        before + marker + encoded + "</script>" + after, encoding="utf8", newline="\n"
    )
    print(f"Saved {len(rows)} paired worlds to {args.output}")


if __name__ == "__main__":
    main()
