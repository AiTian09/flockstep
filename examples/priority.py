"""Can four agents allocate shared resources from differently ordered lists?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model
from edge_marl.imitation import Trajectories, fit
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy

from .summary import DEPTHS

PRIORITY = Schema(
    "priority-v1",
    ("first", "second", "third", "fourth"),
    ("unused",),
    ("wait", "cost"),
    max_peers=0,
    max_options=9,
)


def teams(count, seed):
    """The host supplies queue positions. It never exposes the cost ranks."""
    rng = torch.Generator().manual_seed(seed)
    # Draw without replacement to keep the correct assignment unique.
    costs = torch.rand(count, 64, generator=rng).argsort(1)[:, :8]
    available = torch.randint(4, 9, (count, 1), generator=rng)
    order = torch.rand(count * 4, 8, generator=rng).argsort(1)
    local = costs.repeat_interleave(4, 0).gather(1, order)
    legal = order < available.repeat_interleave(4, 0)
    role = torch.arange(count * 4) % 4
    ranked = local.masked_fill(~legal, 64).argsort(1)
    labels = ranked.gather(1, role[:, None]) + 1
    x = local.float() * (2.0 / 63) - 1
    data = Trajectories(
        torch.eye(4)[role, None],
        torch.empty(count * 4, 1, 0, 1),
        torch.empty(count * 4, 1, 0, dtype=torch.bool),
        torch.stack([torch.zeros_like(x), x], dim=-1)[:, None],
        legal[:, None],
        torch.ones(count * 4, 1, 1),
        labels,
    )
    # IDs are for evaluation only. Zero is reserved for wait.
    ids = torch.cat([torch.zeros(count * 4, 1, dtype=torch.long), order + 1], 1)
    return data, ids


def outcomes(selected, data, ids):
    correct = (selected == data.actions[:, 0]).view(-1, 4)
    assigned = ids.gather(1, selected[:, None]).view(-1, 4).sort(1).values
    duplicate = (assigned[:, 1:] == assigned[:, :-1]) & (assigned[:, 1:] != 0)
    return {
        "perfect_team": correct.all(1).float().mean().item(),
        "collision": duplicate.any(1).float().mean().item(),
        "wait": (selected == 0).float().mean().item(),
        "by_position": correct.float().mean(0).tolist(),
    }


@torch.no_grad()
def assignment_scores(model, data):
    predictions = []
    for rows in torch.arange(len(data.own)).split(512):
        own, peers, visible, options, legal, dt, _ = data.batch(rows)
        state = own.new_zeros(len(rows), model.hidden_size)
        scores, _ = model(
            own[:, 0], peers[:, 0], visible[:, 0], options[:, 0], legal[:, 0], state, dt[:, 0]
        )
        predictions.append(scores)
    return torch.cat(predictions)


def choose(model, data):
    return assignment_scores(model, data).argmax(1)


def native_ids(library, path, data, ids, schema=PRIORITY):
    """Return host resource IDs under the shuffled order for each team member."""
    with Runtime(library, path, schema, 512) as runtime:
        return runtime_ids(runtime, data, ids)


def runtime_ids(runtime, data, ids):
    """Replay one-step assignments with 512 independent agent slots."""
    selected = []
    for batch in torch.arange(len(data.own)).split(512):
        runtime.reset()
        rows = [
            Observation(
                i,
                data.own[j, 0].numpy(),
                data.peers[j, 0].numpy(),
                np.empty(0, dtype=int),
                data.options[j, 0].numpy(),
                ids[j, 1:].numpy(),
                data.legal[j, 0].numpy(),
            )
            for i, j in enumerate(batch.tolist())
        ]
        selected.extend(d.action for d in runtime.step(0, rows))
    return torch.tensor(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--library", type=Path, help="Check native IDs for the first training seed")
    parser.add_argument("--out", type=Path, default=Path("artifacts/priority"))
    args = parser.parse_args()
    if min(args.steps, args.seeds) <= 0:
        parser.error("Expected positive seeds and updates")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    for i in range(args.seeds):
        seed = 21001 + i
        train, _ = teams(4096, seed)
        test, ids = teams(2048, seed + 500000)
        for name, depth in DEPTHS.items():
            torch.manual_seed(seed)
            model = Policy(PRIORITY, refinement_steps=depth)
            fit(model, train, args.steps, 128, seed)
            selected = choose(model, test)
            scores = outcomes(selected, test, ids)
            if i == 0:
                path = args.out / f"{name}.emrl"
                export_model(model, path)
                if args.library:
                    native = native_ids(args.library, path, test, ids)
                    reference = ids.gather(1, selected[:, None]).flatten()
                    scores["native_id_changes"] = int((native != reference).sum())
            row = {"seed": seed, "depth": depth, **scores}
            results.append(row)
            print(json.dumps(row), flush=True)
    report = {"steps": args.steps, "train_teams": 4096, "eval_teams": 2048, "runs": results}
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
