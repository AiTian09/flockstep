"""Pair input scalings on fresh initialization seeds for the charging example."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from edge_marl.imitation import fit
from edge_marl.policy import Policy

from .first_policy import STATIONS, samples

RAW = replace(
    STATIONS, name="charger-raw-v1", own=("battery",), option=("wait", "distance", "queue")
)


@torch.no_grad()
def evaluate(actor, data):
    own, peers, visible, options, legal, dt, labels = data.batch(slice(None))
    hidden = torch.zeros(len(own), actor.hidden_size)
    logits, _ = actor(
        own[:, 0], peers[:, 0], visible[:, 0], options[:, 0], legal[:, 0], hidden, dt[:, 0]
    )
    predicted = logits.argmax(1)
    target = labels[:, 0]
    choose = (target != 0) & legal[:, 0].all(1)
    agree = predicted == target

    def fraction(mask):
        return float(mask.double().mean())

    return {
        "agreement": fraction(agree),
        "wait_agreement": fraction((predicted == 0) == (target == 0)),
        "two_open_agreement": fraction(agree[choose]),
        "predicted_wait": fraction(predicted == 0),
    }


def study(seeds=10, steps=360):
    raw = (samples(4096, 870, centered=False), samples(4096, 77003, centered=False))
    centered = (samples(4096, 870), samples(4096, 77003))
    for a, b in zip(raw, centered):
        if not torch.equal(a.actions, b.actions) or not torch.equal(a.legal, b.legal):
            raise ValueError("Inconsistent demonstrations")
    target = raw[1].actions[:, 0]
    report = {
        "train_examples": 4096,
        "eval_examples": 4096,
        "batch": 64,
        "steps": steps,
        "train_seed": 870,
        "eval_seed": 77003,
        "sampler_seed": 901,
        "wait_fraction": float((target == 0).double().mean()),
        "two_open_examples": int(((target != 0) & raw[1].legal[:, 0].all(1)).sum()),
        "runs": [],
    }
    for seed in range(1001, 1001 + seeds):
        pair = {"seed": seed}
        for name, schema, (train, test) in (("raw", RAW, raw), ("centered", STATIONS, centered)):
            torch.manual_seed(seed)
            actor = Policy(schema)
            fit(actor, train, steps=steps, batch=64, seed=901)
            pair[name] = evaluate(actor, test)
        report["runs"].append(pair)
        print(
            f"seed={seed} raw={pair['raw']['agreement']:.3%} centered={pair['centered']['agreement']:.3%}",
            flush=True,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--json", type=Path, default=Path("artifacts/scaling.json"))
    args = parser.parse_args()
    if min(args.steps, args.seeds) < 1:
        parser.error("Expected positive steps and seed count")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = study(args.seeds, args.steps)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
