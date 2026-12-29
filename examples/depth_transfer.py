"""Test fixed versus sampled training depth on fresh priority teams."""

import argparse
import json
from pathlib import Path

import torch
from edge_marl.format import export_model
from edge_marl.imitation import fit
from edge_marl.policy import Policy

from .priority import PRIORITY, choose, native_ids, outcomes, teams

DEPTHS = (1, 2, 4)


class SampledDepth(Policy):
    """Draw one shared depth per minibatch of one-step examples."""

    def __init__(self, seed):
        super().__init__(PRIORITY, refinement_steps=4)
        self.rng = torch.Generator().manual_seed(seed + 700000)

    def forward(self, *args):
        if self.training:
            draw = torch.randint(len(DEPTHS), (), generator=self.rng)
            self.refinement_steps = DEPTHS[draw.item()]
        return super().forward(*args)


def compare(steps, seeds, out, library):
    results = []
    for seed in range(31001, 31001 + seeds):
        train, _ = teams(4096, seed)
        test, ids = teams(2048, seed + 500000)
        for source in (*DEPTHS, "sampled"):
            torch.manual_seed(seed)
            if source == "sampled":
                actor = SampledDepth(seed)
            else:
                actor = Policy(PRIORITY, refinement_steps=source)
            fit(actor, train, steps, 128, seed)
            for target in DEPTHS:
                # Transfer weights only. The target starts with fresh agent state.
                model = Policy(PRIORITY, refinement_steps=target).eval()
                model.load_state_dict(actor.state_dict())
                selected = choose(model, test)
                scores = outcomes(selected, test, ids)
                if seed == 31001 and source == "sampled":
                    path = out / f"sampled-r{target}.emrl"
                    export_model(model, path)
                    if library:
                        native = native_ids(library, path, test, ids)
                        ref = ids.gather(1, selected[:, None]).flatten()
                        scores["native_id_changes"] = int((native != ref).sum())
                row = {"seed": seed, "train": source, "test": target, **scores}
                results.append(row)
                print(json.dumps(row), flush=True)
    return {"steps": steps, "train_teams": 4096, "eval_teams": 2048, "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("artifacts/depth-transfer"))
    parser.add_argument("--library", type=Path, help="Check first-seed sampled models in C")
    args = parser.parse_args()
    if min(args.steps, args.seeds) <= 0:
        parser.error("Expected positive seeds and updates")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = compare(args.steps, args.seeds, args.out, args.library)
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
