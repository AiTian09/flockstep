"""Measure whether relative ordering and an absolute value head help with abstention."""

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.imitation import fit
from edge_marl.policy import Policy, relative_ranks

from .compare_rank import DISPATCH, dispatch
from .precision import assignment_check, variants
from .priority import assignment_scores, choose, outcomes

BUDGET = Schema(
    "budget-v1",
    (*DISPATCH.own, "limit"),
    DISPATCH.peer,
    DISPATCH.option,
    max_peers=0,
    max_options=9,
)
MODES = (
    "base",
    "rank",
    "four",
    "rank_x3",
    "four_x3",
    "absolute_only",
    "relative_only",
    "unscaled",
    "default_init",
    "rank_value",
)


def cost(options):
    return options[:, 0, :, 1:] @ options.new_tensor([13.0, 7.0]) / 20.0


def offers(count, seed, expensive=False):
    data, ids = dispatch(count, seed)
    g = torch.Generator().manual_seed(seed + 1800000)
    limit = (
        torch.randint(-4800, 4801, (count, 1), generator=g).repeat_interleave(4, 0).float() / 8192
    )
    options = data.options
    if expensive:
        options = options.clone()
        options[..., 1:] = 0.625 * options[..., 1:] + 0.375
    # A positive affine change keeps the ordering. Recompute affordability.
    accept = cost(options).gather(1, data.actions - 1) <= limit
    own = torch.cat([data.own, limit[:, :, None]], dim=-1)
    return replace(data, own=own, options=options, actions=data.actions * accept), ids


class Control(Policy):
    """Training-only controls for the two representations and wait scale."""

    def __init__(self, mode):
        super().__init__(BUDGET, rank_value=True)
        self.mode = mode

    def readout(self, h, encoded, legal):
        if self.mode == "unscaled":
            scores = super().readout(h, encoded, legal)
            return torch.cat([scores[:, :1] / 4, scores[:, 1:]], 1)
        x = encoded
        if self.mode == "relative_only":
            x = relative_ranks(encoded, legal, self.schema.max_options)
        return self.rank_and_wait(h, x, x, legal)


def make(mode):
    if mode not in MODES:
        raise ValueError("Unknown control")
    if mode.endswith("_only") or mode == "unscaled":
        return Control(mode)
    if mode == "default_init":
        with torch.random.fork_rng(devices=[]):
            score = Policy(BUDGET).score
        actor = Policy(BUDGET, rank_value=True)
        actor.score = score
        return actor
    actor = Policy(
        BUDGET,
        relative_rank=mode in ("rank", "rank_x3"),
        refinement_steps=4 if mode in ("four", "four_x3") else 0,
        rank_value=mode == "rank_value",
    )
    if mode.endswith("_x3"):
        with torch.no_grad():
            actor.score.weight[:, actor.hidden_size :].mul_(3)
    return actor


def metrics(pred, data, ids):
    report = outcomes(pred, data, ids)
    take = data.actions[:, 0] != 0
    assigned = take.view(-1, 4).sum(1)
    correct = (pred == data.actions[:, 0]).view(-1, 4).all(1)
    costs = cost(data.options)
    too_much = costs.gather(1, (pred - 1).clamp_min(0)[:, None])[:, 0] > data.own[:, 0, -1]
    # Keep denominators so that fractions can be aggregated across different mixes.
    report.update(
        should_wait=int((~take).sum()),
        false_accept=int((~take & (pred != 0)).sum()),
        false_wait=int((take & (pred == 0)).sum()),
        over_limit=int(((pred != 0) & too_much).sum()),
        correct_orders=int((take & (pred == data.actions[:, 0])).sum()),
        teams_by_jobs=torch.bincount(assigned, minlength=5).tolist(),
        perfect_by_jobs=torch.bincount(assigned[correct], minlength=5).tolist(),
    )
    return report


def margin_check(actor, seed, count):
    """On separate teams, check a host that requires a larger lead over wait."""
    for key in ("original", "expensive"):
        data, ids = offers(count, seed + 735000, key == "expensive")
        scores = assignment_scores(actor, data)
        for odds in (1, 2):
            # The highest real logit is zero for this head.
            picks = scores.argmax(1).masked_fill(scores[:, 0] >= -math.log(odds), 0)
            report = metrics(picks, data, ids)
            yield {
                "seed": seed,
                "test": key,
                "odds": odds,
                **{k: v for k, v in report.items() if not isinstance(v, list)},
            }


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "results.json"
    cfg = {
        "seeds": list(range(args.seed, args.seed + args.seeds)),
        "train_teams": 4096,
        "test_teams": 2048,
        "steps": args.steps,
        "batch": 128,
        "readouts": list(MODES),
    }
    results = {"config": cfg, "runs": []}
    if path.exists():
        if not args.resume:
            raise FileExistsError("Use --resume or another output directory")
        results = json.loads(path.read_text(encoding="utf8"))
        if results["config"] != cfg:
            raise ValueError("Use the same settings to resume")
    done = {(r["seed"], r["mode"]) for r in results["runs"]}
    native, margins = [], []
    for seed in cfg["seeds"]:
        train, _ = offers(cfg["train_teams"], seed)
        tests = {
            key: offers(cfg["test_teams"], seed + 500000, key == "expensive")
            for key in ("original", "expensive")
        }
        for mode in MODES:
            if (seed, mode) in done:
                continue
            torch.manual_seed(seed)
            actor = make(mode)
            loss = fit(actor, train, args.steps, cfg["batch"], seed)
            if mode == "rank_value":
                export_model(actor, args.out / f"budget-{seed}.emrl")
            row = {
                "mode": mode,
                "seed": seed,
                "parameters": sum(p.numel() for p in actor.parameters()),
                "final_ce": loss,
            }
            for key, (test, ids) in tests.items():
                row[key] = metrics(choose(actor, test), test, ids)
            results["runs"].append(row)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
            tmp.replace(path)
            print(seed, mode, *(row[k]["perfect_team"] for k in tests), flush=True)
        fp = args.out / f"budget-{seed}.emrl"
        actor = load_model(fp, BUDGET)
        margins.extend(margin_check(actor, seed, cfg["test_teams"]))
        if args.library:
            paths = variants(fp, args.out, fp.stem)
            for key, (test, ids) in tests.items():
                ref = ids.gather(1, choose(actor, test)[:, None]).flatten()
                check = assignment_check(args.library, paths, BUDGET, test, ids, ref)
                native.append({"seed": seed, "suite": key, **check})
    with (args.out / "margin.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, list(margins[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(margins)
    if native:
        (args.out / "native.json").write_text(
            json.dumps(native, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=56101)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--library", type=Path, help="Check C FP32 and INT8 decisions")
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--out", type=Path, default=Path("artifacts/rank-value"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if min(args.seeds, args.steps) <= 0 or args.seed < 0:
        p.error("Expected a nonnegative seed and positive counts")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args)


if __name__ == "__main__":
    main()
