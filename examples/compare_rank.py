"""Compare set readouts on the same teams, then change units without changing labels."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.imitation import fit
from edge_marl.policy import Policy
from torch import nn

from .precision import assignment_check, variants
from .priority import PRIORITY, choose, outcomes, teams

DISPATCH = Schema(
    "dispatch-v1",
    PRIORITY.own,
    PRIORITY.peer,
    ("wait", "distance", "delay"),
    max_peers=0,
    max_options=9,
)
READOUTS = (
    "base",
    "mean1",
    "mean4",
    "attention",
    "rank",
    "scaled-base",
    "scaled-mean4",
    "scaled-rank",
)


class Attention(Policy):
    """One masked attention head. Its 2,080 extra parameters match the tied layer."""

    def __init__(self, schema):
        super().__init__(schema)
        self.q = nn.Linear(32, 16, bias=False)
        self.k = nn.Linear(32, 16, bias=False)
        self.proj = nn.Linear(32, 32)

    def readout(self, h, encoded, legal):
        context = h[:, None, :].expand(-1, encoded.size(1), -1)
        anchor = self.score(torch.cat([context, encoded], -1))
        u = anchor.tanh()
        dots = self.q(u) @ self.k(u).transpose(1, 2) / 4.0
        weights = dots.masked_fill(~legal[:, None, :], -torch.inf).softmax(-1)
        return self.out((anchor + self.proj(weights @ u)).tanh()).squeeze(-1)


def dispatch(count, seed):
    """Four queue positions, two independent attributes and no precomputed utility."""
    data, ids = teams(count, seed)
    rng = torch.Generator().manual_seed(seed + 600000)
    # The power-of-two grid keeps the unit change exact in FP32.
    raw = torch.randint(65536, (count, 8, 2), generator=rng)
    costs = 13 * raw[..., 0] + 7 * raw[..., 1]
    # The resource ID breaks exact ties in the teacher only.
    key = (costs * 8 + torch.arange(8)).repeat_interleave(4, 0)
    order = ids[:, 1:] - 1
    local = key.gather(1, order).masked_fill(~data.legal[:, 0], torch.iinfo(key.dtype).max)
    role = torch.arange(count * 4) % 4
    labels = local.argsort(1).gather(1, role[:, None]) + 1
    values = raw.repeat_interleave(4, 0).gather(1, order[:, :, None].expand(-1, -1, 2))
    features = torch.nn.functional.pad(values.float() / 32768 - 1, (1, 0))
    return replace(data, options=features[:, None], actions=labels), ids


def transform(data, *, shifted=False, scaled=False):
    """A positive common scale and per-column offsets preserve both task orderings."""
    if not shifted and not scaled:
        return data
    x = data.options[..., 1:]
    if shifted:
        x = x * 0.25 + 0.75
    if scaled:
        mask = data.legal[..., None]
        hi = x.masked_fill(~mask, -torch.inf).amax(2, keepdim=True)
        lo = x.masked_fill(~mask, torch.inf).amin(2, keepdim=True)
        span = (hi - lo).amax(3, keepdim=True)
        x = (x - (hi + lo) * 0.5) * (2 / span.clamp_min(1e-6))
        x = x.masked_fill(~mask, 0)
    return replace(data, options=torch.nn.functional.pad(x, (1, 0)))


def make_policy(schema, mode):
    if mode not in READOUTS:
        raise ValueError("Unknown readout")
    kind = mode.removeprefix("scaled-")
    if kind == "attention":
        return Attention(schema)
    steps = {"mean1": 1, "mean4": 4}.get(kind, 0)
    return Policy(schema, refinement_steps=steps, relative_rank=kind == "rank")


def check_native(folder, library, seed, count):
    """Compare three storage/compute paths on the same held-out assignments."""
    report = {"seed": seed, "runs": []}
    for schema, generate in [(DISPATCH, dispatch), (PRIORITY, teams)]:
        test, ids = generate(count, seed + 500000)
        for mode in ("rank", "scaled-rank"):
            stem = f"{schema.name}-{mode}"
            paths = variants(folder / f"{stem}.emrl", folder, stem)
            model = load_model(paths["fp32"], schema)
            row = {"task": schema.name, "readout": mode}
            for shifted, name in ((False, "original"), (True, "shifted")):
                data = transform(test, shifted=shifted, scaled=mode == "scaled-rank")
                reference = ids.gather(1, choose(model, data)[:, None]).flatten()
                row[name] = assignment_check(library, paths, schema, data, ids, reference)
            report["runs"].append(row)
            print(
                stem,
                "FP32 vs Torch",
                row["original"]["fp32_vs_torch"],
                row["shifted"]["fp32_vs_torch"],
                flush=True,
            )
    (folder / "native.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def run(args):
    path = args.out / "results.json"
    config = {
        "seeds": list(range(45001, 45001 + args.seeds)),
        "steps": args.steps,
        "batch": 128,
        "train_teams": 4096,
        "eval_teams": 2048,
        "readouts": list(READOUTS),
    }
    report = {"config": config, "runs": []}
    if path.exists():
        if not args.resume:
            raise FileExistsError("Choose a new output directory or use --resume")
        report = json.loads(path.read_text(encoding="utf8"))
        if report["config"] != config:
            raise ValueError("Resume requires identical settings")
    done = {(r["task"], r["seed"], r["readout"]) for r in report["runs"]}
    for seed in config["seeds"]:
        for schema, generate in [(DISPATCH, dispatch), (PRIORITY, teams)]:
            train, _ = generate(config["train_teams"], seed)
            test, ids = generate(config["eval_teams"], seed + 500000)
            for mode in READOUTS:
                if (schema.name, seed, mode) in done:
                    continue
                torch.manual_seed(seed)
                model = make_policy(schema, mode)
                scaled = mode.startswith("scaled-")
                fit(model, transform(train, scaled=scaled), args.steps, config["batch"], seed)
                if seed == config["seeds"][0] and mode != "attention":
                    export_model(model, args.out / f"{schema.name}-{mode}.emrl")
                row = {
                    "task": schema.name,
                    "seed": seed,
                    "readout": mode,
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
                for shifted, name in ((False, "original"), (True, "shifted")):
                    observations = transform(test, shifted=shifted, scaled=scaled)
                    row[name] = outcomes(choose(model, observations), test, ids)
                report["runs"].append(row)
                temp = path.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
                )
                temp.replace(path)
                print(
                    len(report["runs"]),
                    seed,
                    schema.name,
                    mode,
                    row["original"]["perfect_team"],
                    row["shifted"]["perfect_team"],
                    flush=True,
                )
    if args.library:
        check_native(args.out, args.library, config["seeds"][0], config["eval_teams"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--out", type=Path, default=Path("artifacts/compare-rank"))
    parser.add_argument("--library", type=Path, help="Compare first-seed FP32 and INT8 exports")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.seeds) <= 0:
        parser.error("Expected positive seeds and updates")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args)
