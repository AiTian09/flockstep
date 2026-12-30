"""Train two preferences on identical dispatch teams and pack the second task."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from edge_marl.format import export_model, load_model
from edge_marl.native import Runtime
from edge_marl.policy import Policy, task_policies
from edge_marl.quantization import pack_head, quantize
from torch import nn
from torch.nn import functional as F

from .compare_rank import DISPATCH, dispatch
from .priority import choose, outcomes, runtime_ids

TASKS = {"distance": (13, 7), "delay": (7, 13)}
SCHEMA = replace(DISPATCH, name="dispatch-preferences-v1", own=DISPATCH.own + tuple(TASKS))
MODES = ("heads", "compact", "shared", "residual", "independent")


def preferences(count, seed):
    data, ids = dispatch(count, seed)
    raw = ((data.options[:, 0, :, 1:] + 1) * 32768).long()
    role = torch.arange(count * 4) % 4
    pairs = []
    for task, (distance, delay) in enumerate(TASKS.values()):
        cost = raw[..., 0] * distance + raw[..., 1] * delay
        key = (cost * 8 + ids[:, 1:] - 1).masked_fill(
            ~data.legal[:, 0], torch.iinfo(torch.long).max
        )
        labels = key.argsort(1).gather(1, role[:, None]) + 1
        task_id = torch.eye(len(TASKS))[task].expand(len(role), 1, -1)
        pairs.append(replace(data, own=torch.cat([data.own, task_id], -1), actions=labels))
    return pairs, ids


class Residual(nn.Module):
    """Shared training controls with 162 or 1,056 extra parameters."""

    def __init__(self, projection, compact):
        super().__init__()
        self.projection = projection
        if compact:
            self.extra = nn.Sequential(nn.Linear(32, 2), nn.Tanh(), nn.Linear(2, 32))
        else:
            self.extra = nn.Sequential(nn.Tanh(), nn.Linear(32, 32))
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def forward(self, pair):
        x = self.projection(pair)
        return x + self.extra(x)


def build(base, mode):
    if mode == "heads":
        return task_policies(base, len(TASKS))
    if mode == "independent":
        return nn.ModuleList(deepcopy(base) for _ in TASKS)
    common = deepcopy(base)
    if mode in ("compact", "residual"):
        common.score = Residual(common.score, mode == "compact")
    return nn.ModuleList([common] * len(TASKS))


def loss(model, data, rows):
    own, peers, visible, options, legal, dt, labels = data.batch(rows)
    state = own.new_zeros(len(rows), model.hidden_size)
    scores, _ = model(
        own[:, 0], peers[:, 0], visible[:, 0], options[:, 0], legal[:, 0], state, dt[:, 0]
    )
    return F.cross_entropy(scores, labels[:, 0])


def train(models, data, batches, independent):
    opt = torch.optim.AdamW(models.parameters(), lr=0.003, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(batches), eta_min=0.0003)
    for rows in batches:
        opt.zero_grad(set_to_none=True)
        losses = torch.stack([loss(m, d, rows) for m, d in zip(models, data)])
        (losses.sum() if independent else losses.mean()).backward()
        for group in models if independent else [models]:
            nn.utils.clip_grad_norm_(group.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    models.eval()


def deploy(folder, models, test, ids, library):
    report = {}
    for name, model, data in zip(TASKS, models, test):
        export_model(model, folder / f"{name}.emrl")
        loaded = load_model(folder / f"{name}.emrl", SCHEMA)
        torch.testing.assert_close(choose(loaded, data), choose(model, data))
        quantize(folder / f"{name}.emrl", folder / f"{name}.emq8")
    for ext in ("emrl", "emq8"):
        base, task = (folder / f"{name}.{ext}" for name in TASKS)
        head = folder / f"delay-{ext}.emh"
        pack_head(base, task, head)
        r = report[ext] = {"base": base.stat().st_size, "head": head.stat().st_size}
        if not library:
            continue
        with Runtime(library, base, SCHEMA, 512) as root, root.with_head(head, 512) as child:
            r["base_memory"], r["head_memory"] = root.model_bytes, child.model_bytes
            for name, runtime, model, data in zip(TASKS, (root, child), models, test):
                predicted = runtime_ids(runtime, data, ids)
                ref = ids.gather(1, choose(model, data)[:, None]).flatten()
                r[name] = {"decisions": len(ids), "changed_vs_torch": int((predicted != ref).sum())}
                if runtime is child:
                    with Runtime(library, task, SCHEMA, 512) as full:
                        reference = runtime_ids(full, data, ids)
                    torch.testing.assert_close(predicted, reference, rtol=0, atol=0)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--library", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts/heads"))
    args = p.parse_args()
    if min(args.seeds, args.steps) <= 0:
        p.error("Expected positive counts")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = {"steps": args.steps, "train_teams": 4096, "test_teams": 2048, "runs": []}
    for seed in range(63301, 63301 + args.seeds):
        folder = args.out / str(seed)
        folder.mkdir(parents=True, exist_ok=False)
        data, _ = preferences(4096, seed)
        test, ids = preferences(2048, seed + 500000)
        batches = torch.randint(
            4 * 4096, (args.steps, 128), generator=torch.Generator().manual_seed(seed)
        )
        torch.manual_seed(seed)
        base = Policy(SCHEMA, relative_rank=True)
        for mode in MODES:
            models = build(base, mode)
            train(models, data, batches, mode == "independent")
            tasks = {
                name: outcomes(choose(m, d), d, ids) for name, m, d in zip(TASKS, models, test)
            }
            params = sum(p.numel() for p in models.parameters())
            row = {"seed": seed, "mode": mode, "parameters": params, "tasks": tasks}
            if mode == "heads":
                # Reloading exported weights constructs temporary policies. Keep
                # those random initializations out of the following control.
                with torch.random.fork_rng(devices=[]):
                    row["files"] = deploy(folder, models, test, ids, args.library)
            results["runs"].append(row)
            print(seed, mode, *(a["perfect_team"] for a in tasks.values()), flush=True)
        (args.out / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
