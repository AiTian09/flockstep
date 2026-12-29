"""Measure alternative input precision on the same packed dispatch models."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from edge_marl.format import export_model
from edge_marl.imitation import fit

from examples.compare_rank import DISPATCH, dispatch, make_policy, transform
from examples.precision import assignment_check, variants
from examples.priority import choose, outcomes


def run(library, control, comparison, folder):
    settings = comparison["config"]
    results = {"config": {**settings, "readouts": ["rank"]}, "runs": []}
    expected = {
        r["seed"]: r
        for r in comparison["runs"]
        if r["task"] == DISPATCH.name and r["readout"] == "rank"
    }
    for seed in settings["seeds"]:
        train, _ = dispatch(settings["train_teams"], seed)
        test, ids = dispatch(settings["eval_teams"], seed + 500000)
        torch.manual_seed(seed)
        actor = make_policy(DISPATCH, "rank")
        fit(actor, train, settings["steps"], settings["batch"], seed)
        fp = folder / "dispatch.emrl"
        export_model(actor, fp)
        paths = variants(fp, folder, "dispatch")
        row = {"seed": seed}
        for shifted, name in ((False, "original"), (True, "shifted")):
            data = transform(test, shifted=shifted)
            selected = choose(actor, data)
            ref = ids.gather(1, selected[:, None]).flatten()
            row[name] = assignment_check(library, paths, DISPATCH, data, ids, ref, control)
            row[name]["replicated"] = outcomes(selected, data, ids) == expected[seed][name]
            print(seed, name, {k: v["changed"] for k, v in row[name]["models"].items()}, flush=True)
        results["runs"].append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--control", type=Path, help="Dynamic-input library from a1248ee")
    parser.add_argument(
        "--comparison", type=Path, default=Path("artifacts/compare-rank/results.json")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/rank-precision.json"))
    args = parser.parse_args()
    for src in (args.library, args.control, args.comparison):
        if src and args.out.exists() and args.out.samefile(src):
            parser.error("Output must be separate from the inputs")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    settings = json.loads(args.comparison.read_text(encoding="utf8"))
    with TemporaryDirectory() as tmp:
        report = run(args.library, args.control, settings, Path(tmp))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
