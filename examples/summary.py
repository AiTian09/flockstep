"""Summarize a complete matched comparison without pooling ticks as samples."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

MODELS = ("mlp", "gru", "fixed", "cfc")
DEPTHS = {"cfc": 0, "r1": 1, "r2": 2, "r4": 4}
RANK_MODELS = ("cfc", "rank")
CLOCKS = ("mixed", "fixed50", "jitter", "missed", "pause")
TASKS = {
    "warehouse": ("deliveries", "conflict_rate", "expired"),
    "patrol": ("coverage", "revisit_rate"),
}


def paired_table(report):
    seeds = report["config"]["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    options = report["config"]
    if "refinement_steps" in options and options["refinement_steps"] != DEPTHS:
        raise ValueError("Unrecognized refinement depths")
    models = DEPTHS if "refinement_steps" in options else MODELS
    if options.get("relative_rank"):
        models = RANK_MODELS
    expected = {(task, kind, seed) for task in TASKS for kind in models for seed in seeds}
    runs = {(r["scenario"], r["model"], r["seed"]): r for r in report["runs"]}
    if set(runs) != expected or len(runs) != len(report["runs"]):
        raise ValueError("Comparison is incomplete or contains duplicate runs")
    for task, metrics in TASKS.items():
        counts = {k: runs[task, k, seeds[0]]["parameters"] for k in models}
        for k in models:
            if counts[k] <= 0 or any(runs[task, k, s]["parameters"] != counts[k] for s in seeds):
                raise ValueError("Inconsistent parameter counts")
        if "refinement_steps" in options:
            if any(counts[k] != counts["cfc"] + 2080 for k in ("r1", "r2", "r4")):
                raise ValueError("Refinement weights must be shared across rounds")
        elif max(counts.values()) / min(counts.values()) > 1.001:
            raise ValueError("Unmatched parameter budgets")
        for clock in CLOCKS:
            rows = {k: [runs[task, k, s]["metrics"][clock] for s in seeds] for k in models}
            for group in zip(*rows.values()):
                if len({r["decisions"] for r in group}) != 1:
                    raise ValueError("Controllers received different decision schedules")
            for metric in metrics:
                series = {k: [float(r[metric]) for r in group] for k, group in rows.items()}
                if not all(math.isfinite(v) for values in series.values() for v in values):
                    raise ValueError("Nonfinite metric")
                yield task, clock, metric, series


def delta(a, b):
    differences = [x - y for x, y in zip(a, b, strict=True)]
    value = mean(differences)
    # Student t, two-sided 95%, df=4. Show raw means for other sample sizes.
    if len(differences) != 5:
        return f"{value:+.4f}"
    radius = 2.776445105 * stdev(differences) / math.sqrt(5)
    return f"{value:+.4f} [{value - radius:+.4f}, {value + radius:+.4f}]"


def markdown(report):
    depth = "refinement_steps" in report["config"]
    models = DEPTHS if depth else MODELS
    if depth:
        names = ["K=0", "K=1", "K=2", "K=4"]
        comparisons = {"1 - 0": ("r1", "cfc"), "2 - 1": ("r2", "r1"), "4 - 1": ("r4", "r1")}
    elif report["config"].get("relative_rank"):
        models = RANK_MODELS
        names = ["CfC", "Rank"]
        comparisons = {"Rank minus CfC": ("rank", "cfc")}
    else:
        names = ["MLP", "GRU", "Fixed CfC", "CfC"]
        comparisons = {"CfC minus fixed": ("cfc", "fixed")}
    lines = [
        "| Task | Clock | Metric | " + " | ".join([*names, *comparisons]) + " |",
        "|---|---|---|" + "---:|" * (len(names) + len(comparisons)),
    ]
    for task, clock, metric, series in paired_table(report):
        columns = [task, clock, metric] + [f"{mean(series[k]):.4f}" for k in models]
        columns.extend(delta(series[a], series[b]) for a, b in comparisons.values())
        lines.append("| " + " | ".join(columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=Path, nargs="?", default=Path("artifacts/comparison/results.json")
    )
    args = parser.parse_args()
    print(markdown(json.loads(args.file.read_text(encoding="utf8"))))
