"""Time paired em_step calls on identical changing warehouse inputs."""

import argparse
import ctypes as ct
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))
from edge_marl.native import Runtime, _Floats, _Result, _Row, _Set

from examples.contracts import WAREHOUSE

PEERS, SEED = 8, 8143
OWN, PEER, OPTION = WAREHOUSE.dimensions
START = OWN + PEERS * PEER


def prepare(runtime, features, options):
    n = len(features)
    ids = (ct.c_uint32 * max(PEERS, options))(*range(1, max(PEERS, options) + 1))
    legal = (ct.c_uint8 * options)(*[1] * options)
    rows, outputs = (_Row * n)(), (_Result * n)()
    for i, x in enumerate(features):
        rows[i] = _Row(
            runtime._agents[i],
            x.ctypes.data_as(_Floats),
            OWN,
            _Set(x[OWN:].ctypes.data_as(_Floats), ids, PEERS, PEER, PEER),
            _Set(x[START:].ctypes.data_as(_Floats), ids, options, OPTION, OPTION),
            legal,
        )
    return (runtime._lib.em_step, runtime._ctx, rows, outputs), np.ctypeslib.as_array(outputs)


def summary(ns):
    us = ns / 1000
    p50, p95, p99 = np.percentile(us, [50, 95, 99], method="inverted_cdf")
    return {"p50_us": p50, "p95_us": p95, "p99_us": p99, "mean_us": us.mean(), "max_us": us.max()}


def max_error(x, y):
    value = np.max(np.abs(np.subtract(x, y, dtype=np.float64)))
    if not np.isfinite(value):
        raise ValueError("Nonfinite native output")
    return value


def measure(runtimes, agents, options, runs, warmup):
    rng = np.random.default_rng(SEED)
    features = np.empty((agents, START + options * OPTION), dtype=np.float32)
    calls, results = zip(*(prepare(rt, features, options) for rt in runtimes))
    ids = [r["id"] for r in results]
    scores = [r["scores"][:, : options + 1] for r in results]
    timings = np.empty((2, runs), dtype=np.int64)
    count = ct.c_uint32(agents)
    mismatches, score_error = 0, 0.0
    for i in range(-warmup, runs):
        rng.random(features.shape, dtype=np.float32, out=features)
        features[:, START::OPTION] = 0  # Only the implicit wait has column zero set.
        now = ct.c_uint64((i + warmup) * WAREHOUSE.period_us)
        for v in ((0, 1), (1, 0))[i & 1]:
            step, ctx, rows, out = calls[v]
            start = perf_counter_ns()
            status = step(ctx, now, rows, count, out)
            elapsed = perf_counter_ns() - start
            runtimes[v]._check(status)
            if i >= 0:
                timings[v, i] = elapsed
        if i >= 0:
            mismatches += int(np.count_nonzero(ids[0] != ids[1]))
            score_error = max(score_error, max_error(*scores))

    states = [np.stack([rt.state(j)[1] for j in range(agents)]) for rt in runtimes]
    return {
        "agents": agents,
        "options": options,
        "before": summary(timings[0]),
        "after": summary(timings[1]),
        "after_faster_fraction": np.mean(timings[1] < timings[0]),
        "decisions": runs * agents,
        "action_mismatches": mismatches,
        "max_score_abs_error": score_error,
        "max_state_abs_error": max_error(*states),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "examples/models/warehouse.emrl")
    parser.add_argument("--runs", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--agents", type=int, nargs="+", default=[1, 20, 50])
    parser.add_argument("--options", type=int, nargs="+", choices=[1, 4, 8, 15], default=[15])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not 1 <= args.runs <= 1_000_000 or not 0 <= args.warmup <= 1_000_000:
        parser.error("Expected 1..1000000 runs and 0..1000000 warmup batches")
    if not all(1 <= n <= 65535 for n in args.agents):
        parser.error("Expected 1..65535 agents")
    cases = []
    try:
        for source in (args.before, args.after, args.model):
            if not source.is_file():
                parser.error(f"Missing input file: {source}")
            if args.json and args.json.exists() and args.json.samefile(source):
                parser.error("JSON destination overlaps an input file")
        for n in args.agents:
            for k in args.options:
                with (
                    Runtime(args.before, args.model, WAREHOUSE, n) as a,
                    Runtime(args.after, args.model, WAREHOUSE, n) as b,
                ):
                    cases.append(measure((a, b), n, k, args.runs, args.warmup))
        report = {
            "before": args.before.name,
            "after": args.after.name,
            "before_sha256": sha256(args.before.read_bytes()).hexdigest(),
            "after_sha256": sha256(args.after.read_bytes()).hexdigest(),
            "model": args.model.name,
            "runs": args.runs,
            "warmup": args.warmup,
            "peers": PEERS,
            "seed": SEED,
            "cases": cases,
        }
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.json:
            args.json.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (OSError, ValueError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
