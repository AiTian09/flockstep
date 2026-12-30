"""Cross-language test on actual asynchronous trajectories, including B=H."""

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy


def compare(real, expected):
    np.testing.assert_allclose(real, expected, rtol=1e-4, atol=1e-5)
    return float(np.max(np.abs(real - expected)))


@torch.no_grad()
def audit(library, path, schema, steps=52):
    ref = load_model(path, schema)
    rng = np.random.default_rng(1823)
    total = changed = near = 0
    score_err = state_err = 0.0
    for b in (127, 128, 129):
        periods = np.array([1, 2, 4])[np.arange(b) % 3]
        hidden = torch.zeros(b, 128)
        previous = np.full(b, -1, dtype=np.int64)
        p = min(schema.max_peers, 4)
        k = min(schema.max_options - 1, 7)
        d, e, f = schema.dimensions
        with Runtime(library, path, schema, b) as runtime:
            for tick in range(steps):
                now = tick * 25000 + (500000 if tick >= 33 else 0)
                idx = rng.permutation(np.flatnonzero(tick % periods == 0))
                n = len(idx)
                own = rng.normal(0, 0.3, (n, d)).astype("f")
                peers = rng.normal(0, 0.3, (n, p, e)).astype("f")
                options = rng.normal(0, 0.3, (n, k, f)).astype("f")
                options[..., 0] = 0
                peer_mask = rng.random((n, p)) > 0.25
                valid = rng.random((n, k)) > 0.32
                valid[0] = False
                options[~valid] = np.nan
                rows = [
                    Observation(
                        int(key),
                        own[j],
                        peers[j, peer_mask[j]],
                        np.flatnonzero(peer_mask[j]) + 1,
                        options[j],
                        np.arange(1, k + 1),
                        valid[j],
                    )
                    for j, key in enumerate(idx)
                ]
                results = runtime.step(now, rows)
                delta = now - previous[idx]
                first = previous[idx] < 0
                gap = (delta > schema.reset_us) & ~first
                flags = first.astype(int) + 2 * gap
                dt = np.where(flags, 1, delta / schema.period_us).astype("f")[:, None]
                hidden[idx[flags != 0]] = 0
                scores, state = ref(
                    *map(torch.from_numpy, (own, peers, peer_mask, options, valid)),
                    hidden[idx],
                    torch.from_numpy(dt),
                )
                hidden[idx] = state
                previous[idx] = now
                actual_states = [runtime.state(int(i)) for i in idx]
                np.testing.assert_array_equal([t for t, _ in actual_states], np.full(n, now))
                np.testing.assert_array_equal([r.flags for r in results], flags)
                state_err = max(
                    state_err, compare(np.stack([s for _, s in actual_states]), state.numpy())
                )
                ref_scores = scores.numpy()
                actual = np.stack([r.scores for r in results])
                score_err = max(score_err, compare(actual, ref_scores))
                chosen = np.array([r.action for r in results])
                expected = ref_scores.argmax(axis=1)
                legal = np.column_stack((np.ones(n, dtype=bool), valid))
                if not legal[np.arange(n), chosen].all():
                    raise AssertionError("Selected masked option")
                unequal = chosen != expected
                if unequal.any():
                    pairs = ref_scores[unequal]
                    best = pairs.max(axis=1)
                    picked = pairs[np.arange(len(pairs)), chosen[unequal]]
                    ambiguous = best - picked <= 2e-5 + 1e-4 * (np.abs(best) + np.abs(picked))
                    near += int(ambiguous.sum())
                    if not ambiguous.all():
                        raise AssertionError("Action mismatch outside the error envelope")
                changed += int(unequal.sum())
                total += n
    return {
        "rows": total,
        "action_changes": changed,
        "near_ties": near,
        "max_score_error": score_err,
        "max_state_error": state_err,
    }


def check_rollback(library, path, schema):
    def rejected(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Invalid input accepted")

    rejected(lambda: Runtime(library, path, replace(schema, name="other"), 2))
    with Runtime(library, path, schema, 2) as rt:
        d, p, k = schema.dimensions
        r = Observation(
            0,
            np.zeros(d),
            np.zeros((0, p)),
            np.array([], dtype=int),
            np.zeros((2, k)),
            np.array([7, 2]),
            np.ones(2, bool),
        )
        other = replace(r, agent=1)
        initial = rt.step(0, [r, other])
        if initial[0].action == 7:
            raise AssertionError("Tie must use smallest ID")
        s0 = rt.state(0)
        rejected(lambda: rt.step(1, [r, replace(other, own=np.full(d, np.nan))]))
        rejected(lambda: rt.step(1, [r, r]))
        rejected(lambda: rt.step(1, [r, replace(other, option_ids=np.array([7, 7]))]))
        np.testing.assert_array_equal(rt.state(0)[1], s0[1])
        if rt.state(0)[0] != 0:
            raise AssertionError("Failed batch moved clock")
        rt.step(1, [r])
        rejected(lambda: rt.step(0, [other]))
        rejected(lambda: rt.step(1, [r]))
        rt.step(1, [other])
        np.testing.assert_array_equal(rt.state(0)[1], rt.state(1)[1])
        rt.reset()
        if rt.state(1)[0] is not None:
            raise AssertionError("Reset clock retained")
        rt.step(0, [r])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--steps", type=int, default=52)
    args = parser.parse_args()
    torch.set_num_threads(1)
    schema = Schema(
        "parity-v1",
        tuple(map(str, range(24))),
        tuple(map(str, range(12))),
        ("wait", *map(str, range(15))),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.emrl"
        for use_value in (False, True):
            torch.manual_seed(728)
            export_model(Policy(schema, rank_value=use_value), path)
            check_rollback(args.library, path, schema)
            print({"rank_value": use_value, **audit(args.library, path, schema, args.steps)})


if __name__ == "__main__":
    main()
