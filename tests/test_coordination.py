"""Independent em_resolve checks. Set EM_LIBRARY to the shared runtime."""

import ctypes as ct
import os
import random
import unittest
from pathlib import Path

from edge_marl import coordination

LIBRARY = os.environ.get("EM_LIBRARY")
U32 = ct.c_uint32
MAX = 2**32 - 1
NAN = float("nan")


class Intent(ct.Structure):
    _fields_ = [
        ("agent_id", U32),
        ("count", U32),
        ("action_ids", ct.POINTER(U32)),
        ("resource_ids", ct.POINTER(U32)),
        ("scores", ct.POINTER(ct.c_float)),
        ("legal", ct.POINTER(ct.c_uint8)),
    ]


class Resolution(ct.Structure):
    _fields_ = [("retries", U32), ("initial_conflicts", U32), ("forced_waits", U32)]


def row(agent, ids=(), scores=(0,), resources=None, legal=None):
    def array(dtype, values):
        return (dtype * len(values))(*values) if values else None

    return Intent(
        agent,
        len(ids),
        array(U32, ids),
        array(U32, resources),
        array(ct.c_float, scores),
        array(ct.c_uint8, legal),
    )


def reference(rows, budget):
    # Python floats promote the input binary32 scores before subtraction.
    choices = {}
    for r in rows:
        resources = r.resource_ids or r.action_ids
        choices[r.agent_id] = [(r.scores[0], 0, 0)] + [
            (r.scores[j + 1], -r.action_ids[j], resources[j])
            for j in range(r.count)
            if not r.legal or r.legal[j]
        ]
    proposals = {a: max(options) for a, options in choices.items()}
    frozen, taken = {}, set()
    for turn in range(budget + 1):
        groups = {}
        for a, (_, _, key) in proposals.items():
            if key:
                groups.setdefault(key, []).append(a)
            else:
                frozen[a] = 0
        if not turn:
            initial = sum(len(group) - 1 for group in groups.values())
        taken.update(groups)
        fallback = {a: max(c for c in choices[a] if c[2] not in taken) for a in proposals}
        for group in groups.values():
            winner = max(group, key=lambda a: (proposals[a][0] - fallback[a][0], -a))
            frozen[winner] = -proposals[winner][1]
        proposals = {a: c for a, c in fallback.items() if a not in frozen}
        if not proposals or turn == budget:
            return [frozen.get(r.agent_id, 0) for r in rows], (turn, initial, len(proposals))


def cases():
    yield [row(0)], 0, ([0], (0, 0, 0))
    rows = [
        row(0, [7, 1, MAX], [1, 4, 4, NAN], [8, 8, 0], [1, 1, 0]),
        row(1, [8], [4, 4]),
        row(MAX, [1], [0, 1], [9]),
        row(2, [MAX], [0, 1]),
        row(3, [2], [-1, NAN], [0], [0]),
    ]
    yield rows, 3, ([1, 0, 1, MAX, 0], (0, 0, 0))
    # Neither an alias of 10 nor the unrelated claim on 20 is a fallback.
    rows = [
        row(9, [901, 902, 903, 904], [0, 10, 9.9, 9.8, 2], [10, 10, 20, 30]),
        row(0, [11, 12], [1, 15, 10], [10, 40]),
        row(4, [7], [-1, 2], [20]),
    ]
    yield rows, 0, ([901, 0, 7], (0, 1, 1))
    yield rows, 3, ([901, 12, 7], (1, 1, 0))
    # Two independent losers both claim resource 3. Recompute their margins.
    rows = [
        row(0, [30], [0, 10], [1]),
        row(1, [10, 11, 12], [0, 10, 9, 8], [1, 3, 4]),
        row(2, [20], [0, 10], [2]),
        row(3, [50, 51], [0, 6, 5], [2, 3]),
    ]
    yield rows, 3, ([30, 12, 20, 51], (2, 2, 0))
    # Float subtraction would round both margins to the same value or infinity.
    for score, wait0, wait1 in [(2**25, 1, 0), (3e38, -2e38, -3e38)]:
        yield [row(0, [1], [wait0, score]), row(1, [1], [wait1, score])], 3, ([0, 1], (1, 1, 0))
    for n, actions in [(5, [70, 20, 99, 11]), (64, list(range(1, 32)))]:
        rows = [row(a, actions, [0, *range(len(actions), 0, -1)]) for a in range(n)]
        for budget in range(4):
            forced = n - 1 - budget
            yield rows, budget, (actions[: budget + 1] + [0] * forced, (budget, n - 1, forced))


class ReferenceTests(unittest.TestCase):
    def test_known_outcomes(self):
        for rows, budget, expected in cases():
            with self.subTest(size=len(rows), budget=budget):
                self.assertEqual(reference(rows, budget), expected)


@unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to the shared runtime")
class CoordinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resolver = coordination.Resolver(LIBRARY)
        cls.resolve = ct.CDLL(str(Path(LIBRARY).resolve())).em_resolve
        cls.resolve.argtypes = [
            ct.POINTER(Intent),
            U32,
            U32,
            ct.POINTER(U32),
            ct.POINTER(Resolution),
        ]
        cls.resolve.restype = ct.c_int

    def check(self, rows, budget, expected, with_stats=True):
        batch = (Intent * len(rows))(*rows)
        out = (U32 * len(rows))()
        stats = Resolution(MAX, MAX, MAX)
        result = self.resolve(
            batch, len(rows), budget, out, ct.byref(stats) if with_stats else None
        )
        self.assertEqual(result, 0)
        self.assertEqual(list(out), expected[0])
        if with_stats:
            self.assertEqual(
                (stats.retries, stats.initial_conflicts, stats.forced_waits), expected[1]
            )

    def test_boundary_cases(self):
        for rows, budget, expected in cases():
            with self.subTest(size=len(rows), budget=budget):
                self.check(rows, budget, expected)
                self.check(rows[::-1], budget, (expected[0][::-1], expected[1]), False)
                intents = [
                    coordination.Intent(
                        r.agent_id,
                        r.action_ids[: r.count] if r.count else [],
                        r.scores[: r.count + 1],
                        r.resource_ids[: r.count] if r.resource_ids else None,
                        r.legal[: r.count] if r.legal else None,
                    )
                    for r in rows
                ]
                self.assertEqual(
                    self.resolver(intents, budget),
                    coordination.Resolution(tuple(expected[0]), *expected[1]),
                )

    def test_binding_rejects_invalid_shapes_and_wrapping(self):
        intent = coordination.Intent
        for r in (
            intent(-1, [], [0]),
            intent(0, [1], [0]),
            intent(0, [MAX + 2], [0, 1]),
            intent(0, [1], [0, 1], []),
            intent(0, [1], [0, 1], [-1]),
            intent(0, [1], [0, 1], legal=[256]),
            intent(0, [1], [0, NAN]),
        ):
            with self.assertRaises(ValueError):
                self.resolver([r])
        with self.assertRaises(ValueError):
            self.resolver([intent(0, [], [0])], MAX + 1)

    def test_random_differential(self):
        rng = random.Random(7931)
        for case in range(128):
            rows = []
            for a in rng.sample(range(100), rng.randint(1, 24)):
                n = rng.randrange(13)
                ids = rng.sample(range(1, 32), n)
                resources = rng.choices(range(1, 8), k=n) if rng.randrange(3) else None
                legal = rng.choices([0, 1, 1], k=n) if rng.randrange(2) else None
                scores = [rng.randint(-3, 3) for _ in range(n + 1)]
                rows.append(row(a, ids, scores, resources, legal))
            for budget in range(4):
                with self.subTest(case=case, budget=budget):
                    actions, stats = reference(rows, budget)
                    self.check(rows, budget, (actions, stats))
                    self.check(rows[::-1], budget, (actions[::-1], stats))

    def test_errors_are_atomic(self):
        good = row(0, [1], [0, 1])
        invalid = [
            row(0),
            row(1, [1, 1], [0, 1, 2], legal=[1, 0]),
            row(1, [0], [0, NAN], legal=[0]),
            row(1, [1], [0, 1], [0]),
            row(1, [1], [0, 1], legal=[2]),
            row(1, scores=[NAN]),
            row(1, [1], [0, float("inf")]),
            row(1, [1], [0, NAN]),
            row(1, list(range(1, 33)), [0] * 33),
            Intent(1, 0, None, None, None, None),
            Intent(1, 1, None, None, (ct.c_float * 2)(0, 1), None),
        ]
        valid = (Intent * 65)(*(row(a) for a in range(65)))
        bad = [((Intent * 2)(good, r), 2, 1, True) for r in invalid]
        bad += [
            (valid, 0, 1, True),
            (valid, 65, 1, True),
            (valid, 1, 4, True),
            (None, 1, 1, True),
            (valid, 1, 1, False),
        ]
        for case, (batch, count, budget, have_output) in enumerate(bad):
            with self.subTest(case=case):
                out = (U32 * 65)(*range(100, 165))
                stats = Resolution(97, 98, 99)
                before = bytes(out), bytes(stats)
                rc = self.resolve(
                    batch, count, budget, out if have_output else None, ct.byref(stats)
                )
                self.assertNotEqual(rc, 0)
                self.assertEqual((bytes(out), bytes(stats)), before)


if __name__ == "__main__":
    unittest.main()
