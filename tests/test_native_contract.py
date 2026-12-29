"""NumPy-only binding checks. Set EM_LIBRARY to the shared runtime."""

import os
import struct
import tempfile
import unittest
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from edge_marl.native import Observation, Runtime

from examples.contracts import WAREHOUSE

LIBRARY = os.environ.get("EM_LIBRARY")
MODEL = Path(__file__).resolve().parents[1] / "examples/models/warehouse.emrl"


@unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to the shared runtime")
class NativeContractTests(unittest.TestCase):
    def setUp(self):
        own, peer, option = WAREHOUSE.dimensions
        self.row = Observation(
            0,
            np.zeros(own),
            np.empty((0, peer)),
            np.empty(0, dtype=int),
            np.zeros((2, option)),
            np.array([2**32 - 1, 1], dtype=np.uint32),
            np.ones(2, dtype=bool),
        )

    def test_reject_inconsistent_schema_even_with_valid_crc(self):
        data = bytearray(MODEL.read_bytes())
        struct.pack_into("<I", data, 40, WAREHOUSE.period_us - 1)
        struct.pack_into("<I", data, 60, zlib.crc32(data[64:], zlib.crc32(data[:60])))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong-clock.emrl"
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                Runtime(LIBRARY, path, WAREHOUSE, 1).close()

    def test_closed_runtime(self):
        with Runtime(LIBRARY, MODEL, WAREHOUSE, 1) as rt:
            rt.step(0, [self.row])
        rt.close()
        for method, args in (
            (rt.reset, ()),
            (rt.reset, (0,)),
            (rt.state, (0,)),
            (rt.step, (1, [self.row])),
        ):
            with self.subTest(method=method.__name__), self.assertRaises(RuntimeError):
                method(*args)

    def test_rejected_batch_does_not_advance_clock_or_hidden_state(self):
        other = replace(self.row, agent=1)
        invalid = [
            replace(other, option_ids=np.array([2**32 + 2, 1], dtype=np.uint64)),
            replace(other, option_ids=np.array([-1, 1])),
            replace(other, legal=np.array([256, 1])),
            replace(other, own=np.full_like(other.own, np.nan)),
            replace(other, options=np.ones_like(other.options)),
        ]
        with Runtime(LIBRARY, MODEL, WAREHOUSE, 2) as rt:
            rt.step(0, [self.row, other])
            _, initial = rt.state(0)
            for bad in invalid:
                with self.assertRaises(ValueError):
                    rt.step(2, [self.row, bad])
                for agent in (0, 1):
                    timestamp, hidden = rt.state(agent)
                    self.assertEqual(timestamp, 0)
                    np.testing.assert_array_equal(hidden, initial)
            rt.step(1, [self.row, other])

    def test_unsigned_limits_and_independent_resets(self):
        latest = 2**64 - 1
        other = replace(self.row, agent=1)
        with Runtime(LIBRARY, MODEL, WAREHOUSE, 2) as rt:
            for bad in (-1, latest + 1):
                with self.assertRaises(ValueError):
                    rt.step(bad, [self.row])
            rt.step(latest - 1, [self.row, other])
            rt.reset(0)
            self.assertIsNone(rt.state(0)[0])
            self.assertEqual(rt.state(1)[0], latest - 1)
            with self.assertRaises(ValueError):
                rt.step(0, [self.row])
            a, b = rt.step(latest, [self.row, other])
            self.assertEqual((a.flags, b.flags), (1, 0))
            self.assertEqual(rt.state(0)[0], latest)
            self.assertEqual(a.scores[1], a.scores[2])
            self.assertEqual(a.action, int(a.scores[1] > a.scores[0]))
            rt.reset()
            self.assertEqual(rt.step(0, [other])[0].flags, 1)
