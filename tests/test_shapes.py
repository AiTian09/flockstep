"""Exercise contracts outside both example worlds."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy


@unittest.skipUnless(os.environ.get("EM_LIBRARY"), "Set EM_LIBRARY to check C input widths")
class ShapeTests(unittest.TestCase):
    def test_odd_widths_empty_and_full_sets(self):
        torch.set_num_threads(1)
        torch.manual_seed(815)
        rng = np.random.default_rng(601)
        for own, peer, option, peers, options in (
            (3, 1, 5, 0, 0),
            (7, 13, 9, 2, 5),
            (256, 256, 256, 32, 31),
        ):
            with self.subTest(own=own), tempfile.TemporaryDirectory() as folder:
                schema = Schema(
                    "custom-v1",
                    tuple(map(str, range(own))),
                    tuple(map(str, range(peer))),
                    ("wait", *map(str, range(1, option))),
                    max_peers=peers,
                    max_options=options + 1,
                    period_us=33333,
                    reset_us=99999,
                )
                net = Policy(schema).eval()
                path = Path(folder) / "test.emrl"
                export_model(net, path)
                x, p, a = (
                    rng.random(shape, dtype=np.float32)
                    for shape in [(own,), (peers, peer), (options, option)]
                )
                a[:, 0] = 0
                legal = np.arange(options) % 3 != 1
                pkeys = np.arange(1, peers + 1)
                keys = np.arange(1, options + 1) * 7
                row = Observation(0, x, p, pkeys, a, keys, legal)
                # Same metadata and values, with both sets in reverse order and
                # non-contiguous views. IDs must stay attached to their scores.
                rev = Observation(1, x, p[::-1], pkeys[::-1], a[::-1], keys[::-1], legal[::-1])
                with Runtime(os.environ["EM_LIBRARY"], path, schema, 2) as rt, torch.no_grad():
                    h = torch.zeros(1, 128)
                    for t, delta in ((0, 1), (33333, 1), (55555, 2 / 3), (155555, 1)):
                        if t == 155555:
                            h.zero_()
                        result, other = rt.step(t, [row, rev])
                        y, h = net(
                            torch.from_numpy(x[None]),
                            torch.from_numpy(p[None]),
                            torch.ones((1, peers), dtype=torch.bool),
                            torch.from_numpy(a[None]),
                            torch.from_numpy(legal[None]),
                            h,
                            torch.tensor([[delta]], dtype=torch.float32),
                        )
                        np.testing.assert_allclose(
                            result.scores, y[0].numpy(), rtol=1e-4, atol=1e-5
                        )
                        np.testing.assert_allclose(
                            rt.state(0)[1], h[0].numpy(), rtol=1e-4, atol=1e-5
                        )
                        self.assertEqual(result.action, other.action)
                        np.testing.assert_array_equal(result.scores[1:], other.scores[1:][::-1])
                        np.testing.assert_array_equal(rt.state(0)[1], rt.state(1)[1])


if __name__ == "__main__":
    unittest.main()
