import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from edge_marl.format import export_model, load_model
from edge_marl.native import Runtime

from examples.compare import ACTORS, SCHEDULES, initialize, schedule
from examples.evaluate import reference_actions, rollout
from examples.worlds import WORLDS, Patrol, Warehouse


def setUpModule():
    torch.set_num_threads(1)


class ComparisonTests(unittest.TestCase):
    def test_backbones_share_data_frontend_and_parameter_budget(self):
        for world in WORLDS.values():
            base = initialize(world.schema, "cfc", 51)
            count = sum(p.numel() for p in base.parameters())
            for name in ACTORS:
                other = initialize(world.schema, name, 51)
                size = sum(p.numel() for p in other.parameters())
                self.assertLess(abs(size / count - 1), 0.001)
                for layer in ("own", "peer", "option", "score", "out"):
                    for a, b in zip(
                        getattr(base, layer).parameters(), getattr(other, layer).parameters()
                    ):
                        self.assertTrue(torch.equal(a, b))
                if name != "cfc":
                    with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                        export_model(other, Path(tmp) / "wrong.emrl")

    def test_fixed_clock_and_feed_forward_controls(self):
        z, h = torch.randn(3, 82), torch.randn(3, 128)
        dt = torch.tensor([[0.5], [1.0], [2.0]])
        fixed = initialize(Warehouse.schema, "fixed", 1)
        cfc = initialize(Warehouse.schema, "cfc", 1)
        mlp = initialize(Warehouse.schema, "mlp", 1)
        self.assertTrue(
            torch.equal(fixed.recurrent(z, h, dt), cfc.recurrent(z, h, torch.ones_like(dt)))
        )
        self.assertFalse(torch.equal(fixed.recurrent(z, h, dt), cfc.recurrent(z, h, dt)))
        self.assertTrue(
            torch.equal(mlp.recurrent(z, h, dt), mlp.recurrent(z, torch.zeros_like(h), dt))
        )

    def test_elapsed_and_gap_reset(self):
        sim = Patrol(1, 2, 13, horizon=22)
        active = np.zeros((22, 2), bool)
        active[[0, 2, 18, 21], 0] = True
        active[[1, 18], 1] = True
        sim.set_schedule(active)
        events = []

        def remember(own, peers, visible, options, legal, hidden, dt):
            events.append((hidden[:, 0].tolist(), dt[:, 0].tolist()))
            return hidden.new_zeros(len(own), 9), hidden + 1

        memory = torch.zeros(1, 2, 128)
        for _ in range(sim.horizon):
            frame = sim.observe()
            sim.advance(reference_actions(sim, frame, remember, memory), frame)
        self.assertEqual(
            events, [([0], [1]), ([0], [1]), ([1], [1]), ([2, 0], [8, 1]), ([3], [1.5])]
        )
        with self.assertRaises(ValueError):
            sim.set_schedule(active)

    @unittest.skipUnless(os.getenv("EM_LIBRARY"), "Set EM_LIBRARY to compare schedules")
    def test_shared_library_on_all_schedules(self):
        for name, scenario in WORLDS.items():
            path = Path(__file__).resolve().parents[1] / "examples" / "models" / f"{name}.emrl"
            actor = load_model(path, scenario.schema)
            with Runtime(os.environ["EM_LIBRARY"], path, scenario.schema, 4) as runtime:
                for mode in SCHEDULES:
                    with self.subTest(scenario=name, schedule=mode):
                        sim = scenario(1, 4, 4522)
                        schedule(sim, mode, 42)
                        metrics = rollout(sim, "policy", runtime, actor)
                        self.assertEqual(metrics["decisions"], int((sim.elapsed >= 0).sum()))


if __name__ == "__main__":
    unittest.main()
