import unittest
from functools import partial
from unittest.mock import Mock

import numpy as np
import torch
from edge_marl.native import Decision

from examples.evaluate import rollout
from examples.train import demonstrations
from examples.wait_study import Bidding
from examples.worlds import Patrol, Warehouse


def setUpModule():
    torch.set_num_threads(1)


class WorldTests(unittest.TestCase):
    def test_deadline_exception_only_overrides_voluntary_waits(self):
        from examples.contracts import WAREHOUSE

        policy = Mock(hidden_size=128)
        state = torch.zeros(4, 128)
        # Wait is preferred on rows 0, 1 and 3. Row 2 already has a bid.
        scores = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [3.0, 2.0, 1.0]])
        policy.side_effect = lambda *args: (scores.clone(), state)
        options = torch.ones(4, 2, 16)
        options[[0, 2, 3], 1, WAREHOUSE.option.index("deadline_left")] = 1 / 24
        legal = torch.ones(4, 2, dtype=torch.bool)
        legal[3] = False
        scores[3, 1:] = -torch.inf
        for mode, expected in (
            ("force_bid", [1, 1, 1, 0]),
            ("wait", [0, 0, 1, 0]),
            ("last_tick", [2, 0, 1, 0]),
        ):
            y, h = Bidding(policy, mode)(None, None, None, options, legal, state, None)
            self.assertIs(h, state)
            self.assertEqual(y.argmax(1).tolist(), expected)

    def test_seed_replays_and_paired_events(self):
        for scenario, events in (
            (Warehouse, ("birth", "jobs", "priority", "visible")),
            (Patrol, ("interest",)),
        ):
            for n in range(1, 5):
                with self.subTest(scenario=scenario, agents=n):
                    make = partial(scenario, 2, n, 19000 + n, horizon=25)
                    first, replay, baseline = make(), make(), make()
                    result = rollout(first, "expert")
                    self.assertEqual(result, rollout(replay, "expert"))
                    np.testing.assert_array_equal(first.xy, replay.xy)
                    self.assertEqual(result["decisions"], 2 * sum([25, 13, 7, 13][:n]))
                    rollout(baseline, "greedy")
                    for event in events:
                        np.testing.assert_array_equal(
                            getattr(first, event), getattr(baseline, event)
                        )

    def test_first_and_subsequent_clocks(self):
        world = Patrol(1, 4, 42, horizon=5)
        clocks, states = [], []

        def wait(*inputs):
            state, dt = inputs[-2:]
            clocks.append(dt.flatten().tolist())
            states.append(state.flatten().tolist())
            return state, state + 1  # Only one score, for action zero.

        def step(now_us, rows):
            self.assertEqual(now_us, world.t * 25000)
            self.assertEqual([row.agent for row in rows], world.due().tolist())
            return [Decision(0, 0, np.zeros(1)) for _ in rows]

        native = Mock()
        native.step.side_effect = step
        rollout(world, "policy", native=native, actor=Mock(hidden_size=1, side_effect=wait))
        self.assertEqual(clocks, [[1] * 4, [0.5], [0.5, 1, 1], [0.5], [0.5, 1, 2, 1]])
        self.assertEqual(states, [[0] * 4, [1], [2, 1, 1], [3], [4, 2, 1, 2]])

    def test_training_windows(self):
        data = demonstrations(partial(Patrol, horizon=20), 1, seed=3)
        self.assertEqual(data.actions.shape, (26, 5))
        self.assertTrue((data.dt[:, 0] == 1).all())
        self.assertTrue((data.dt[:, 1:] == data.dt[:, 1:2]).all())
        self.assertEqual(set(data.dt[:, 1, 0].tolist()), {0.5, 1.0, 2.0})
        self.assertFalse(data.visible[:4].any())  # Solo trajectory, three padded peer slots.
        self.assertTrue(data.legal.gather(2, (data.actions - 1).unsqueeze(-1)).all())
        # Seed 3 mixes a greedy move into the first step. The label stays expert.
        solo = Patrol(1, 1, 4, horizon=20)
        frame = solo.observe()
        self.assertNotEqual(frame.greedy.item(), frame.expert.item())
        self.assertEqual(data.actions[0, 0].item(), frame.expert.item())
        solo.advance(frame.greedy, frame)
        np.testing.assert_array_equal(data.own[0, 1], solo.observe().own[0, 0])

    def test_warehouse_visibility_and_wait(self):
        world = Warehouse(1, 2, 42)
        world.xy[0] = [[0, 0], [1, 1]]
        world.jobs[0, 0] = 0
        world.open[:, 1:] = False
        world.visible.fill(True)
        np.testing.assert_array_equal(world.observe().expert, [[1, 0]])
        world.visible.fill(False)
        np.testing.assert_array_equal(world.observe().expert, [[1, 1]])
        world.open.fill(False)
        frame = world.observe()
        self.assertFalse(frame.legal.any())
        self.assertFalse(frame.expert.any() or frame.greedy.any())

    def test_last_tick_claims_and_arbitration(self):
        world = Warehouse(3, 2, 42)
        world.open.fill(False)
        world.open[:, 0] = True
        world.open[0, 1] = True
        world.birth.fill(-23)
        world.jobs[:, 0] = 0
        world.xy.fill(0)
        world.xy[0, 0] = 1
        frame = world.observe()
        world.advance(np.array([[1, 1], [1, 1], [1, 0]]), frame)
        # Nearest bidder wins, then the lowest agent index on a tie.
        np.testing.assert_array_equal(world.lost, [[1, 0], [0, 1], [0, 0]])
        self.assertTrue(world.open.all())
        self.assertEqual(
            world.metrics(), {"deliveries": 1, "expired": 1 / 3, "conflict_rate": 2 / 5}
        )

    def test_patrol_masks_and_simultaneous_arrivals(self):
        world = Patrol(1, 2, 42)
        world.xy[0] = [[0, 0], [0, 2]]
        world.visited.fill(False)
        world.mark()
        frame = world.observe()
        with self.assertRaises(ValueError):
            world.advance(np.array([[1, 0]]), frame)  # Off the board.
        world.advance(np.array([[5, 4]]), frame)  # Both enter the previously unseen (0, 1).
        self.assertTrue(world.fresh.all())
        self.assertEqual(world.metrics(), {"coverage": 3 / world.side**2, "revisit_rate": 0.5})
        with self.assertRaises(ValueError):
            world.advance(np.array([[0, 4]]), world.observe())  # Second agent is not due.
