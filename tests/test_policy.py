import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.policy import Policy


def setUpModule():
    torch.set_num_threads(1)


def schema():
    return Schema("test-v1", ("x", "y"), ("dx",), ("wait", "cost", "gain"))


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(845)
        self.net = Policy(schema())

    def test_clock_axes_and_gradients(self):
        for b in (127, 128, 129):
            with self.subTest(batch=b):
                z, h = torch.randn(b, 82), torch.randn(b, 128)
                clock = torch.tensor([0.5, 1.0, 2.0])[torch.arange(b) % 3, None].requires_grad_()
                result = self.net.recurrent(z, h, clock)
                (grad,) = torch.autograd.grad(result[12].sum(), clock)
                self.assertNotEqual(grad[12].item(), 0)
                self.assertEqual(grad.count_nonzero().item(), 1)
                moved = clock.detach().clone()
                moved[12] = 2
                delta = self.net.recurrent(z, h, moved) - result
                self.assertEqual(delta.any(1).sum().item(), 1)
                self.assertTrue(delta[12].any())
                order = torch.randperm(b)
                torch.testing.assert_close(
                    self.net.recurrent(z[order], h[order], clock[order]), result[order]
                )
                with self.assertRaises(ValueError):
                    self.net.recurrent(z, h, clock.squeeze(-1))
                with torch.no_grad():
                    single = torch.cat(
                        [
                            self.net.recurrent(x[None], y[None], t[None])
                            for x, y, t in zip(z, h, clock)
                        ]
                    )
                torch.testing.assert_close(result, single)

    def test_padding_and_masks(self):
        b, t = 3, 4
        own = torch.randn(b, t, 2)
        peers = torch.randn(b, t, 2, 1)
        peer_mask = torch.rand(b, t, 2) > 0.5
        options = torch.randn(b, t, 3, 3)
        options[..., 0] = 0
        legal = torch.rand(b, t, 3) > 0.5
        hidden = torch.randn(b, 128)
        dt = torch.rand(b, t, 1)
        active = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        tensors = (own, peers, peer_mask, options, legal)
        peers[~peer_mask] = torch.nan
        options[~legal] = torch.nan
        own[~active] = torch.nan
        dt[~active] = torch.nan
        y, h = self.net.sequence(*tensors, hidden, dt, active)
        self.assertTrue(y.isfinite().all())
        self.assertTrue((y[~active] == 0).all())
        torch.testing.assert_close(h[1], hidden[1])
        state = hidden[:1]
        for step in (0, 2):
            _, state = self.net(*(a[:1, step] for a in tensors), state, dt[:1, step])
        torch.testing.assert_close(h[:1], state)
        h.sum().backward()
        for p in self.net.parameters():
            if p.grad is not None:
                self.assertTrue(p.grad.isfinite().all())
        with self.assertRaises(ValueError):
            self.net.sequence(*tensors, hidden, dt.squeeze(-1), active)

    def test_export_is_strict_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "actor.emrl"
            export_model(self.net, file)
            data = file.read_bytes()
            clone = load_model(file, schema())
            export_model(clone, file)
            self.assertEqual(data, file.read_bytes())
            with self.assertRaises(ValueError):
                load_model(file, replace(schema(), own=("y", "x")))
            for bad in (data[:-1], data + b"x", data[:-1] + bytes([data[-1] ^ 1])):
                file.write_bytes(bad)
                with self.assertRaises(ValueError):
                    load_model(file, schema())


if __name__ == "__main__":
    unittest.main()
