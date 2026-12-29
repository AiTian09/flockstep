"""Intra-decision refinement must leave the temporal state untouched."""

import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.native import Runtime
from edge_marl.policy import Policy

LIBRARY = os.environ.get("EM_LIBRARY")
STEPS = (0, 1, 2, 4)
SCHEMA = Schema("refinement-v1", ("x", "y"), ("dx",), ("wait", "cost", "gain"))


def setUpModule():
    torch.set_num_threads(1)


def compact_scores(model, h, options, steps):
    """Independent single-row calculation with masked candidates physically removed."""
    wait = options.new_tensor([[1, 0, 0]])
    enc = model.option(torch.cat([wait, options])).tanh()
    anchor = model.score(torch.cat([h.expand(len(enc), -1), enc], 1))
    u = anchor.tanh()
    for _ in range(steps):
        pair = torch.cat([u, u.mean(0).expand_as(u)], 1)
        u = (anchor + model.refine(pair)).tanh()
    return model.out(u).flatten()


class RefinementTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(729)
        self.base = Policy(SCHEMA)

    def actor(self, steps):
        model = Policy(SCHEMA, refinement_steps=steps)
        model.load_state_dict(self.base.state_dict(), strict=False)
        return model

    def test_step_limits(self):
        for bad in (-1, 5, 1.0, True, False):
            with self.subTest(steps=bad), self.assertRaises((TypeError, ValueError)):
                Policy(SCHEMA, refinement_steps=bad)

    def test_synchronous_updates_masks_clocks_and_gradients(self):
        inputs = torch.randn(3, 2), torch.randn(3, 1, 1), torch.ones(3, 1, dtype=torch.bool)
        legal = torch.tensor([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        valid = torch.cat([torch.ones(3, 1, dtype=torch.bool), legal], 1)
        options = torch.randn(3, 4, 3)
        options[..., 0] = 0
        options[~legal] = torch.nan
        hidden = torch.randn(3, 128)
        dt = torch.tensor([[0.5], [1.0], [2.0]])
        with torch.no_grad():
            _, expected = self.base(*inputs, options, legal, hidden, dt)
        order = torch.tensor([2, 0, 3, 1])
        for steps in STEPS:
            with self.subTest(steps=steps):
                model = self.actor(steps)
                x = options.clone().requires_grad_()
                with patch.object(model, "recurrent", wraps=model.recurrent) as recurrent:
                    scores, h = model(*inputs, x, legal, hidden, dt)
                    recurrent.assert_called_once()
                self.assertTrue(torch.equal(h, expected))
                reference = torch.cat(
                    [compact_scores(model, h[i], x[i, legal[i]], steps) for i in range(3)]
                )
                torch.testing.assert_close(scores[valid], reference)
                self.assertTrue((scores[~valid] == torch.finfo(scores.dtype).min).all())
                shuffled, state = model(
                    *inputs, options.nan_to_num(123)[:, order], legal[:, order], hidden, dt
                )
                torch.testing.assert_close(shuffled, scores[:, [0, 3, 1, 4, 2]])
                torch.testing.assert_close(state, expected)
                if steps:
                    params = tuple(model.refine.parameters())
                    gradients = torch.autograd.grad(reference.sum(), params)
                scores[valid].sum().backward()
                self.assertTrue(x.grad.isfinite().all())
                self.assertFalse(x.grad[~legal].any())
                if steps:
                    for param, grad in zip(params, gradients):
                        torch.testing.assert_close(param.grad, grad)
                        self.assertTrue(param.grad.abs().sum() > 0)

    def test_layout_and_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "actor.emrl"
            export_model(self.base, path)
            base = path.read_bytes()
            for steps in STEPS:
                with self.subTest(steps=steps):
                    model = self.actor(steps)
                    export_model(model, path)
                    data = path.read_bytes()
                    self.assertEqual(struct.unpack_from("<II", data, 4), (1, 2 if steps else 1))
                    self.assertEqual(struct.unpack_from("<II", data, 52), (steps, 0))
                    self.assertEqual(data[64 : len(base)], base[64:])
                    if steps:
                        layer = model.refine
                        tail = torch.cat([layer.weight.flatten(), layer.bias]).detach().numpy()
                        self.assertEqual(data[len(base) :], tail.astype("<f4").tobytes())
                    else:
                        self.assertEqual(data, base)
                    clone = load_model(path, SCHEMA)
                    self.assertEqual(clone.refinement_steps, steps)
                    export_model(clone, path)
                    self.assertEqual(path.read_bytes(), data)

    def test_invalid_header_with_recomputed_crc(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.emrl"
            for steps, offset, value in (
                (0, 8, 2),
                (0, 52, 1),
                (0, 56, 1),
                (2, 4, 2),
                (2, 8, 1),
                (2, 8, 3),
                (2, 52, 0),
                (2, 52, 5),
                (2, 56, 1),
            ):
                with self.subTest(steps=steps, offset=offset, value=value):
                    export_model(self.actor(steps), path)
                    data = bytearray(path.read_bytes())
                    struct.pack_into("<I", data, offset, value)
                    struct.pack_into("<I", data, 60, zlib.crc32(data[:60] + data[64:]))
                    path.write_bytes(data)
                    with self.assertRaises(ValueError):
                        load_model(path, SCHEMA)
                    if LIBRARY:
                        with self.assertRaises(ValueError):
                            Runtime(LIBRARY, path, SCHEMA, 1).close()

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to check the native runtime")
    def test_native_multistep(self):
        if __package__:
            from .parity import audit
        else:
            from parity import audit

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "actor.emrl"
            for steps in STEPS:
                with self.subTest(steps=steps):
                    export_model(self.actor(steps), path)
                    audit(LIBRARY, path, SCHEMA, steps=5)
