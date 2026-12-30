"""Selector 4 ranks real actions and scores wait from their absolute values."""

import os
import struct
import tempfile
import unittest
import zlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy
from edge_marl.quantization import quantize, restore

LIBRARY = os.environ.get("EM_LIBRARY")
SCHEMA = Schema("rank-value-v1", ("x",), ("dx",), ("wait", "order", "value"), max_options=8)


def setUpModule():
    torch.set_num_threads(1)


def predict(model, x, legal, hidden=None, dt=1.0):
    b = x.size(0)
    return model(
        torch.zeros(b, 1),
        torch.empty(b, 0, 1),
        torch.empty(b, 0, dtype=torch.bool),
        x,
        legal,
        torch.zeros(b, 128) if hidden is None else hidden,
        torch.full((b, 1), dt),
    )


def compact(model, h, real):
    """Single-row oracle. No padding, wait embedding or masked softmax."""
    e = model.option(real).tanh()
    ranks = torch.stack([(1 + ((v - e) * 256).clamp(-1, 1)).sum(0) for v in e])
    context = h.expand(len(e), -1)
    pair = torch.cat([context, ranks / (model.schema.max_options - 1)], 1)
    order = model.out(model.score(pair).tanh()).flatten()
    values = model.value_out(model.value_hidden(torch.cat([context, e], 1)).tanh()).flatten()
    return torch.cat([-4 * (order.softmax(0) @ values).view(1), order - order.max()])


def dynamic_input(layer, args):
    # Restored weights already include per-output scales. EMQ8 also rounds
    # each activation vector, except at the rank-preserving option projection.
    (x,) = args
    scale = x.abs().amax(-1, keepdim=True) / 127
    scale = torch.where(scale == 0, 1, scale)
    return (x / scale).round().clamp(-127, 127) * scale


class RankValueTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(473)
        self.m = Policy(SCHEMA, rank_value=True)

    def files(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        fp, q, decoded = (Path(folder.name) / name for name in ("a.emrl", "a.emq8", "b.emrl"))
        export_model(self.m, fp)
        quantize(fp, q)
        restore(q, decoded)
        return fp, q, decoded

    def test_arguments_and_no_candidates(self):
        for flag, rank, depth in ((1, False, 0), (True, True, 0), (True, False, 1)):
            with self.assertRaises(ValueError):
                Policy(SCHEMA, rank_value=flag, relative_rank=rank, refinement_steps=depth)
        m = Policy(replace(SCHEMA, max_options=1), rank_value=True)
        y, h = predict(m, torch.empty(1, 0, 3), torch.empty(1, 0, dtype=torch.bool))
        torch.testing.assert_close(y, torch.zeros(1, 1))
        self.assertTrue(h.isfinite().all())
        y.sum().backward()
        self.assertFalse(m.trunk.weight.grad.any())

    def test_formula_gradients_and_clock(self):
        x = torch.zeros(2, 4, 3)
        x[0, :, 1:] = torch.tensor([[0.1, 0.2], [0, 0], [0.101, 0.201], [-1, 1]])
        legal = torch.tensor([[True, False, True, True], [False] * 4])
        x[~legal] = torch.nan
        x.requires_grad_()
        with patch.object(self.m, "recurrent", wraps=self.m.recurrent) as clock:
            y, h = predict(self.m, x, legal)
            clock.assert_called_once()
        base = Policy(SCHEMA)
        base.load_state_dict(self.m.state_dict(), strict=False)
        torch.testing.assert_close(h, predict(base, x, legal)[1])
        self.assertTrue((y[:, 1:][~legal] == torch.finfo(y.dtype).min).all())
        self.assertEqual(y[1, 0], 0)
        expected = compact(self.m, h[0], x[0, legal[0]])
        actual = y[0, [0, 1, 3, 4]]
        torch.testing.assert_close(actual, expected)
        permutation = [3, 0, 1, 2]
        moved, state = predict(self.m, x[:, permutation], legal[:, permutation])
        torch.testing.assert_close(moved, y[:, [0, 4, 1, 2, 3]])
        torch.testing.assert_close(state, h)
        params = (x, self.m.score.weight, self.m.value_hidden.weight, self.m.value_out.weight)
        weights = torch.tensor([1.0, 0.4, -0.8, 0.2])
        ref = torch.autograd.grad(expected @ weights, params, retain_graph=True)
        grads = torch.autograd.grad(actual @ weights, params)
        torch.testing.assert_close(grads, ref, atol=2e-5, rtol=1e-4)
        self.assertFalse(grads[0][~legal].any())
        self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in grads))

    def test_layout_roundtrip_and_corrupt_headers(self):
        fp, q, decoded = self.files()
        n = sum(p.numel() for p in Policy(SCHEMA).parameters()) + 4 * 161 + 5
        tmp = fp.with_name("tmp")
        for path in (fp, decoded):
            m = load_model(path, SCHEMA)
            self.assertTrue(m.rank_value)
            export_model(m, tmp)
            self.assertEqual(tmp.read_bytes(), path.read_bytes())
        for path, convert, magic in ((fp, quantize, b"EMRL"), (q, restore, b"EMQ8")):
            data = path.read_bytes()
            self.assertEqual(struct.unpack_from("<4sII", data), (magic, 1, 4))
            self.assertEqual(struct.unpack_from("<III", data, 48), (n, 0, 0))
            for offset, value in ((8, 3), (52, 1), (48, n - 5), (56, 1)):
                raw = bytearray(data)
                struct.pack_into("<I", raw, offset, value)
                struct.pack_into("<I", raw, 60, zlib.crc32(raw[:60] + raw[64:]))
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    convert(path, tmp)
                if path == fp:
                    with self.assertRaises(ValueError):
                        load_model(path, SCHEMA)
                if LIBRARY:
                    with self.assertRaises(ValueError):
                        Runtime(LIBRARY, path, SCHEMA, 1).close()

    @torch.no_grad()
    def separate_heads(self):
        for layer in (
            self.m.option,
            self.m.score,
            self.m.out,
            self.m.value_hidden,
            self.m.value_out,
        ):
            layer.weight.zero_()
            layer.bias.zero_()
        self.m.option.weight[0, 1] = self.m.option.weight[1, 2] = 1
        self.m.score.weight[0, 128] = self.m.value_hidden.weight[0, 129] = 1
        self.m.out.weight[0, 0] = self.m.value_out.weight[0, 0] = 1

    @torch.no_grad()
    def test_wait_threshold_order_and_native_state(self):
        self.separate_heads()
        fp, q, decoded = self.files()
        for path in (fp, decoded, q):
            m = load_model(decoded if path == q else path, SCHEMA)
            if path == q:
                for layer in m.children():
                    if layer is not m.option:
                        layer.register_forward_pre_hook(dynamic_input)
            rt = Runtime(LIBRARY, path, SCHEMA, 1) if LIBRARY else None
            if rt:
                self.addCleanup(rt.close)
            hidden = None
            for tick, (values, action) in enumerate(
                [
                    ([1, 1, -1, np.nan], 3),  # Equal order, smallest ID wins.
                    ([0.1, 0.1, -1, np.nan], 0),  # Positive top values can still lose to wait.
                    ([0.28, 0.28, -1, np.nan], 3),  # A uniform mean would still wait.
                    ([-1, -1, 1, np.nan], 0),
                    ([0, 0, 0, np.nan], 0),  # Wait wins a tie at zero.
                    ([np.nan] * 4, 0),
                    ([], 0),
                ]
            ):
                n = len(values)
                x = torch.zeros(1, n, 3)
                x[0, :, 1] = torch.tensor([0.7, 0.7, -1.0, 1.0][:n])
                x[0, :, 2] = torch.tensor(values)
                legal = x[:, :, 2].isfinite()
                x[~legal] = torch.nan
                y, hidden = predict(m, x, legal, hidden, 0.5 if tick else 1.0)
                ids = np.array([9, 3, 1, 7][:n], int)
                keys = np.r_[0, ids]
                self.assertEqual(keys[(y[0] == y.max()).numpy()].min(), action)
                if rt:
                    row = Observation(
                        0,
                        np.zeros(1),
                        np.empty((0, 1)),
                        np.empty(0, int),
                        x[0].numpy(),
                        ids,
                        legal[0].numpy(),
                    )
                    decision = rt.step(tick * 25000, [row])[0]
                    self.assertEqual(decision.action, action)
                    np.testing.assert_allclose(decision.scores, y[0], atol=3e-6, rtol=2e-5)
                    np.testing.assert_allclose(rt.state(0)[1], hidden[0], atol=3e-6, rtol=2e-5)

    @torch.no_grad()
    def test_centering_can_overflow_even_for_finite_order_scores(self):
        self.separate_heads()
        self.m.score.weight[0, 128] = 8
        self.m.score.bias[0] = -2
        self.m.out.weight[0, 0] = 3e38
        x = torch.tensor([[[0.0, 1, 1], [0.0, -1, -1]]])
        with self.assertRaises(FloatingPointError):
            predict(self.m, x, torch.ones(1, 2, dtype=torch.bool))
        if LIBRARY:
            row = Observation(0, [0], np.empty((0, 1)), [], x[0].numpy(), [1, 2], [1, 1])
            for path in self.files():
                with Runtime(LIBRARY, path, SCHEMA, 1) as rt:
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        rt.step(0, [row])
                    self.assertIsNone(rt.state(0)[0])

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to check atomic rollback")
    @torch.no_grad()
    def test_value_overflow_preserves_batch(self):
        self.separate_heads()
        self.m.value_out.weight[0, 0] = 5e37
        self.m.value_out.bias.fill_(7.5e37)
        row = Observation(
            0,
            np.zeros(1),
            np.empty((0, 1)),
            np.empty(0, int),
            np.array([[0, 1, -1]]),
            np.array([7]),
            np.array([True]),
        )
        good = [row, replace(row, agent=1)]
        bad = replace(good[1], options=np.array([[0, 1, 1]]))
        for path in self.files():
            with self.subTest(path=path.name), Runtime(LIBRARY, path, SCHEMA, 2) as rt:
                rt.step(0, good)
                before = [rt.state(i) for i in range(2)]
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    rt.step(50000, [row, bad])
                for i, (time, state) in enumerate(before):
                    self.assertEqual(rt.state(i)[0], time)
                    np.testing.assert_array_equal(rt.state(i)[1], state)
                rt.step(25000, good)

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY for the maximum option count")
    @torch.no_grad()
    def test_all_31_real_slots(self):
        schema = replace(SCHEMA, max_options=32)
        self.m = Policy(schema, rank_value=True)
        x = torch.rand(2, 31, 3)
        x[:, :, 0] = 0
        legal = torch.ones(2, 31, dtype=torch.bool)
        legal[1, ::3] = False
        x[~legal] = torch.nan
        scores, hidden = predict(self.m, x, legal)
        ids = np.arange(31, 0, -1)
        rows = [
            Observation(i, np.zeros(1), np.empty((0, 1)), [], x[i].numpy(), ids, legal[i].numpy())
            for i in range(2)
        ]
        fp, _, _ = self.files()
        with Runtime(LIBRARY, fp, schema, 2) as rt:
            for i, result in enumerate(rt.step(0, rows)):
                np.testing.assert_allclose(result.scores, scores[i], rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(rt.state(i)[1], hidden[i], rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
