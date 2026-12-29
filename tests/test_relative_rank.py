"""Relative ranks affect only the readout of real, legal candidates."""

import os
import struct
import tempfile
import unittest
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy
from edge_marl.quantization import quantize, restore

LIBRARY = os.environ.get("EM_LIBRARY")
SCHEMA = Schema("rank-v1", ("x",), ("dx",), ("wait", "x", "y"), max_options=32)


def setUpModule():
    torch.set_num_threads(1)


def predict(model, options, legal, hidden=None):
    b = len(options)
    return model(
        torch.zeros(b, 1),
        torch.empty(b, 0, 1),
        torch.empty(b, 0, dtype=torch.bool),
        options,
        legal,
        torch.zeros(b, 128) if hidden is None else hidden,
        torch.ones(b, 1),
    )


def oracle(model, hidden, real):
    wait = real.new_tensor([[1, 0, 0]])
    encoded = model.option(torch.cat([wait, real])).tanh()
    features = [encoded[0]]
    for e in encoded[1:]:
        votes = 1 + ((e - encoded[1:]) * 256).clamp(-1, 1)
        features.append(votes.sum(0) / (model.schema.max_options - 1))
    pair = torch.cat([hidden.expand(len(features), -1), torch.stack(features)], 1)
    return model.out(model.score(pair).tanh()).flatten()


class RelativeRankTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(837)
        self.model = Policy(SCHEMA, relative_rank=True)
        torch.manual_seed(837)
        self.base = Policy(SCHEMA)

    def test_arguments(self):
        for flag, depth in ((1, 0), (0.0, 0), (True, 0.0), (True, 1), (True, 4)):
            with self.subTest(flag=flag, depth=depth), self.assertRaises((TypeError, ValueError)):
                Policy(SCHEMA, relative_rank=flag, refinement_steps=depth)

    def test_formula_gradients_and_permutation(self):
        # Close competitors exercise the linear region, far ones saturate.
        x = torch.zeros(3, 5, 3)
        x[..., 1] = torch.tensor([0.1, 0.101, 0.1, 1.0, -1.0])
        legal = torch.tensor([[1, 1, 1, 0, 1], [0] * 5, [0, 0, 0, 1, 0]], dtype=torch.bool)
        x[~legal] = torch.nan
        x.requires_grad_()
        scores, h = predict(self.model, x, legal)
        plain, state = predict(self.base, x, legal)
        self.assertTrue(torch.equal(h, state))
        self.assertTrue(torch.equal(scores[:, 0], plain[:, 0]))
        self.assertEqual(scores[0, 1].item(), scores[0, 3].item())
        self.assertTrue((scores[:, 1:][~legal] == torch.finfo(scores.dtype).min).all())
        expected = [oracle(self.model, h[i], x[i, mask]) for i, mask in enumerate(legal)]
        for i, mask in enumerate(legal):
            torch.testing.assert_close(scores[i, 1:][mask], expected[i][1:])
        (grad,) = torch.autograd.grad(expected[0][1], x, retain_graph=True)
        scores[0, 1].backward()
        torch.testing.assert_close(x.grad, grad)
        self.assertFalse(x.grad[~legal].any())
        self.assertTrue(self.model.option.weight.grad.isfinite().all())
        order = [4, 3, 0, 2, 1]
        moved, _ = predict(self.model, x.nan_to_num(123)[:, order], legal[:, order])
        torch.testing.assert_close(moved[:, 1:], scores[:, 1:][:, order])

    def test_wait_only_schema(self):
        schema = replace(SCHEMA, max_options=1)
        model = Policy(schema, relative_rank=True)
        scores, _ = predict(model, torch.empty(1, 0, 3), torch.empty(1, 0, dtype=torch.bool))
        self.assertEqual(scores.shape, (1, 1))
        self.assertTrue(scores.isfinite().all())

    def test_architecture_and_depth(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp, packed, out = (Path(tmp) / name for name in ("rank.emrl", "rank.emq8", "out"))
            export_model(self.base, out)
            export_model(self.model, fp)
            data = fp.read_bytes()
            self.assertEqual(data[64:], out.read_bytes()[64:])
            export_model(load_model(fp, SCHEMA), out)
            self.assertEqual(out.read_bytes(), data)
            quantize(fp, packed)
            restore(packed, out)
            self.assertTrue(load_model(out, SCHEMA).relative_rank)
            for path, convert in ((fp, quantize), (packed, restore)):
                raw = bytearray(path.read_bytes())
                self.assertEqual(struct.unpack_from("<I", raw, 8)[0], 3)
                self.assertEqual(struct.unpack_from("<II", raw, 52), (0, 0))
                struct.pack_into("<I", raw, 52, 1)
                struct.pack_into("<I", raw, 60, zlib.crc32(raw[:60] + raw[64:]))
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    convert(path, out)
                if path == fp:
                    with self.assertRaises(ValueError):
                        load_model(path, SCHEMA)
                if LIBRARY:
                    with self.assertRaises(ValueError):
                        Runtime(LIBRARY, path, SCHEMA, 1).close()

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to test native relative rank")
    @torch.no_grad()
    def test_packed_rank_retains_sub_bin_differences(self):
        # With peak 1, both x values round to zero if the inputs use INT8.
        # The higher ID wins only when the projection preserves their order.
        m = self.model
        for p in m.parameters():
            p.zero_()
        m.option.weight[:, 0] = -1
        m.option.weight[:, 1] = 1
        m.score.weight[0, 128:] = 1 / 32
        m.out.weight[0, 0] = 1
        row = Observation(
            0,
            np.zeros(1),
            np.empty((0, 1)),
            np.empty(0, dtype=int),
            np.array([[0, 0.001, 1], [0, 0.002, 1]]),
            np.array([1, 2]),
            np.ones(2, bool),
        )
        with tempfile.TemporaryDirectory() as tmp:
            fp, packed = Path(tmp) / "rank.emrl", Path(tmp) / "rank.emq8"
            export_model(m, fp)
            quantize(fp, packed)
            for path in (fp, packed):
                with Runtime(LIBRARY, path, SCHEMA, 1) as rt:
                    result = rt.step(0, [row])[0]
                    self.assertEqual(result.action, 2)
                    self.assertGreater(result.scores[2], result.scores[1])

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to test native relative rank")
    @torch.no_grad()
    def test_native_ties_masks_and_capacity(self):
        # Force real candidates above wait, with an exact tie for the best score.
        m = self.model
        m.option.weight.zero_()[:, 0] = -1
        m.option.weight[:, 1] = torch.linspace(0.1, 1, 32)
        m.option.bias.zero_()
        m.score.weight.zero_()[0, 128:] = 1 / 32
        m.score.bias.zero_()
        m.out.weight.zero_()[0, 0] = 1
        with tempfile.TemporaryDirectory() as tmp:
            fp, packed = Path(tmp) / "rank.emrl", Path(tmp) / "rank.emq8"
            export_model(m, fp)
            quantize(fp, packed)
            for path in (fp, packed):
                with self.subTest(path=path.name), Runtime(LIBRARY, path, SCHEMA, 2) as rt:
                    state = None
                    for tick, n in enumerate((0, 31, 5, 2)):
                        x = torch.zeros(1, n, 3)
                        legal = torch.ones(1, n, dtype=torch.bool)
                        if n:
                            x[0, :, 1] = torch.linspace(-0.9, 0.9, n)
                            x[0, 0] = x[0, -1]
                            x[0, 1, 1] = 0.899  # Within the soft comparison interval.
                        if n == 5:
                            legal[0, 2] = False
                        if n == 2:
                            legal.zero_()
                        x[~legal] = torch.nan
                        row = Observation(
                            0,
                            np.zeros(1),
                            np.empty((0, 1)),
                            np.empty(0, int),
                            x[0].numpy(),
                            np.arange(n, 0, -1),
                            legal[0].numpy(),
                        )
                        rev = replace(
                            row,
                            agent=1,
                            options=row.options[::-1],
                            option_ids=row.option_ids[::-1],
                            legal=row.legal[::-1],
                        )
                        a, b = rt.step(tick * SCHEMA.period_us, [row, rev])
                        self.assertEqual((a.action, b.action), (int(legal.any()),) * 2)
                        np.testing.assert_array_equal(a.scores[1:], b.scores[1:][::-1])
                        if path == fp:
                            y, state = predict(m, x, legal, state)
                            np.testing.assert_allclose(a.scores, y[0], atol=1e-5, rtol=1e-4)
                            np.testing.assert_allclose(
                                rt.state(0)[1], state[0], atol=1e-5, rtol=1e-4
                            )
