"""Check the EMQ8 wire format and native INT8 arithmetic independently."""

import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model, load_model
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy
from edge_marl.quantization import quantize, restore

LIBRARY = os.environ.get("EM_LIBRARY")
SCHEMA = Schema(
    "int8-v1", tuple(map(str, range(35))), ("x", "y", "z"), ("wait", "a", "b", "c", "d")
)


def setUpModule():
    torch.set_num_threads(1)


def symmetric(x):
    scale = np.max(np.abs(x), axis=-1, keepdims=True) / np.float32(127)
    scale[scale == 0] = 1
    return np.rint(x / scale).clip(-127, 127).astype("i1"), scale


def reference(layers, row, h, dt, steps):
    def dense(name, x):
        w, scales, bias = layers[name]
        q, scale = symmetric(x)
        dot = q.astype("i4") @ w.T.astype("i4")
        return dot.astype("f") * scale * scales.ravel() + bias

    legal = np.flatnonzero(row.legal)
    options = np.vstack((np.eye(1, 5, dtype="f"), row.options[legal]))
    emb = np.tanh(dense("option", options))
    peers = np.tanh(dense("peer", row.peers))
    z = np.concatenate(
        [
            np.tanh(dense("own", row.own)),
            peers.mean(0),
            [len(peers) / SCHEMA.max_peers],
            emb.mean(0),
            [len(emb) / SCHEMA.max_options],
            h,
        ]
    ).astype("f")
    u = np.tanh(dense("trunk", z))
    v = dense("time_a", u) * dt + dense("time_b", u)
    gate = 1 / (1 + np.exp(-v))
    h = (1 - gate) * np.tanh(dense("left", u)) + gate * np.tanh(dense("right", u))
    base = dense("score", np.column_stack([np.tile(h, (len(emb), 1)), emb]))
    u = np.tanh(base)
    for _ in range(steps):
        pair = np.column_stack([u, np.broadcast_to(u.mean(0), u.shape)])
        u = np.tanh(base + dense("refine", pair))
    scores = np.full(len(row.options) + 1, np.finfo("f").min, dtype="f")
    scores[np.r_[0, legal + 1]] = dense("out", u).ravel()
    return scores, h


def edited(data, offset, fmt, value):
    data = bytearray(data)
    struct.pack_into("<" + fmt, data, offset, value)
    struct.pack_into("<I", data, 60, zlib.crc32(data[:60] + data[64:]))
    return data


class QuantizationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.fp, self.q, self.out = (Path(folder.name) / name for name in ("fp", "q", "out"))

    @torch.no_grad()
    def pack(self, steps):
        torch.manual_seed(728)
        model = Policy(SCHEMA, refinement_steps=steps)
        w = model.own.weight
        w[0].fill_(1 / 32)
        w[1].fill_(-1 / 32)
        w[2:7].zero_()
        w[3, 0] = 2**-149
        w[4, :6] = torch.tensor([127, 0.5, -1.5, 2.5, -2.5, -127]) / 4096
        w[5, -3] = w[6, 8] = 2
        export_model(model, self.fp)
        quantize(self.fp, self.q)
        layers = {
            name: (*symmetric(layer.weight.numpy()), layer.bias.numpy())
            for name, layer in model.named_children()
        }
        return model, layers

    def test_wire_format_and_restore(self):
        for steps in (0, 2):
            with self.subTest(steps=steps):
                model, layers = self.pack(steps)
                data = self.q.read_bytes()
                self.assertEqual(data[:60], b"EMQ8" + self.fp.read_bytes()[4:60])
                crc = zlib.crc32(data[:60] + data[64:])
                self.assertEqual(struct.unpack_from("<I", data, 60)[0], crc)
                # Exact ties in the fifth row must round to even.
                self.assertEqual(
                    struct.unpack_from("6b", data, 64 + 4 * 35), (127, 0, -2, 2, -2, -127)
                )
                payload = b"".join(
                    w.tobytes() + scale.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
                    for w, scale, bias in layers.values()
                )
                np.testing.assert_array_equal(
                    np.frombuffer(data[64:], "u1"), np.frombuffer(payload, "u1")
                )
                restore(self.q, self.out)
                recovered = load_model(self.out, SCHEMA)
                self.assertEqual(recovered.refinement_steps, steps)
                for name, layer in recovered.named_children():
                    w, scale, bias = layers[name]
                    original = getattr(model, name).weight.detach().numpy()
                    actual = layer.weight.detach().numpy()
                    np.testing.assert_array_equal(actual, w * scale)
                    np.testing.assert_array_equal(layer.bias.detach().numpy(), bias)
                    self.assertTrue((abs(actual - original) <= scale * 0.5001).all())

    def test_reject_malformed_models(self):
        self.pack(2)
        scales = 64 + 32 * 35
        bias = scales + 32 * 4
        for fn, src, edits in (
            (quantize, self.fp, [(64, "f", np.nan), (52, "I", 5)]),
            (
                restore,
                self.q,
                [
                    (64, "b", -128),
                    (48, "I", 0),
                    (56, "I", 1),
                    (8, "I", 1),
                    *((scales, "f", v) for v in (0, -1, np.nan, np.inf, np.finfo("f").max)),
                    (bias, "f", np.inf),
                ],
            ),
        ):
            data = src.read_bytes()
            with self.assertRaises(ValueError):
                fn(src, src)
            self.assertEqual(src.read_bytes(), data)
            bad = [data[:-1], data + b"x", data[:-1] + bytes([data[-1] ^ 1])]
            bad.extend(edited(data, *edit) for edit in edits)
            for i, blob in enumerate(bad):
                with self.subTest(fn=fn.__name__, case=i):
                    src.write_bytes(blob)
                    with self.assertRaises(ValueError):
                        fn(src, self.out)
                    if LIBRARY:
                        with self.assertRaises(ValueError):
                            Runtime(LIBRARY, src, SCHEMA, 1).close()

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to check INT8 inference")
    def test_native_integer_dots_and_refinement(self):
        # Adjacent full-scale products expose saturated pair sums. Exercise
        # halfway rounding in both a vector block and the odd-width tail.
        x = np.full(35, 127, dtype="f")
        x[8], x[-3:] = 2.5, [2.5, -1.5, -127]
        rng = np.random.default_rng(997)
        options = rng.normal(size=(3, 5)).astype("f")
        options[:, 0] = 0
        options[1] = np.nan
        peers = rng.normal(size=(2, 3)).astype("f")
        peers[0] = 0
        ids = np.array([3, 7, 11])
        row = Observation(0, x / 128, peers, ids[:2], options, ids, np.array([True, False, True]))
        for steps in (0, 2):
            with self.subTest(steps=steps):
                _, layers = self.pack(steps)
                hidden = np.zeros(128, "f")
                with Runtime(LIBRARY, self.q, SCHEMA, 1) as runtime:
                    for now, dt in ((0, 1), (25000, 0.5), (125000, 2)):
                        scores, hidden = reference(layers, row, hidden, dt, steps)
                        result = runtime.step(now, [row])[0]
                        np.testing.assert_allclose(result.scores, scores, atol=2e-6, rtol=1e-6)
                        np.testing.assert_allclose(
                            runtime.state(0)[1], hidden, atol=2e-6, rtol=1e-6
                        )
                        self.assertEqual(result.action, np.r_[0, ids][scores.argmax()])
