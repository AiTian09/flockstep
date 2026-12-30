"""Exercise same-schema task heads. Set EM_LIBRARY for the C runtime cases."""

import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import torch
from edge_marl import Schema
from edge_marl.format import export_model
from edge_marl.native import Observation, Runtime
from edge_marl.policy import Policy, task_policies
from edge_marl.quantization import pack_head, quantize

LIBRARY = os.environ.get("EM_LIBRARY")
SCHEMA = Schema("heads-v1", ("x", "y"), ("dx",), ("wait", "dx", "cost"), max_options=4)
ROW = Observation(
    0, [0.3, 0.6], [[0.7]], [8], [[0, 1, 0], [0, 0, 1], [0, -1, 1]], [3, 9, 2], [1, 0, 1]
)


def setUpModule():
    torch.set_num_threads(1)


def edited(data, offset, value):
    """Change a field and refresh the appropriate checksum."""
    b = bytearray(data)
    crc = 20 if b[:4] == b"EMH1" else 60
    struct.pack_into("<" + ("f" if isinstance(value, float) else "B"), b, offset, value)
    struct.pack_into("<I", b, crc, zlib.crc32(b[crc + 4 :], zlib.crc32(b[:crc])))
    return b


class TaskHeadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.manual_seed(1813)

    def files(self, int8=False, **options):
        a, b = task_policies(Policy(SCHEMA, **options), 2)
        with torch.no_grad():
            b.option.weight.neg_()
            b.option.bias.add_(0.1)
            b.out.weight.neg_()
            b.out.bias.add_(0.25)
        paths = []
        for model, name in ((a, "base"), (b, "task")):
            fp = self.root / (name + ".emrl")
            export_model(model, fp)
            path = fp.with_suffix(".emq8") if int8 else fp
            if int8:
                quantize(fp, path)
            paths.append(path)
        head = self.root / "task.emh"
        pack_head(*paths, head)
        return paths[0], paths[1], head

    def test_tied_training_parameters(self):
        template = Policy(SCHEMA, rank_value=True)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                task_policies(template, bad)
        models = task_policies(template, 3)
        a, b, c = models
        for name, layer in a.named_children():
            self.assertIsNot(layer, getattr(template, name))
            for other in (b, c):
                self.assertEqual(layer is getattr(other, name), name not in ("option", "out"))
        extra = sum(p.numel() for layer in (a.option, a.out) for p in layer.parameters())
        self.assertEqual(
            sum(p.numel() for p in models.parameters()),
            sum(p.numel() for p in template.parameters()) + 2 * extra,
        )
        (a.score.weight.sum() + 2 * b.score.weight.sum() + a.option.weight.sum()).backward()
        self.assertTrue((c.score.weight.grad == 3).all())
        self.assertIsNone(b.option.weight.grad)
        self.assertIsNone(template.score.weight.grad)

    def test_pack_rejects_invalid_inputs(self):
        bad = self.root / "bad"
        for int8 in (False, True):
            base, task, head = self.files(int8)
            original = head.read_bytes()
            for dest in (base, task):
                with self.assertRaises(ValueError):
                    pack_head(base, task, dest)
            if int8:
                with self.assertRaises(ValueError):
                    pack_head(base, task.with_suffix(".emrl"), head)
            raw = task.read_bytes()
            for data in (
                raw[:-1],
                edited(raw, 8, 3),
                edited(raw, 12, raw[12] ^ 1),
                edited(raw, 64, raw[64] ^ 1),
            ):
                bad.write_bytes(data)
                with self.assertRaises(ValueError):
                    pack_head(base, bad, head)
            # The final out layer ends with a bias, preceded in EMQ8 by a scale and 32 codes.
            fields = [(-4, float("nan"))]
            if int8:
                fields += [(-40, 128), (-8, 0.0), (-8, float("inf")), (-8, 3.4e38)]
            for offset, value in fields:
                with self.subTest(int8=int8, offset=offset, value=value):
                    for source, first, second in ((base, bad, task), (task, base, bad)):
                        bad.write_bytes(edited(source.read_bytes(), offset, value))
                        with self.assertRaises(ValueError):
                            pack_head(first, second, head)
            self.assertEqual(head.read_bytes(), original)

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to the shared runtime")
    def test_full_model_parity_after_base_close(self):
        for arch in ({}, {"refinement_steps": 2}, {"relative_rank": True}, {"rank_value": True}):
            for int8 in (False, True):
                with self.subTest(arch=arch, int8=int8):
                    base, task, head = self.files(int8, **arch)
                    self.check_parity(base, task, head, int8)

    def check_parity(self, base, task, head, int8):
        with Runtime(LIBRARY, base, SCHEMA, 1) as rt:
            rt.step(90000, [ROW])
            child = rt.with_head(head, 2)
            with rt.with_head(head, 1) as sibling:
                sibling.step(50000, [ROW])
                self.assertEqual(rt.state(0)[0], 90000)
                self.assertIsNone(child.state(0)[0])
            payload = 32 * (3 + 8) + 40 if int8 else 4 * (32 * (3 + 1) + 33)
            self.assertEqual(head.stat().st_size, 24 + payload)
            overhead = rt.model_bytes - (base.stat().st_size - 64)
            self.assertEqual(child.model_bytes, overhead + head.stat().st_size - 24)
        with child, Runtime(LIBRARY, task, SCHEMA, 2) as full:
            with self.assertRaises(RuntimeError):
                rt.with_head(head, 1)
            with self.assertRaises(ValueError):
                child.with_head(head, 1)
            for now in (0, 50000, 500001):
                x, y = (model.step(now, [ROW])[0] for model in (child, full))
                self.assertEqual((x.action, x.flags), (y.action, y.flags))
                np.testing.assert_array_equal(x.scores, y.scores)
                np.testing.assert_array_equal(child.state(0)[1], full.state(0)[1])

    @unittest.skipUnless(LIBRARY, "Set EM_LIBRARY to the shared runtime")
    def test_reject_wrong_base_and_corruption(self):
        bad = self.root / "bad"
        for int8 in (False, True):
            base, task, head = self.files(int8)
            with Runtime(LIBRARY, task, SCHEMA, 1) as wrong, self.assertRaises(ValueError):
                wrong.with_head(head, 1)
            with Runtime(LIBRARY, base, SCHEMA, 1) as rt:
                raw = head.read_bytes()
                errors = [
                    b"",
                    raw[:-1],
                    raw + b"x",
                    raw[:-1] + bytes([raw[-1] ^ 1]),
                    edited(raw, 8, raw[8] ^ 1),
                    edited(raw, 4, 0),
                    edited(raw, -4, float("nan")),
                ]
                if int8:
                    errors += [edited(raw, 24, 128), edited(raw, -8, 0.0)]
                for data in errors:
                    bad.write_bytes(data)
                    with self.assertRaises(ValueError):
                        rt.with_head(bad, 1)
                for capacity in (0, 65536):
                    with self.assertRaises(ValueError):
                        rt.with_head(head, capacity)
                with rt.with_head(head, 1) as child:
                    child.step(0, [ROW])
                rt.step(0, [ROW])


if __name__ == "__main__":
    unittest.main()
