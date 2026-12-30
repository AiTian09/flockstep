"""Convert EMRL v1 weights to per-output INT8 EMQ8 files and back without Torch."""

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np


def _layout(header, expected):
    if len(header) != 64:
        raise ValueError("Truncated model header")
    magic, version, arch, schema, *config, count, depth, reserved = struct.unpack_from(
        "<4sIIQ10I", header
    )
    own, peer, option, peers, options, period, reset = config
    if magic != expected or version != 1 or reserved or not schema:
        raise ValueError("Invalid model header")
    if not ((arch in (1, 3, 4) and depth == 0) or (arch == 2 and 1 <= depth <= 4)):
        raise ValueError("Invalid model architecture")
    if not (
        1 <= own <= 256
        and 1 <= peer <= 256
        and 2 <= option <= 256
        and peers <= 32
        and 1 <= options <= 32
        and 1 <= period <= reset
    ):
        raise ValueError("Invalid model dimensions or clock limits")
    # (outputs, inputs) in EMRL order. All refinement steps share one matrix.
    shapes = [(32, own), (16, peer), (32, option), (128, 210)]
    shapes += [(128, 128)] * 4 + [(32, 160), (1, 32)]
    if depth:
        shapes.append((32, 64))
    if arch == 4:
        shapes.extend([(4, 160), (1, 4)])
    if count != sum(rows * (cols + 1) for rows, cols in shapes):
        raise ValueError("Invalid parameter count")
    return shapes


def _read(source, expected=None):
    with source.open("rb") as f:
        header = f.read(64)
        magic = header[:4]
        if magic not in (b"EMRL", b"EMQ8"):
            raise ValueError("Invalid model header")
        shapes = _layout(header, expected or magic)
        size = sum(
            rows * (cols + 8 if magic == b"EMQ8" else 4 * (cols + 1)) for rows, cols in shapes
        )
        payload = f.read(size + 1)
    if len(payload) != size:
        raise ValueError("Unexpected model size")
    if zlib.crc32(payload, zlib.crc32(header[:60])) != struct.unpack_from("<I", header, 60)[0]:
        raise ValueError("Model CRC mismatch")
    return header, _layers(payload, shapes, magic == b"EMQ8")


def _layers(payload, shapes, packed):
    """Yield validated matrices, biases and their exact file representation."""
    offset = 0

    def take(count, dtype="<f4"):
        nonlocal offset
        values = np.frombuffer(payload, dtype, count, offset)
        offset += values.nbytes
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model parameter")
        return values

    for rows, cols in shapes:
        start = offset
        if packed:
            q = take(rows * cols, "i1").reshape(rows, cols)
            scale = take(rows)
            if (q == -128).any() or (scale <= 0).any():
                raise ValueError("Invalid INT8 weight or scale")
            with np.errstate(under="ignore", over="ignore"):
                weights = q * scale[:, None]
            if not np.isfinite(weights).all():
                raise ValueError("Restored weights exceed FP32 range")
        else:
            weights = take(rows * cols).reshape(rows, cols)
        bias = take(rows)
        yield weights, bias, memoryview(payload)[start:offset]


def pack_head(base, task, destination):
    """Keep only option and out after checking every shared byte against the base."""
    base, task, destination = Path(base), Path(task), Path(destination)
    if destination.exists() and (base.samefile(destination) or task.samefile(destination)):
        raise ValueError("Do not overwrite the base or task model")
    header, original = _read(base)
    other, payload = _read(task)
    if header[:60] != other[:60]:
        raise ValueError("Expected the same schema, precision and architecture")
    prefix = b"EMH1" + header[:4] + header[12:20] + header[60:64]
    body = bytearray()
    for i, (a, b) in enumerate(zip(original, payload, strict=True)):
        if i in (2, 9):  # option, out
            body.extend(b[2])
        elif a[2] != b[2]:
            raise ValueError("Shared layers differ")
    crc = zlib.crc32(body, zlib.crc32(prefix))
    destination.write_bytes(prefix + struct.pack("<I", crc) + body)


def _convert(source, destination, decode):
    source, destination = Path(source), Path(destination)
    if destination.exists() and source.samefile(destination):
        raise ValueError("Source and destination must be different files")
    header, layers = _read(source, b"EMQ8" if decode else b"EMRL")
    output = bytearray()
    with np.errstate(under="ignore", over="ignore"):
        for weights, bias, _ in layers:
            if decode:
                output.extend(weights.astype("<f4", copy=False).tobytes())
            else:
                scale = np.max(np.abs(weights), axis=1) / np.float32(127)
                scale[scale == 0] = 1
                q = np.rint(weights / scale[:, None]).clip(-127, 127).astype("i1")
                if not np.isfinite(q * scale[:, None]).all():
                    raise ValueError("Restored weights exceed FP32 range")
                output.extend(q.tobytes())
                output.extend(scale.astype("<f4", copy=False).tobytes())
            output.extend(bias.tobytes())

    prefix = (b"EMRL" if decode else b"EMQ8") + header[4:60]
    crc = zlib.crc32(output, zlib.crc32(prefix))
    destination.write_bytes(prefix + struct.pack("<I", crc) + output)


def quantize(source, destination):
    """Store EMRL matrices as symmetric INT8 rows, retaining FP32 biases."""
    _convert(source, destination, False)


def restore(source, destination):
    """Expand EMQ8 rows into their approximate FP32 values in an EMRL file."""
    _convert(source, destination, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--restore", action="store_true", help="convert EMQ8 back to EMRL")
    args = parser.parse_args()
    try:
        (restore if args.restore else quantize)(args.source, args.destination)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
