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
    if not ((arch in (1, 3) and depth == 0) or (arch == 2 and 1 <= depth <= 4)):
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
    if count != sum(rows * (cols + 1) for rows, cols in shapes):
        raise ValueError("Invalid parameter count")
    return shapes


def _convert(source, destination, decode):
    source, destination = Path(source), Path(destination)
    if destination.exists() and source.samefile(destination):
        raise ValueError("Source and destination must be different files")
    with source.open("rb") as f:
        header = f.read(64)
        shapes = _layout(header, b"EMQ8" if decode else b"EMRL")
        size = sum(rows * (cols + 8 if decode else 4 * (cols + 1)) for rows, cols in shapes)
        payload = f.read(size + 1)
    if len(payload) != size:
        raise ValueError("Unexpected model size")
    if zlib.crc32(payload, zlib.crc32(header[:60])) != struct.unpack_from("<I", header, 60)[0]:
        raise ValueError("Model CRC mismatch")

    offset = 0

    def take(count, dtype="<f4"):
        nonlocal offset
        values = np.frombuffer(payload, dtype, count, offset)
        offset += values.nbytes
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model parameter")
        return values

    output = bytearray()
    with np.errstate(under="ignore", over="ignore"):
        for rows, cols in shapes:
            if decode:
                q = take(rows * cols, "i1").reshape(rows, cols)
                scale = take(rows)
                if (q == -128).any() or (scale <= 0).any():
                    raise ValueError("Invalid INT8 weight or scale")
            else:
                weights = take(rows * cols).reshape(rows, cols)
                scale = np.max(np.abs(weights), axis=1) / np.float32(127)
                scale[scale == 0] = 1
                q = np.rint(weights / scale[:, None]).clip(-127, 127).astype("i1")
            restored = q * scale[:, None]
            if not np.isfinite(restored).all():
                raise ValueError("Restored weights exceed FP32 range")
            if decode:
                output.extend(restored.astype("<f4", copy=False).tobytes())
            else:
                output.extend(q.tobytes())
                output.extend(scale.astype("<f4", copy=False).tobytes())
            output.extend(take(rows).tobytes())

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
