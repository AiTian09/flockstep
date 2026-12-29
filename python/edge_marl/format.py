"""Fixed-layout little-endian EMRL v1. No pickle, graphs, or executable payloads."""

import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from .policy import Policy
from .schema import Schema

PREFIX = struct.Struct("<4sIIQ10I")
LAYERS = ("own", "peer", "option", "trunk", "left", "right", "time_a", "time_b", "score", "out")


def _parameters(policy):
    for name in LAYERS:
        layer = getattr(policy, name)
        yield layer.weight
        yield layer.bias


def _prefix(schema, count):
    return PREFIX.pack(
        b"EMRL",
        1,
        1,
        schema.identifier,
        *schema.dimensions,
        schema.max_peers,
        schema.max_options,
        schema.period_us,
        schema.reset_us,
        count,
        0,
        0,
    )


def export_model(policy: Policy, path: str | Path):
    if type(policy) is not Policy:
        raise ValueError("EMRL v1 supports only the reference CfC actor")
    values = np.concatenate(
        [p.detach().cpu().float().numpy().ravel() for p in _parameters(policy)]
    ).astype("<f4", copy=False)
    if values.nbytes > 5_000_000 or not np.isfinite(values).all():
        raise ValueError("Invalid or oversized weights")
    prefix = _prefix(policy.schema, values.size)
    payload = values.tobytes()
    crc = zlib.crc32(payload, zlib.crc32(prefix))
    Path(path).write_bytes(prefix + struct.pack("<I", crc) + payload)


def load_model(path: str | Path, schema: Schema) -> Policy:
    policy = Policy(schema)
    count = sum(p.numel() for p in _parameters(policy))
    with open(path, "rb") as f:
        data = f.read(65 + count * 4)
    if len(data) != 64 + count * 4 or data[:60] != _prefix(schema, count):
        raise ValueError("Unexpected model layout or feature schema")
    if zlib.crc32(data[64:], zlib.crc32(data[:60])) != struct.unpack_from("<I", data, 60)[0]:
        raise ValueError("Model CRC mismatch")
    values = np.frombuffer(data, "<f4", offset=64).astype(np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite weights")
    offset = 0
    with torch.no_grad():
        for p in _parameters(policy):
            end = offset + p.numel()
            p.copy_(torch.from_numpy(values[offset:end]).reshape_as(p))
            offset = end
    return policy.eval()
