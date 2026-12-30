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
    extra = ("refine",) if policy.refinement_steps else ()
    if policy.rank_value:
        extra = ("value_hidden", "value_out")
    for name in LAYERS + extra:
        layer = getattr(policy, name)
        yield layer.weight
        yield layer.bias


def _prefix(policy, count):
    schema = policy.schema
    selector = 2 if policy.refinement_steps else 1
    if policy.relative_rank or policy.rank_value:
        selector = 4 if policy.rank_value else 3
    return PREFIX.pack(
        b"EMRL",
        1,
        selector,
        schema.identifier,
        *schema.dimensions,
        schema.max_peers,
        schema.max_options,
        schema.period_us,
        schema.reset_us,
        count,
        policy.refinement_steps,
        0,
    )


def export_model(policy: Policy, path: str | Path):
    if type(policy) is not Policy:
        raise ValueError("EMRL v1 supports only the reference CfC policies")
    values = np.concatenate(
        [p.detach().cpu().float().numpy().ravel() for p in _parameters(policy)]
    ).astype("<f4", copy=False)
    if values.nbytes > 5_000_000 or not np.isfinite(values).all():
        raise ValueError("Invalid or oversized weights")
    prefix = _prefix(policy, values.size)
    payload = values.tobytes()
    crc = zlib.crc32(payload, zlib.crc32(prefix))
    Path(path).write_bytes(prefix + struct.pack("<I", crc) + payload)


def load_model(path: str | Path, schema: Schema) -> Policy:
    with open(path, "rb") as f:
        header = f.read(64)
        if len(header) != 64:
            raise ValueError("Truncated model header")
        depth = struct.unpack_from("<I", header, 52)[0]
        selector = struct.unpack_from("<I", header, 8)[0]
        policy = Policy(
            schema, refinement_steps=depth, relative_rank=selector == 3, rank_value=selector == 4
        )
        count = sum(p.numel() for p in _parameters(policy))
        if header[:60] != _prefix(policy, count):
            raise ValueError("Unexpected model layout or feature schema")
        data = header + f.read(1 + count * 4)
    if len(data) != 64 + count * 4:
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
