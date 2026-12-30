"""Small NumPy binding to the shared library. No training dependencies."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from weakref import finalize

import numpy as np

from .schema import Schema

_U32, _U64, _Ptr = ct.c_uint32, ct.c_uint64, ct.c_void_p
_Floats = ct.POINTER(ct.c_float)


class _Config(ct.Structure):
    _fields_ = [
        ("schema", _U64),
        ("dimensions", _U32 * 3),
        ("max_peers", _U32),
        ("max_options", _U32),
        ("period_us", _U32),
        ("reset_us", _U32),
    ]


class _Agent(ct.Structure):
    _fields_ = [("owner", _Ptr), ("slot", _U32), ("generation", _U32)]


class _Set(ct.Structure):
    _fields_ = [
        ("values", _Floats),
        ("ids", ct.POINTER(_U32)),
        ("count", _U32),
        ("width", _U32),
        ("stride", _U32),
    ]


class _Row(ct.Structure):
    _fields_ = [
        ("agent", _Agent),
        ("own", _Floats),
        ("width", _U32),
        ("peers", _Set),
        ("options", _Set),
        ("mask", ct.POINTER(ct.c_uint8)),
    ]


class _Result(ct.Structure):
    _fields_ = [("id", _U32), ("flags", _U32), ("scores", ct.c_float * 32)]


class _State(ct.Structure):
    _fields_ = [("last_us", _U64), ("initialized", _U32), ("hidden", ct.c_float * 128)]


@dataclass
class Observation:
    agent: int
    own: np.ndarray
    peers: np.ndarray
    peer_ids: np.ndarray
    options: np.ndarray
    option_ids: np.ndarray
    legal: np.ndarray


@dataclass
class Decision:
    action: int
    flags: int
    scores: np.ndarray


def _library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    signatures = {
        "em_status_string": (ct.c_char_p, ct.c_int),
        "em_model_load": (ct.c_int, _Ptr, ct.c_size_t, _U64, ct.POINTER(_Ptr)),
        "em_model_free": (None, _Ptr),
        "em_model_config": (ct.POINTER(_Config), _Ptr),
        "em_model_bytes": (ct.c_size_t, _Ptr),
        "em_context_bytes": (ct.c_size_t, _U32),
        "em_context_init": (ct.c_int, _Ptr, ct.c_size_t, _Ptr, _U32, ct.POINTER(_Ptr)),
        "em_context_reset": (None, _Ptr),
        "em_agent_add": (ct.c_int, _Ptr, ct.POINTER(_Agent)),
        "em_agent_reset": (ct.c_int, _Ptr, _Agent),
        "em_agent_read": (ct.c_int, _Ptr, _Agent, ct.POINTER(_State)),
        "em_step": (ct.c_int, _Ptr, _U64, ct.POINTER(_Row), _U32, ct.POINTER(_Result)),
    }
    for name, (restype, *params) in signatures.items():
        func = getattr(lib, name)
        func.restype, func.argtypes = restype, params
    return lib


class _Weights:
    """Child contexts keep the borrowed backbone alive after the base context closes."""

    def __init__(self, lib, handle, base=None):
        self.base = base
        self.handle = handle
        finalize(self, lib.em_model_free, handle)


class Runtime:
    """One single-writer context. Agent indices are zero-based."""

    def __init__(self, library, model, schema: Schema, capacity: int):
        if not 1 <= capacity <= 65535:
            raise ValueError("Invalid context capacity")
        self._lib = _library(library)
        handle = _Ptr()
        with open(model, "rb") as f:
            data = f.read(5_000_065)
        self._check(self._lib.em_model_load(data, len(data), schema.identifier, ct.byref(handle)))
        self._start(_Weights(self._lib, handle), schema, capacity)

    def with_head(self, head, capacity: int):
        """Create an independent context sharing the full model's immutable layers."""
        self._require_open()
        base = self._weights
        if not 1 <= capacity <= 65535:
            raise ValueError("Invalid context capacity")
        load = self._lib.em_model_load_head
        load.argtypes = [_Ptr, _Ptr, ct.c_size_t, ct.POINTER(_Ptr)]
        load.restype = ct.c_int
        with open(head, "rb") as f:
            data = f.read(5_000_065)
        handle = _Ptr()
        self._check(load(base.handle, data, len(data), ct.byref(handle)))
        child = Runtime.__new__(Runtime)
        child._lib = self._lib
        child._start(_Weights(self._lib, handle, base), self.schema, capacity)
        return child

    @property
    def model_bytes(self):
        """Bytes owned by this model, excluding borrowed weights and the context."""
        self._require_open()
        weights = self._weights
        return self._lib.em_model_bytes(weights.handle)

    def _start(self, weights, schema, capacity):
        self._weights, self.schema, self._ctx = weights, schema, _Ptr()
        try:
            config = self._lib.em_model_config(weights.handle).contents
            if (
                tuple(config.dimensions) != schema.dimensions
                or config.max_peers != schema.max_peers
                or config.max_options != schema.max_options
                or config.period_us != schema.period_us
                or config.reset_us != schema.reset_us
            ):
                raise ValueError("Model header does not match the expected schema")
            size = self._lib.em_context_bytes(capacity)
            self._arena = ct.create_string_buffer(size)
            self._check(
                self._lib.em_context_init(
                    self._arena, size, weights.handle, capacity, ct.byref(self._ctx)
                )
            )
            self._agents = (_Agent * capacity)()
            for a in self._agents:
                self._check(self._lib.em_agent_add(self._ctx, ct.byref(a)))
        except Exception:
            self.close()
            raise

    def _check(self, status):
        if status:
            raise ValueError(self._lib.em_status_string(status).decode())

    def close(self):
        if self._weights is not None:
            self._weights, self._ctx = None, _Ptr()
            self._arena = self._agents = None

    def _require_open(self):
        if not self._ctx:
            raise RuntimeError("Closed runtime")

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def _agent(self, index):
        self._require_open()
        if not 0 <= index < len(self._agents):
            raise IndexError("Agent out of range")
        return self._agents[index]

    def reset(self, agent=None):
        self._require_open()
        if agent is None:
            self._lib.em_context_reset(self._ctx)
        else:
            self._check(self._lib.em_agent_reset(self._ctx, self._agent(agent)))

    def state(self, agent):
        s = _State()
        self._check(self._lib.em_agent_read(self._ctx, self._agent(agent), ct.byref(s)))
        return s.last_us if s.initialized else None, np.ctypeslib.as_array(s.hidden).copy()

    def step(self, now_us: int, rows: list[Observation]) -> list[Decision]:
        self._require_open()
        if not 0 <= now_us < 2**64 or not 1 <= len(rows) <= len(self._agents):
            raise ValueError("Invalid timestamp or batch size")
        inputs = (_Row * len(rows))()
        outputs = (_Result * len(rows))()
        buffers = []

        def ptr(array, dtype, shape, scalar):
            data = np.require(array, dtype=dtype, requirements=["C", "A"])
            if data.shape != shape:
                raise ValueError(f"Expected {shape}, received {data.shape}")
            buffers.append(data)
            return data.ctypes.data_as(ct.POINTER(scalar))

        def group(values, keys, dim, capacity):
            n = len(keys)
            ids = np.asarray(keys)
            if n > capacity or (
                n and (ids.dtype.kind not in "iu" or ids.min() < 1 or ids.max() >= 2**32)
            ):
                raise ValueError("Invalid IDs or capacity")
            return _Set(
                ptr(values, np.float32, (n, dim), ct.c_float),
                ptr(ids, np.uint32, (n,), _U32),
                n,
                dim,
                dim,
            )

        own, peer, option = self.schema.dimensions
        for i, r in enumerate(rows):
            if not np.isin(r.legal, [0, 1]).all():
                raise ValueError("Invalid mask")
            inputs[i] = _Row(
                self._agent(r.agent),
                ptr(r.own, np.float32, (own,), ct.c_float),
                own,
                group(r.peers, r.peer_ids, peer, self.schema.max_peers),
                group(r.options, r.option_ids, option, self.schema.max_options - 1),
                ptr(r.legal, np.uint8, (len(r.option_ids),), ct.c_uint8),
            )
        self._check(self._lib.em_step(self._ctx, now_us, inputs, len(rows), outputs))
        return [
            Decision(o.id, o.flags, np.ctypeslib.as_array(o.scores)[: len(r.option_ids) + 1].copy())
            for r, o in zip(rows, outputs)
        ]
