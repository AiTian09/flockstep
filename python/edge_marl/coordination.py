"""Resolve one team's simultaneous resource claims using the C runtime."""

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index
from pathlib import Path

_U32 = ct.c_uint32


class _Intent(ct.Structure):
    _fields_ = [
        ("agent_id", _U32),
        ("count", _U32),
        ("action_ids", ct.POINTER(_U32)),
        ("resource_ids", ct.POINTER(_U32)),
        ("scores", ct.POINTER(ct.c_float)),
        ("legal", ct.POINTER(ct.c_uint8)),
    ]


class _Stats(ct.Structure):
    _fields_ = [("retries", _U32), ("initial_conflicts", _U32), ("forced_waits", _U32)]


def _id(value):
    value = index(value)
    if not 0 <= value < 2**32:
        raise ValueError("ID out of range")
    return value


@dataclass
class Intent:
    """One score per local action, with the wait score prepended."""

    agent_id: int
    action_ids: Sequence[int]
    scores: Sequence[float]
    resource_ids: Sequence[int] | None = None
    legal: Sequence[bool] | None = None

    def _pack(self):
        n = len(self.action_ids)
        if n > 31 or len(self.scores) != n + 1:
            raise ValueError("Expected wait followed by at most 31 action scores")
        resources = mask = None
        if self.resource_ids is not None:
            if len(self.resource_ids) != n:
                raise ValueError("Expected one resource ID per action")
            resources = (_U32 * n)(*map(_id, self.resource_ids))
        if self.legal is not None:
            if len(self.legal) != n or any(v not in (0, 1) for v in self.legal):
                raise ValueError("Expected one boolean per action")
            mask = (ct.c_uint8 * n)(*map(int, self.legal))
        return _Intent(
            _id(self.agent_id),
            n,
            (_U32 * n)(*map(_id, self.action_ids)),
            resources,
            (ct.c_float * (n + 1))(*self.scores),
            mask,
        )


@dataclass(frozen=True)
class Resolution:
    actions: tuple[int, ...]
    retries: int
    initial_conflicts: int
    forced_waits: int


class Resolver:
    """Optional host-side arbitration. Each call is independent of agent clocks."""

    def __init__(self, library):
        lib = ct.CDLL(str(Path(library).resolve()))
        self._resolve = lib.em_resolve
        self._resolve.argtypes = [
            ct.POINTER(_Intent),
            _U32,
            _U32,
            ct.POINTER(_U32),
            ct.POINTER(_Stats),
        ]
        self._resolve.restype = ct.c_int
        self._message = lib.em_status_string
        self._message.argtypes = [ct.c_int]
        self._message.restype = ct.c_char_p

    def __call__(self, rows: Sequence[Intent], max_retries: int = 1) -> Resolution:
        n, cap = len(rows), index(max_retries)
        if not 1 <= n <= 64 or not 0 <= cap <= 3:
            raise ValueError("Expected 1–64 agents and 0–3 retries")
        inputs = (_Intent * n)(*(r._pack() for r in rows))
        actions, stats = (_U32 * n)(), _Stats()
        status = self._resolve(inputs, n, cap, actions, ct.byref(stats))
        if status:
            raise ValueError(self._message(status).decode())
        return Resolution(
            tuple(actions), stats.retries, stats.initial_conflicts, stats.forced_waits
        )
