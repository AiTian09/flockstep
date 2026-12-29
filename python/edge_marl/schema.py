"""A versioned, ordered feature contract shared by adapters and model files."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Schema:
    name: str
    own: tuple[str, ...]
    peer: tuple[str, ...]
    option: tuple[str, ...]
    max_peers: int = 8
    max_options: int = 16
    period_us: int = 50_000
    reset_us: int = 400_000

    def __post_init__(self):
        if not self.name or not 0 <= self.max_peers <= 32 or not 1 <= self.max_options <= 32:
            raise ValueError("Invalid name or capacity")
        if not 1 <= self.period_us <= self.reset_us < 2**32:
            raise ValueError("Invalid clock limits")
        for names in (self.own, self.peer, self.option):
            if not 1 <= len(names) <= 256 or len(set(names)) != len(names) or not all(names):
                raise ValueError("Expected 1-256 distinct feature names in each set")
        if self.option[0] != "wait" or len(self.option) < 2:
            raise ValueError("Option column zero is reserved for wait")

    @property
    def identifier(self) -> int:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return int.from_bytes(sha256(raw).digest()[:8], "little")

    @property
    def dimensions(self):
        return len(self.own), len(self.peer), len(self.option)
