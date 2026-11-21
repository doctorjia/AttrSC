"""Feedback-only pair reservoir and fixed, observed-pair stopping partition."""

from dataclasses import dataclass
import hashlib
import random


@dataclass(frozen=True, slots=True)
class AcquiredPair:
    query_id: int
    candidate_id: int
    prompt: str
    candidate_prompt: str
    equivalent: bool
    acquired_position: int

    @property
    def key(self):
        return tuple(sorted((self.query_id, self.candidate_id)))

    @property
    def monitor(self):
        digest = hashlib.sha256(f"{self.key[0]}:{self.key[1]}".encode()).digest()
        return int.from_bytes(digest[:8], "big") % 5 == 0


class PairReservoir:
    def __init__(self, capacity, seed):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("replay capacity must be a positive integer")
        self.capacity = capacity
        self.rng = random.Random(seed)
        self.seen = {}  # Small deduplication ledger; contains no extra QA examples.
        self.items = []

    def add(self, pair):
        if type(pair.equivalent) is not bool or pair.query_id == pair.candidate_id:
            raise ValueError("a real pair requires distinct queries and explicit boolean feedback")
        if pair.key in self.seen:
            if self.seen[pair.key] != pair.equivalent:
                raise ValueError("contradictory feedback for the same unordered pair")
            return False
        self.seen[pair.key] = pair.equivalent
        if len(self.items) < self.capacity:
            self.items.append(pair)
        else:
            slot = self.rng.randrange(len(self.seen))
            if slot < self.capacity:
                self.items[slot] = pair
        return True

    def split(self):
        ordered = sorted(self.items, key=lambda pair: pair.key)
        return tuple(p for p in ordered if not p.monitor), tuple(p for p in ordered if p.monitor)


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    first_update_real_pairs: int = 64
    subsequent_update_new_pairs: int = 256
    replay_capacity_pairs: int = 10000
    batch_size: int = 8
    gradient_accumulation: int = 2
    learning_rate: float = 1e-4
    plateau_patience_epochs: int = 3
    minimum_monitor_loss_improvement: float = 1e-4
    max_epochs_per_update: int = 20
    max_optimizer_steps_per_update: int = 2000
    # Optional trajectory-wide NN budget. Historical runs remain unlimited.
    max_optimizer_steps_per_trajectory: int | None = None

    def __post_init__(self):
        from dataclasses import fields
        import math
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "max_optimizer_steps_per_trajectory":
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError(f"invalid {field.name}")
            elif field.name in {"learning_rate", "minimum_monitor_loss_improvement"}:
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"invalid {field.name}")
            elif type(value) is not int or value < 1:
                raise ValueError(f"invalid {field.name}")

    @classmethod
    def from_protocol(cls, config):
        from dataclasses import fields
        if config.get("precision", "fp32") != "fp32" or config.get("external_validation", False):
            raise ValueError("online MVR requires FP32 and no external validation")
        return cls(**{f.name: config[f.name] for f in fields(cls) if f.name in config})
