"""Atomic, bounded JSON + raw numeric tensor checkpoints. No executable serialization."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import uuid

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temp.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def registry():
    # Lazy allowlist: the isolated MVR environment need not install AttrSC's NER stack.
    return {"attrsc.cache.entry.AttrPayload", "attrsc.cache.entry.AttributeBucket", "attrsc.cache.entry.CacheEntry",
            "attrsc.decompose.schema.AttrType", "baseline.cache.base.CacheStats",
            "baseline.gencache.program_cache.GenCacheProgram", "benchmarks.lmarena_stream.adapters.mvr.Entry",
            "benchmarks.lmarena_stream.adapters.mvr_replay.AcquiredPair"}


class Codec:
    def __init__(self, directory, *, writing=False, reserve_bytes=15 * 1024**3, max_bytes=4 * 1024**3):
        self.directory, self.writing = Path(directory), writing
        self.reserve, self.maximum = reserve_bytes, max_bytes
        self.arrays = self.directory / "arrays.bin"
        self.handle = self.arrays.open("xb" if writing else "rb")
        self.registry = registry()
        self.array_refs = {}

    def encode(self, value):
        if isinstance(value, Enum):
            return {"@": "enum", "class": type(value).__module__ + "." + type(value).__name__, "value": value.value}
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, (float, np.floating)):
            return float(value) if math.isfinite(value) else {"@": "float", "value": str(float(value))}
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.bool_):
            return bool(value)
        tensor = type(value).__module__.startswith("torch") and hasattr(value, "detach")
        if isinstance(value, np.ndarray) or tensor:
            if id(value) in self.array_refs:
                return self.array_refs[id(value)]
            array = value.detach().cpu().numpy() if tensor else value
            shape = array.shape
            array = np.ascontiguousarray(array)
            if array.dtype.hasobject or array.dtype.kind not in "biuf":
                raise TypeError("only numeric arrays are checkpointable")
            offset = self.handle.tell()
            if offset + array.nbytes > self.maximum or shutil.disk_usage(self.directory).free < self.reserve + array.nbytes:
                raise OSError("checkpoint arrays exceed size/free-disk budget")
            self.handle.write(array.tobytes())
            result = {"@": "tensor" if tensor else "array", "offset": offset,
                      "dtype": array.dtype.str, "shape": list(shape), "bytes": array.nbytes}
            self.array_refs[id(value)] = result
            return result
        if isinstance(value, datetime):
            return {"@": "datetime", "value": value.isoformat()}
        if isinstance(value, SimpleNamespace):
            return {"@": "namespace", "fields": self.encode(vars(value))}
        if is_dataclass(value):
            name = type(value).__module__ + "." + type(value).__name__
            if name not in self.registry:
                raise TypeError(f"unregistered checkpoint class {name}")
            return {"@": "dataclass", "class": name,
                    "fields": self.encode({f.name: getattr(value, f.name) for f in fields(value)})}
        if isinstance(value, dict):
            kind = ("counter" if isinstance(value, Counter) else "ordered" if isinstance(value, OrderedDict)
                    else "defaultdict" if isinstance(value, defaultdict) else "dict")
            factory = None
            if kind == "defaultdict":
                factory = {int: "int", list: "list", set: "set", None: None}[value.default_factory]
            return {"@": kind, "factory": factory, "items": [[self.encode(k), self.encode(v)] for k, v in value.items()]}
        if isinstance(value, (list, tuple, set, frozenset)):
            return {"@": type(value).__name__, "items": [self.encode(v) for v in value]}
        raise TypeError(f"unsupported checkpoint value {type(value)}")

    def decode(self, value):
        if not isinstance(value, dict):
            return value
        kind = value["@"]
        if kind in {"array", "tensor"}:
            dtype, shape = np.dtype(value["dtype"]), tuple(value["shape"])
            if dtype.hasobject or dtype.kind not in "biuf" or any(type(d) is not int or d < 0 for d in shape):
                raise ValueError("invalid checkpoint array")
            size = math.prod(shape) * dtype.itemsize
            offset = value["offset"]
            if size != value["bytes"] or offset < 0 or offset + size > self.arrays.stat().st_size:
                raise ValueError("checkpoint array bounds invalid")
            self.handle.seek(offset)
            array = np.frombuffer(self.handle.read(size), dtype=dtype).reshape(shape).copy()
            if kind == "tensor":
                import torch
                return torch.from_numpy(array)
            return array
        if kind == "float":
            return float(value["value"])
        if kind == "datetime":
            return datetime.fromisoformat(value["value"])
        if kind in {"dataclass", "enum"}:
            import importlib
            if value["class"] not in self.registry:
                raise ValueError("unregistered checkpoint class")
            module, _, name = value["class"].rpartition(".")
            cls = getattr(importlib.import_module(module), name)
            return cls(value["value"]) if kind == "enum" else cls(**self.decode(value["fields"]))
        if kind == "namespace":
            return SimpleNamespace(**self.decode(value["fields"]))
        if kind in {"dict", "ordered", "counter", "defaultdict"}:
            items = [(self.decode(k), self.decode(v)) for k, v in value["items"]]
            if kind == "defaultdict":
                return defaultdict({"int": int, "list": list, "set": set, None: None}[value["factory"]], items)
            return {"dict": dict, "ordered": OrderedDict, "counter": lambda v: Counter(dict(v))}[kind](items)
        return {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[kind](self.decode(v) for v in value["items"])

    def close(self):
        if self.writing:
            self.handle.flush()
            os.fsync(self.handle.fileno())
        self.handle.close()


class CheckpointStore:
    def __init__(self, directory, binding, *, reserve_bytes=15 * 1024**3, max_bytes=4 * 1024**3):
        self.directory, self.binding = Path(directory), binding
        self.reserve, self.maximum = reserve_bytes, max_bytes
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, state):
        if shutil.disk_usage(self.directory).free < self.reserve + 1024**2:
            raise OSError("checkpoint reserve exhausted")
        # The caller holds the trial's exclusive worker lock. These directories
        # can only be leftovers from its earlier interrupted atomic write.
        for abandoned in self.directory.glob(".stage-*"):
            if abandoned.is_dir() and not abandoned.is_symlink():
                shutil.rmtree(abandoned)
        stage = self.directory / (".stage-" + uuid.uuid4().hex)
        stage.mkdir(mode=0o700)
        codec = Codec(stage, writing=True, reserve_bytes=self.reserve, max_bytes=self.maximum)
        try:
            payload = codec.encode(state)
            codec.close()
            text_bytes = len(json.dumps(payload, ensure_ascii=False).encode())
            if text_bytes + (stage / "arrays.bin").stat().st_size > self.maximum:
                raise OSError("checkpoint exceeds total budget")
            if shutil.disk_usage(stage).free < self.reserve + text_bytes:
                raise OSError("checkpoint metadata would breach reserve")
            atomic_json(stage / "state.json", payload)
            atomic_json(stage / "manifest.json", {"schema": 1, "binding": self.binding,
                        "files": {name: {"sha256": digest(stage / name), "bytes": (stage / name).stat().st_size}
                                  for name in ("state.json", "arrays.bin")}})
            name = f"generation-{state['engine']['cursor']:06d}-{uuid.uuid4().hex[:8]}"
            os.replace(stage, self.directory / name)
            atomic_json(self.directory / "current.json", {"generation": name})
            # Keep the current and previous committed generations. Incomplete stages are never loaded.
            generations = sorted(self.directory.glob("generation-*"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            for old in generations[2:]:
                shutil.rmtree(old)
        except Exception:
            if not codec.handle.closed:
                codec.handle.close()
            shutil.rmtree(stage, ignore_errors=True)
            raise

    def load(self):
        pointer = self.directory / "current.json"
        if not pointer.exists():
            return None
        name = json.loads(pointer.read_text())["generation"]
        if Path(name).name != name or not name.startswith("generation-"):
            raise ValueError("invalid checkpoint generation path")
        generation = self.directory / name
        manifest = json.loads((generation / "manifest.json").read_text())
        if manifest["schema"] != 1 or manifest["binding"] != self.binding:
            raise ValueError("checkpoint belongs to another protocol/config/seed/implementation")
        for name in ("state.json", "arrays.bin"):
            path = generation / name
            if path.stat().st_size != manifest["files"][name]["bytes"] or digest(path) != manifest["files"][name]["sha256"]:
                raise ValueError("corrupt checkpoint; refusing silent rollback")
        codec = Codec(generation)
        try:
            return codec.decode(json.loads((generation / "state.json").read_text()))
        finally:
            codec.close()
