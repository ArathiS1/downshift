"""On-disk cache of replayed model answers, so re-running an analysis doesn't pay for the same calls twice.

Keyed by model + exact messages. Stored as one small JSON file per call under `.downshift-cache/`.
Delete the folder (or pass --no-cache) to force fresh calls, e.g. after a provider updates a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ReplayCache:
    def __init__(self, root: str | Path = ".downshift-cache"):
        self.root = Path(root)
        self.hits = 0
        self.misses = 0

    def _path(self, model: str, messages: list[dict]) -> Path:
        key = hashlib.sha256(json.dumps([model, messages], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h = key.hexdigest()
        return self.root / h[:2] / f"{h}.json"

    def get(self, model: str, messages: list[dict]) -> dict | None:
        p = self._path(model, messages)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                self.hits += 1
                return data
            except (OSError, ValueError):
                pass
        self.misses += 1
        return None

    def put(self, model: str, messages: list[dict], data: dict) -> None:
        p = self._path(model, messages)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
