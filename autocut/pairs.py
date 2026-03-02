from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(slots=True)
class Pair:
    id: int
    live: str
    edited: str


def load_pairs(path: str | Path) -> list[Pair]:
    src = Path(path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    items = payload.get("pairs", [])
    return [Pair(id=int(x["id"]), live=x["live"], edited=x["edited"]) for x in items]


def pair_raw_dir(root: str | Path, pair_id: int) -> Path:
    return Path(root) / f"{pair_id:03d}"


def pair_proc_dir(root: str | Path, pair_id: int) -> Path:
    return Path(root) / f"{pair_id:03d}"


def iter_pair_ids(pairs: Iterable[Pair]) -> list[int]:
    return [p.id for p in pairs]
