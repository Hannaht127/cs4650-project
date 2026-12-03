"""JSONL helpers (owned by Person 1). UTF-8, ensure_ascii=False, one object per line."""

import json
from pathlib import Path
from typing import Iterable, Mapping, Union

PathLike = Union[str, Path]


def read_jsonl(path: PathLike) -> list:
    """Read a JSONL file into a list of dicts. Blank lines are skipped."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({e})") from e
    return records


def write_jsonl(path: PathLike, records: Iterable[Mapping]) -> int:
    """Write records to `path`, replacing it. Creates parent dirs. Returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: PathLike, records: Union[Mapping, Iterable[Mapping]]) -> int:
    """Append one record (a dict) or many records to `path`. Returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(records, Mapping):
        records = [records]
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
    return n
