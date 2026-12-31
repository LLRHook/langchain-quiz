"""Bounded content-addressed local JSON cache for quizzes and web research."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

CACHE_OWNER = "langchain-quiz"
CACHE_SCHEMA_VERSION = 1
DEFAULT_MAX_ENTRIES = 100
ALLOWED_NAMESPACES = frozenset({"quiz", "web_search"})

_FILENAME_PREFIX = "langchain-quiz_"
_OWNED_FILENAME_RE = re.compile(r"^langchain-quiz_(quiz|web_search)_[0-9a-f]{24}\.json$")


def default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "langchain-quiz"
    return Path.home() / ".cache" / "langchain-quiz"


def _validate_namespace(namespace: str) -> str:
    if not isinstance(namespace, str) or namespace not in ALLOWED_NAMESPACES:
        raise ValueError(
            f"Unsupported or unsafe cache namespace: {namespace!r}. "
            f"Allowed namespaces: {sorted(ALLOWED_NAMESPACES)}"
        )
    return namespace


class QuizCache:
    """Content-addressed disk cache with atomic writes and bounded entry count."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.max_entries = max(1, max_entries)

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        valid_ns = _validate_namespace(namespace)
        canonical = json.dumps(
            {
                "owner": CACHE_OWNER,
                "v": CACHE_SCHEMA_VERSION,
                "ns": valid_ns,
                "payload": payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        return f"{_FILENAME_PREFIX}{valid_ns}_{digest}"

    def _entry_path(self, key: str) -> Path:
        filename = f"{key}.json"
        if _OWNED_FILENAME_RE.fullmatch(filename) is None:
            raise ValueError(f"Unsafe cache entry filename: {filename!r}")
        return self.cache_dir / filename

    @staticmethod
    def _read_owned_envelope(path: Path, *, expected_namespace: str) -> dict[str, Any] | None:
        try:
            if path.is_symlink() or not path.is_file():
                return None
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

        if not isinstance(data, dict):
            return None
        if data.get("owner") != CACHE_OWNER:
            return None
        if data.get("version") != CACHE_SCHEMA_VERSION:
            return None
        if data.get("namespace") != expected_namespace:
            return None
        value = data.get("value")
        if not isinstance(value, dict):
            return None
        return data

    def get(self, namespace: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        valid_ns = _validate_namespace(namespace)
        key = self.make_key(valid_ns, payload)
        path = self._entry_path(key)
        envelope = self._read_owned_envelope(path, expected_namespace=valid_ns)
        if envelope is None:
            return None
        return envelope["value"]

    def set(self, namespace: str, payload: dict[str, Any], value: dict[str, Any]) -> Path:
        valid_ns = _validate_namespace(namespace)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self.make_key(valid_ns, payload)
        target = self._entry_path(key)
        envelope = {
            "owner": CACHE_OWNER,
            "version": CACHE_SCHEMA_VERSION,
            "namespace": valid_ns,
            "value": value,
        }
        serialized = json.dumps(envelope, indent=2, ensure_ascii=False) + "\n"

        fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=str(self.cache_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        self._evict_if_needed(keep=target)
        return target

    def _evict_if_needed(self, *, keep: Path | None = None) -> None:
        try:
            candidates = list(self.cache_dir.iterdir())
        except OSError:
            return

        owned_entries: list[tuple[bool, float, str, Path]] = []
        for entry in candidates:
            match = _OWNED_FILENAME_RE.fullmatch(entry.name)
            if match is None:
                continue
            expected_ns = match.group(1)
            if self._read_owned_envelope(entry, expected_namespace=expected_ns) is None:
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            is_keep = keep is not None and entry == keep
            owned_entries.append((is_keep, mtime, entry.name, entry))

        if len(owned_entries) <= self.max_entries:
            return

        owned_entries.sort(key=lambda item: (item[0], item[1], item[2]))
        excess = len(owned_entries) - self.max_entries
        for _, _, _, stale in owned_entries[:excess]:
            try:
                stale.unlink()
            except OSError:
                pass
