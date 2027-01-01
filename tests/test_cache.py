"""Deterministic offline tests for the content-addressed QuizCache."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from langchain_quiz.cache import CACHE_OWNER, CACHE_SCHEMA_VERSION, QuizCache


def test_cache_hit_miss_and_key_sensitivity(tmp_path) -> None:
    cache = QuizCache(tmp_path / "cache")
    payload_a = {"text": "JWST", "model": "llama3.1", "num_questions": 5, "difficulty": "medium"}
    payload_b = {"text": "JWST", "model": "llama3.1", "num_questions": 5, "difficulty": "hard"}

    assert cache.get("quiz", payload_a) is None
    entry = cache.set("quiz", payload_a, {"questions": [{"q": 1}]})
    assert entry.name.startswith("langchain-quiz_quiz_")

    assert cache.get("quiz", payload_a) == {"questions": [{"q": 1}]}
    assert cache.get("quiz", payload_b) is None
    assert cache.get("web_search", payload_a) is None


@pytest.mark.parametrize(
    "bad_namespace",
    [
        "",
        "..",
        "../quiz",
        "quiz/sub",
        "quiz\\sub",
        "C:quiz",
        "quiz\x00evil",
        "other",
        "quiz.json",
    ],
)
def test_cache_disallows_path_like_or_unknown_namespaces(tmp_path, bad_namespace: str) -> None:
    cache = QuizCache(tmp_path / "cache")
    with pytest.raises(ValueError):
        cache.make_key(bad_namespace, {"a": 1})
    with pytest.raises(ValueError):
        cache.get(bad_namespace, {"a": 1})
    with pytest.raises(ValueError):
        cache.set(bad_namespace, {"a": 1}, {"v": 1})


def test_cache_treats_corrupt_json_utf8_wrong_envelope_and_disappearing_files_as_misses(
    tmp_path, monkeypatch
) -> None:
    cache = QuizCache(tmp_path / "cache")

    # Corrupt JSON
    p_json = cache.set("quiz", {"case": "bad_json"}, {"ok": True})
    p_json.write_text("{not valid json", encoding="utf-8")
    assert cache.get("quiz", {"case": "bad_json"}) is None

    # Corrupt UTF-8 bytes
    p_utf8 = cache.set("quiz", {"case": "bad_utf8"}, {"ok": True})
    p_utf8.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")
    assert cache.get("quiz", {"case": "bad_utf8"}) is None

    # Wrong owner / mismatched namespace envelope
    p_foreign = cache.set("quiz", {"case": "foreign"}, {"ok": True})
    p_foreign.write_text(
        json.dumps({"owner": "other-tool", "version": CACHE_SCHEMA_VERSION, "namespace": "quiz", "value": {"ok": True}}),
        encoding="utf-8",
    )
    assert cache.get("quiz", {"case": "foreign"}) is None

    p_wrong_ns = cache.set("quiz", {"case": "wrong_ns"}, {"ok": True})
    p_wrong_ns.write_text(
        json.dumps({"owner": CACHE_OWNER, "version": CACHE_SCHEMA_VERSION, "namespace": "web_search", "value": {"ok": True}}),
        encoding="utf-8",
    )
    assert cache.get("quiz", {"case": "wrong_ns"}) is None

    # File disappearing between existence check and read_text
    cache.set("quiz", {"case": "vanish"}, {"ok": True})
    orig_read_text = Path.read_text

    def _vanishing_read_text(self: Path, *args, **kwargs):
        if self.name.startswith("langchain-quiz_quiz_"):
            raise FileNotFoundError(self)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _vanishing_read_text)
    assert cache.get("quiz", {"case": "vanish"}) is None


def test_cache_eviction_preserves_unrelated_files_spoofed_files_and_directories(tmp_path) -> None:
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()

    # Unrelated user JSON & text files with very old mtimes
    unrelated_json = shared_dir / "settings.json"
    unrelated_json.write_text('{"theme": "dark"}\n', encoding="utf-8")
    os.utime(unrelated_json, (100, 100))

    saved_quiz_json = shared_dir / "jwst_quiz.json"
    saved_quiz_json.write_text('{"questions": []}\n', encoding="utf-8")
    os.utime(saved_quiz_json, (110, 110))

    unrelated_txt = shared_dir / "notes.txt"
    unrelated_txt.write_text("keep me\n", encoding="utf-8")
    os.utime(unrelated_txt, (120, 120))

    # Unrelated directory AND a directory mimicking an owned cache filename
    unrelated_dir = shared_dir / "subdir"
    unrelated_dir.mkdir()
    (unrelated_dir / "nested.json").write_text('{"nested": true}\n', encoding="utf-8")
    os.utime(unrelated_dir, (130, 130))

    spoof_dir = shared_dir / "langchain-quiz_quiz_0123456789abcdef01234567.json"
    spoof_dir.mkdir()
    os.utime(spoof_dir, (140, 140))

    # File matching exact owned naming pattern, but missing owned envelope
    spoof_json = shared_dir / "langchain-quiz_quiz_fedcba9876543210fedcba98.json"
    spoof_json.write_text('{"version": 1, "value": {"foreign": true}}\n', encoding="utf-8")
    os.utime(spoof_json, (150, 150))

    # File matching exact owned naming pattern, but containing invalid UTF-8
    spoof_corrupt = shared_dir / "langchain-quiz_web_search_aaaaaaaaaaaaaaaaaaaaaaaa.json"
    spoof_corrupt.write_bytes(b"\xff\xfe\xfd")
    os.utime(spoof_corrupt, (160, 160))

    cache = QuizCache(shared_dir, max_entries=2)
    p1 = cache.set("quiz", {"id": 1}, {"v": 1})
    os.utime(p1, (1000, 1000))
    p2 = cache.set("web_search", {"id": 2}, {"v": 2})
    os.utime(p2, (2000, 2000))
    time.sleep(0.01)
    p3 = cache.set("quiz", {"id": 3}, {"v": 3})

    # Only oldest genuine owned cache file (p1) is evicted.
    assert not p1.exists()
    assert p2.exists()
    assert p3.exists()

    # All unrelated files, spoofed files, and directories remain untouched.
    assert unrelated_json.read_text(encoding="utf-8") == '{"theme": "dark"}\n'
    assert saved_quiz_json.read_text(encoding="utf-8") == '{"questions": []}\n'
    assert unrelated_txt.read_text(encoding="utf-8") == "keep me\n"
    assert unrelated_dir.is_dir() and (unrelated_dir / "nested.json").is_file()
    assert spoof_dir.is_dir()
    assert spoof_json.is_file()
    assert spoof_corrupt.is_file()


def test_eviction_tolerates_file_disappearing_during_stat(tmp_path, monkeypatch) -> None:
    cache = QuizCache(tmp_path / "cache", max_entries=1)
    p1 = cache.set("quiz", {"id": 1}, {"v": 1})
    os.utime(p1, (1000, 1000))

    orig_stat = Path.stat
    called = {"raised": False}

    def _flaky_stat(self: Path, *args, **kwargs):
        if self == p1 and not called["raised"]:
            called["raised"] = True
            raise FileNotFoundError(self)
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _flaky_stat)
    p2 = cache.set("quiz", {"id": 2}, {"v": 2})
    assert p2.exists()
