"""Deterministic text normalization, document bounding, and token/context planning."""

from __future__ import annotations

import math
import re
from typing import Any
from urllib.parse import urlparse

from langchain_quiz.models import PromptPlan

MIN_INPUT_CHARS = 50
DEFAULT_MAX_INPUT_CHARS = 12_000
HARD_MAX_INPUT_CHARS = 48_000

DEFAULT_MAX_TOPIC_CHARS = 4_000

MIN_QUESTIONS = 1
DEFAULT_QUESTIONS = 5
MAX_QUESTIONS = 25

DEFAULT_MAX_TOPICS = 3
HARD_MAX_TOPICS = 5

DEFAULT_MAX_SNIPPET_CHARS = 600
DEFAULT_MAX_WEB_CHARS = 3_000
HARD_MAX_WEB_CHARS = 12_000

DEFAULT_TIMEOUT_SECONDS = 120.0

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def normalize_text(text: str) -> str:
    """Normalize line endings, strip control chars, and collapse noisy whitespace."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_RE.sub("", cleaned)
    cleaned = _TRAILING_WS_RE.sub("\n", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _trim_boundary(text: str, limit: int) -> str:
    """Trim `text` to at most `limit` characters, preferring sentence or word boundaries."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]

    window = text[: limit - 3]
    # Prefer cutting at sentence boundary in the latter 40% of the window.
    min_cut = int(len(window) * 0.6)
    for sep in (". ", "! ", "? ", "\n"):
        pos = window.rfind(sep, min_cut)
        if pos != -1:
            end = pos + (0 if sep == "\n" else 1)
            return window[:end].rstrip() + "..."

    # Fall back to word boundary.
    space_pos = window.rfind(" ", min_cut)
    if space_pos != -1:
        return window[:space_pos].rstrip() + "..."
    return window.rstrip() + "..."


def bound_text(text: str, max_chars: int = DEFAULT_MAX_INPUT_CHARS) -> tuple[str, bool]:
    """Bound long source text while preserving start, middle, and end coverage.

    Returns `(bounded_text, was_truncated)`.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if len(text) <= max_chars:
        return text, False

    marker = "\n\n[...]\n\n"
    if max_chars < 200:
        return _trim_boundary(text, max_chars), True

    usable = max_chars - 2 * len(marker)
    head_budget = int(usable * 0.45)
    mid_budget = int(usable * 0.30)
    tail_budget = usable - head_budget - mid_budget

    head = _trim_boundary(text[: head_budget + 200], head_budget)

    # Sample middle slice centered around the midpoint of the document.
    mid_center = len(text) // 2
    mid_start = max(len(head), mid_center - mid_budget // 2)
    # Snap mid_start forward to the next word boundary if inside a word.
    if mid_start > 0 and mid_start < len(text) and not text[mid_start - 1].isspace():
        next_space = text.find(" ", mid_start, min(len(text), mid_start + 80))
        if next_space != -1:
            mid_start = next_space + 1
    mid_raw = text[mid_start : mid_start + mid_budget + 200].lstrip()
    middle = _trim_boundary(mid_raw, mid_budget)

    tail_start = max(mid_start + len(middle), len(text) - tail_budget)
    if tail_start > 0 and tail_start < len(text) and not text[tail_start - 1].isspace():
        next_space = text.find(" ", tail_start, min(len(text), tail_start + 80))
        if next_space != -1:
            tail_start = next_space + 1
    tail = text[tail_start:].strip()
    if len(tail) > tail_budget:
        tail = _trim_boundary(tail, tail_budget)

    parts = [p for p in (head, middle, tail) if p]
    combined = marker.join(parts)
    if len(combined) > max_chars:
        combined = _trim_boundary(combined, max_chars)
    return combined, True


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token count estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def dedupe_topics(topics: list[str], max_topics: int = DEFAULT_MAX_TOPICS) -> list[str]:
    """Normalize, deduplicate (case-insensitive), and clamp extracted search topics."""
    limit = max(0, min(max_topics, HARD_MAX_TOPICS))
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in topics:
        topic = " ".join(raw.split()).strip(" -•*\"'")
        if not topic:
            continue
        # Keep queries concise for search APIs.
        if len(topic) > 120:
            topic = _trim_boundary(topic, 120)
        key = topic.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(topic)
            if len(cleaned) >= limit:
                break
    return cleaned


def _valid_http_url(url: str) -> str:
    candidate = url.strip()
    parsed = urlparse(candidate)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return candidate
    return ""


def format_web_results(
    results: list[dict[str, Any]],
    *,
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_web_chars: int = DEFAULT_MAX_WEB_CHARS,
) -> tuple[str, list[str]]:
    """Deduplicate web results by URL and cap snippet & total context lengths.

    Returns `(formatted_context, verified_urls)`.
    """
    if max_web_chars <= 0:
        return "", []

    parts: list[str] = []
    verified_urls: list[str] = []
    seen_urls: set[str] = set()
    used_chars = 0

    for item in results:
        if not isinstance(item, dict):
            continue
        url = _valid_http_url(str(item.get("url", "")))
        raw_content = normalize_text(str(item.get("content", "")))
        if not raw_content:
            continue
        if url:
            if url in seen_urls:
                continue
            seen_urls.add(url)

        snippet = _trim_boundary(raw_content, max_snippet_chars)
        header = f"[Source: {url}]\n" if url else ""
        block = f"{header}{snippet}"
        sep_len = 2 if parts else 0

        if used_chars + sep_len + len(block) > max_web_chars:
            remaining = max_web_chars - used_chars - sep_len - len(header)
            if remaining < 80:
                break
            block = f"{header}{_trim_boundary(snippet, remaining)}"

        parts.append(block)
        if url:
            verified_urls.append(url)
        used_chars += sep_len + len(block)
        if used_chars >= max_web_chars:
            break

    return "\n\n".join(parts), verified_urls


def compute_prompt_plan(
    raw_text: str,
    *,
    num_questions: int = DEFAULT_QUESTIONS,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
    web_context: str = "",
    system_prompt_chars: int = 450,
    prompt_overhead_chars: int = 200,
) -> tuple[str, PromptPlan]:
    """Normalize and bound source text and compute safe Ollama token/context bounds."""
    normalized = normalize_text(raw_text)
    bounded, truncated = bound_text(normalized, max_chars=max_input_chars)

    prompt_chars = system_prompt_chars + prompt_overhead_chars + len(bounded) + len(web_context)
    est_prompt_tokens = estimate_tokens("x" * prompt_chars)

    # Scale output budget proportionally to requested questions with sane floor/ceiling.
    num_predict = min(4096, max(512, num_questions * 280))

    # Ensure context window fits prompt + generation + safety headroom, rounded to 512.
    needed_ctx = est_prompt_tokens + num_predict + 512
    rounded_ctx = int(math.ceil(needed_ctx / 512) * 512)
    num_ctx = min(16384, max(4096, rounded_ctx))

    plan = PromptPlan(
        original_chars=len(raw_text),
        normalized_chars=len(normalized),
        bounded_chars=len(bounded),
        truncated=truncated,
        web_context_chars=len(web_context),
        prompt_chars=prompt_chars,
        estimated_prompt_tokens=est_prompt_tokens,
        num_questions=num_questions,
        num_predict=num_predict,
        num_ctx=num_ctx,
    )
    return bounded, plan
