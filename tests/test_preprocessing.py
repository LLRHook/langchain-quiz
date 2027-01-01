"""Deterministic offline tests for normalization, bounding, and prompt budgeting."""

from __future__ import annotations

from langchain_quiz.preprocessing import (
    bound_text,
    compute_prompt_plan,
    dedupe_topics,
    estimate_tokens,
    format_web_results,
    normalize_text,
)


def test_normalize_text_cleans_whitespace_and_control_chars() -> None:
    raw = "Line 1\x00   with   spaces  \r\n\r\n\r\n\r\nLine 2\t\t\rLine 3  "
    assert normalize_text(raw) == "Line 1 with spaces\n\nLine 2\nLine 3"


def test_bound_text_preserves_start_middle_and_end_within_cap() -> None:
    head_marker = "ALPHA_INTRO_SECTION."
    mid_marker = "MIDDLE_CORE_CONCEPT."
    tail_marker = "OMEGA_CONCLUSION_SECTION."
    filler = " Filler sentence explaining telescope optics and infrared instruments."
    long_doc = (
        head_marker
        + (filler * 150)
        + " "
        + mid_marker
        + " "
        + (filler * 150)
        + " "
        + tail_marker
    )

    bounded, truncated = bound_text(long_doc, max_chars=1200)
    assert truncated is True
    assert len(bounded) <= 1200
    assert head_marker in bounded
    assert mid_marker in bounded
    assert tail_marker in bounded
    assert "[...]" in bounded


def test_bound_text_returns_unchanged_when_within_limit() -> None:
    short = "Short paragraph about infrared astronomy."
    bounded, truncated = bound_text(short, max_chars=500)
    assert bounded == short
    assert truncated is False


def test_dedupe_topics_clamps_and_deduplicates_case_insensitively() -> None:
    topics = [
        "JWST infrared",
        "  jwst   infrared ",
        "",
        "Lagrange L2",
        "NIRCam",
        "MIRI",
        "Ariane 5",
        "Hubble",
    ]
    assert dedupe_topics(topics, max_topics=3) == ["JWST infrared", "Lagrange L2", "NIRCam"]
    # Hard cap at 5 even if caller asks for more.
    assert len(dedupe_topics(topics, max_topics=10)) == 5


def test_format_web_results_dedupes_urls_and_enforces_char_budgets() -> None:
    results = [
        {"url": "https://example.com/a", "content": "A " * 500},
        {"url": "https://example.com/a", "content": "Duplicate URL should be skipped."},
        {"url": "https://example.com/b", "content": "B " * 500},
        {"url": "javascript:alert(1)", "content": "Invalid URL stripped, content kept if room."},
        {"url": "https://example.com/c", "content": "C " * 500},
    ]
    context, urls = format_web_results(results, max_snippet_chars=200, max_web_chars=450)
    assert len(context) <= 450
    assert urls == ["https://example.com/a", "https://example.com/b"]
    assert "Duplicate URL" not in context
    assert "javascript:alert" not in context


def test_compute_prompt_plan_bounds_large_document_and_scales_ollama_params() -> None:
    large = ("Infrared astronomy observes distant galaxies. " * 3000)
    bounded, plan = compute_prompt_plan(large, num_questions=10, max_input_chars=6000)

    assert plan.truncated is True
    assert len(bounded) <= 6000
    assert plan.bounded_chars == len(bounded)
    assert plan.num_predict == 2800
    assert 4096 <= plan.num_ctx <= 16384
    assert plan.num_ctx >= plan.estimated_prompt_tokens + plan.num_predict
    assert estimate_tokens("") == 0
