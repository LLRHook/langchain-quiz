"""Deterministic offline tests for quiz schemas, shuffling, persistence, and exports."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from langchain_quiz.models import (
    Quiz,
    QuizQuestion,
    export_anki_tsv,
    export_markdown,
    load_quiz,
    save_quiz,
)


def _sample_quiz() -> Quiz:
    return Quiz(
        questions=[
            QuizQuestion(
                question="What is the primary mirror of the JWST made of?",
                options=["Aluminum", "Gold-plated beryllium", "Glass", "Carbon fiber"],
                correct_index=1,
                explanation="JWST uses 18 hexagonal gold-plated beryllium segments.",
                sources=["https://example.com/jwst", "https://example.com/jwst", "not-a-url"],
            ),
            QuizQuestion(
                question="Where does JWST orbit?",
                options=["Low Earth Orbit", "Sun-Earth L2", "Geostationary Orbit", "Lunar Orbit"],
                correct_index=1,
                explanation="JWST orbits the Sun-Earth L2 point ~1.5M km from Earth.",
                sources=["https://example.com/l2"],
            ),
        ]
    )


def test_question_rejects_blank_and_duplicate_options() -> None:
    with pytest.raises(ValidationError):
        QuizQuestion(
            question="   ",
            options=["A", "B", "C", "D"],
            correct_index=0,
            explanation="Valid explanation.",
        )

    with pytest.raises(ValidationError):
        QuizQuestion(
            question="Valid question?",
            options=["Mirror", "mirror ", "Lens", "Prism"],
            correct_index=0,
            explanation="Duplicate options must fail validation.",
        )

    with pytest.raises(ValidationError):
        QuizQuestion(
            question="Valid question?",
            options=["A", " ", "C", "D"],
            correct_index=0,
            explanation="Blank option must fail validation.",
        )


def test_quiz_rejects_empty_questions_list() -> None:
    with pytest.raises(ValidationError):
        Quiz(questions=[])


def test_sources_are_deduplicated_and_sanitized_against_allowed_urls() -> None:
    quiz = _sample_quiz()
    assert quiz.questions[0].sources == ["https://example.com/jwst"]

    sanitized = quiz.sanitize_sources(["https://example.com/jwst"])
    assert sanitized.questions[0].sources == ["https://example.com/jwst"]
    assert sanitized.questions[1].sources == []


def test_shuffled_remaps_correct_index_deterministically() -> None:
    quiz = _sample_quiz()
    expected_answers = {q.question: q.options[q.correct_index] for q in quiz.questions}

    shuffled_a = quiz.shuffled(seed=123)
    shuffled_b = quiz.shuffled(seed=123)

    assert shuffled_a.model_dump() == shuffled_b.model_dump()
    for q in shuffled_a.questions:
        assert q.options[q.correct_index] == expected_answers[q.question]


def test_save_and_load_quiz_utf8_roundtrip(tmp_path) -> None:
    quiz = _sample_quiz()
    target = tmp_path / "nested" / "jwst.json"
    save_quiz(quiz, target)
    loaded = load_quiz(target)
    assert loaded.model_dump() == quiz.model_dump()


def test_export_markdown_and_anki_tsv() -> None:
    quiz = _sample_quiz()

    md = export_markdown(quiz, include_answers=True, title="JWST Study Sheet")
    assert "# JWST Study Sheet" in md
    assert "## Answer Key" in md
    assert "**B) Gold-plated beryllium**" in md
    assert "https://example.com/jwst" in md

    md_no_key = export_markdown(quiz, include_answers=False)
    assert "## Answer Key" not in md_no_key

    tsv = export_anki_tsv(quiz)
    rows = [line for line in tsv.splitlines() if line]
    assert len(rows) == 2
    for row in rows:
        front, back = row.split("\t")
        assert "A)" in front and "D)" in front
        assert "<b>" in back
