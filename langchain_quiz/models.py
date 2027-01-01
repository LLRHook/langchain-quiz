"""Validated data schemas, serialization, and study export helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

OPTION_LETTERS = ("A", "B", "C", "D")


def _clean_url(url: str) -> str | None:
    candidate = url.strip()
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return candidate


class QuizQuestion(BaseModel):
    question: str = Field(description="The quiz question")
    options: list[str] = Field(description="Four answer choices", min_length=4, max_length=4)
    correct_index: int = Field(description="Index (0-3) of the correct answer", ge=0, le=3)
    explanation: str = Field(description="Brief explanation of why the correct answer is right")
    sources: list[str] = Field(
        default_factory=list,
        description="URLs of web sources that informed this question",
    )

    @field_validator("question", "explanation")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned

    @field_validator("options")
    @classmethod
    def _validate_options(cls, values: list[str]) -> list[str]:
        if len(values) != 4:
            raise ValueError("Exactly 4 options are required")
        cleaned = [" ".join(opt.split()) for opt in values]
        if any(not opt for opt in cleaned):
            raise ValueError("Options must not be empty")
        seen: set[str] = set()
        for opt in cleaned:
            key = opt.casefold()
            if key in seen:
                raise ValueError("Options must be distinct")
            seen.add(key)
        return cleaned

    @field_validator("sources")
    @classmethod
    def _validate_sources(cls, values: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for raw in values:
            cleaned = _clean_url(raw)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        return deduped

    def shuffled_options(self, rng: random.Random) -> QuizQuestion:
        """Return a copy with answer choices shuffled and correct_index remapped."""
        indexed = list(enumerate(self.options))
        rng.shuffle(indexed)
        new_options = [text for _, text in indexed]
        new_correct = next(
            new_idx for new_idx, (old_idx, _) in enumerate(indexed) if old_idx == self.correct_index
        )
        return self.model_copy(update={"options": new_options, "correct_index": new_correct})


class Quiz(BaseModel):
    questions: list[QuizQuestion] = Field(
        description="List of quiz questions",
        min_length=1,
    )

    def sanitize_sources(self, allowed_urls: Iterable[str] | None) -> Quiz:
        """Restrict question sources to URLs actually retrieved during web search."""
        if allowed_urls is None:
            return self
        allowed = {url for raw in allowed_urls if (url := _clean_url(raw))}
        updated = [
            q.model_copy(update={"sources": [url for url in q.sources if url in allowed]})
            for q in self.questions
        ]
        return self.model_copy(update={"questions": updated})

    def trim_questions(self, limit: int) -> Quiz:
        """Ensure the quiz contains at most `limit` questions."""
        if limit < 1 or len(self.questions) <= limit:
            return self
        return self.model_copy(update={"questions": self.questions[:limit]})

    def shuffled(
        self,
        seed: int | None = None,
        *,
        shuffle_questions: bool = True,
        shuffle_options: bool = True,
    ) -> Quiz:
        """Return a shuffled copy of the quiz with remapped answer indices."""
        rng = random.Random(seed)
        questions = list(self.questions)
        if shuffle_questions:
            rng.shuffle(questions)
        if shuffle_options:
            questions = [q.shuffled_options(rng) for q in questions]
        return self.model_copy(update={"questions": questions})


class TopicList(BaseModel):
    topics: list[str] = Field(description="Key topics or claims to search for")


class PromptPlan(BaseModel):
    original_chars: int
    normalized_chars: int
    bounded_chars: int
    truncated: bool
    web_context_chars: int
    prompt_chars: int
    estimated_prompt_tokens: int
    num_questions: int
    num_predict: int
    num_ctx: int


class StudyAttempt(BaseModel):
    question_index: int
    question: str
    chosen_index: int
    correct_index: int
    is_correct: bool
    round_number: int = 1


class StudySessionResult(BaseModel):
    total_questions: int
    answered: int
    initial_correct: int
    final_correct: int
    rounds_completed: int
    completed: bool
    missed_indices: list[int] = Field(default_factory=list)
    attempts: list[StudyAttempt] = Field(default_factory=list)

    @property
    def score_percent(self) -> int:
        if self.total_questions <= 0:
            return 0
        return round(self.final_correct / self.total_questions * 100)


def write_output(path: str | Path, text: str, *, exclusive: bool) -> Path:
    """Create a new study output or use the legacy export's replace behavior."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive open protects even if a file appeared while the user was answering.
    stream = target.open("x" if exclusive else "w", encoding="utf-8")
    try:
        with stream:
            stream.write(text)
    except (OSError, KeyboardInterrupt):
        if exclusive:
            target.unlink(missing_ok=True)
        raise
    return target


def save_quiz(quiz: Quiz, path: str | Path, *, exclusive: bool = False) -> Path:
    """Write a Quiz to disk as formatted UTF-8 JSON."""
    return write_output(path, quiz.model_dump_json(indent=2) + "\n", exclusive=exclusive)


def load_quiz(path: str | Path, *, strict: bool = False) -> Quiz:
    """Load and validate a Quiz from a UTF-8 JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw)
    return Quiz.model_validate(data, strict=strict)


def export_markdown(quiz: Quiz, *, include_answers: bool = True, title: str = "Study Quiz") -> str:
    """Render a Quiz as a reusable Markdown study worksheet with optional answer key."""
    lines = [f"# {title}", ""]
    for idx, q in enumerate(quiz.questions, start=1):
        lines.append(f"## Question {idx}")
        lines.append("")
        lines.append(q.question)
        lines.append("")
        for opt_idx, option in enumerate(q.options):
            lines.append(f"- **{OPTION_LETTERS[opt_idx]}.** {option}")
        lines.append("")

    if include_answers:
        lines.append("---")
        lines.append("")
        lines.append("## Answer Key")
        lines.append("")
        for idx, q in enumerate(quiz.questions, start=1):
            letter = OPTION_LETTERS[q.correct_index]
            answer_text = q.options[q.correct_index]
            lines.append(f"{idx}. **{letter}) {answer_text}** — {q.explanation}")
            if q.sources:
                sources_str = ", ".join(q.sources)
                lines.append(f"   - Sources: {sources_str}")
        lines.append("")

    return "\n".join(lines)


def _escape_tsv(text: str) -> str:
    return " ".join(text.replace("\t", " ").splitlines()).strip()


def export_anki_tsv(quiz: Quiz) -> str:
    """Render a Quiz as a two-column Front<TAB>Back TSV deck for Anki import."""
    rows: list[str] = []
    for q in quiz.questions:
        choices = "<br>".join(
            f"{OPTION_LETTERS[idx]}) {_escape_tsv(opt)}" for idx, opt in enumerate(q.options)
        )
        front = f"{_escape_tsv(q.question)}<br><br>{choices}"
        correct_letter = OPTION_LETTERS[q.correct_index]
        correct_text = _escape_tsv(q.options[q.correct_index])
        back = f"<b>{correct_letter}) {correct_text}</b><br><br>{_escape_tsv(q.explanation)}"
        if q.sources:
            src_html = "<br>".join(_escape_tsv(url) for url in q.sources)
            back += f"<br><br>Sources:<br>{src_html}"
        rows.append(f"{front}\t{back}")
    return "\n".join(rows) + ("\n" if rows else "")
