"""Calendar-based review compatible with QuizMe's local daily practice page."""
from __future__ import annotations

import argparse
import errno
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, Sequence

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from langchain_quiz.models import Quiz, QuizQuestion, write_output
from langchain_quiz.study import run_interactive_quiz

FORMAT = "quizme-review/v1"
INTERVALS = (1, 3, 7, 14, 30)
MAX_BYTES = 16 * 1024 * 1024
MAX_QUESTIONS = 10_000


def local_date(text: str) -> date:
    """Use a civil day rather than elapsed hours across a clock change."""
    value = date.fromisoformat(text)
    if value.year < 1000 or text != value.isoformat():
        raise ValueError("Use a calendar date in YYYY-MM-DD format")
    return value


def next_date(day: date, streak: int) -> str:
    days = INTERVALS[min(streak, len(INTERVALS) - 1)]
    try:
        return (day + timedelta(days=days)).isoformat()
    except OverflowError as exc:
        raise ValueError("Return date exceeds the supported calendar") from exc


class Progress(BaseModel):
    seen: int = Field(ge=1, le=1_000_000)
    correct: int = Field(ge=0, le=1_000_000)
    streak: int = Field(ge=0, le=1_000_000)
    last: str
    due: str

    @model_validator(mode="after")
    def consistent(self) -> Progress:
        if (self.streak > self.correct or self.correct > self.seen
                or (self.correct == self.seen and self.streak != self.seen)):
            raise ValueError("Invalid counts in the saved review")
        if self.due != next_date(local_date(self.last), self.streak):
            raise ValueError("Inconsistent return date in the saved review")
        return self


class ReviewQuestion(QuizQuestion):
    review: Progress | None = None

    @model_validator(mode="after")
    def portable(self) -> ReviewQuestion:
        if any(len(text) > 10_000 and len(text.encode("utf-16-le")) > 40_000 for text in
               (self.question, self.explanation, *self.options)):
            raise ValueError("Use at most 20,000 UTF-16 units per field")
        return self

    def record(self, day: date, right: bool) -> None:
        previous = self.review
        if previous and previous.due > day.isoformat():
            raise ValueError("Question already reviewed or not due")
        streak = (previous.streak if previous else 0) + 1 if right else 0
        self.review = Progress(
            seen=(previous.seen if previous else 0) + 1,
            correct=(previous.correct if previous else 0) + int(right),
            streak=streak, last=day.isoformat(), due=next_date(day, streak),
        )


class ReviewDeck(BaseModel):
    format: Literal["quizme-review/v1"] | None = None
    title: str = "Study deck"
    questions: list[ReviewQuestion] = Field(min_length=1, max_length=MAX_QUESTIONS)

    @field_validator("title")
    @classmethod
    def check_title(cls, title: str) -> str:
        if not title.strip() or len(title.encode("utf-16-le")) > 240:
            raise ValueError("Use a short, non-empty deck title")
        return " ".join(title.split())

    @model_validator(mode="after")
    def require_format(self) -> ReviewDeck:
        if self.format is None and any(q.review for q in self.questions):
            raise ValueError("Missing checkpoint format")
        return self

    @classmethod
    def load(cls, path: Path) -> ReviewDeck:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Use a file up to 16 MiB")
        return cls.model_validate_json(raw.removeprefix(b"\xef\xbb\xbf"), strict=True)

    def snapshot(self) -> str:
        self.format = FORMAT
        text = self.model_dump_json(exclude_defaults=True) + "\n"
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise ValueError("Progress would exceed 16 MiB. Use a smaller source deck.")
        return text

    def queue(self, day: date, limit: int) -> tuple[dict, list[int]]:
        """Return all counts, with only the current round of positions."""
        today = day.isoformat()
        due: list[tuple[str, int]] = []
        fresh: list[int] = []
        future = None
        answered = correct = missed = new = 0
        for i, question in enumerate(self.questions):
            review = question.review
            if not review:
                new += 1
                if len(fresh) < limit:
                    fresh.append(i)
                continue
            if review.due <= today:
                due.append((review.due, i))
            elif not future or review.due < future:
                future = review.due
            if review.last == today:
                answered += 1
                correct += int(review.streak > 0)
            missed += int(review.streak == 0)
        due.sort()
        selected = [i for _, i in due[:limit]] + fresh[:max(0, limit - len(due))]
        return {
            "day": today, "total": len(self.questions), "due": len(due), "new": new,
            "ready": len(due) + new, "answered": answered, "correct": correct,
            "missed": missed, "next": future, "round": len(selected),
        }, selected


def command(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="langchain-quiz review",
        description="See due counts or study one round from a QuizMe deck offline.",
    )
    parser.add_argument("deck", type=Path, help="Quiz JSON or a review progress file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Print JSON counts only (default)")
    mode.add_argument("--out", type=Path, help="Study due questions and save progress to a new path")
    parser.add_argument("--as-of", type=local_date, default=date.today(), metavar="YYYY-MM-DD",
                        help="Override the local review day for a reproducible session")
    parser.add_argument("--limit", type=int, default=10, help="Round size from 1 to 100 (default 10)")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be from 1 to 100")
    try:
        deck = ReviewDeck.load(args.deck)
        counts, indices = deck.queue(args.as_of, args.limit)
        if args.out is None:
            print(json.dumps(counts))
            return 0
        if not indices:
            print(f"No questions due. Next return on {counts['next']}. No file written.")
            return 0
        if args.out.exists():
            raise FileExistsError(errno.EEXIST, "File exists", str(args.out))
        quiz = Quiz(questions=[deck.questions[i] for i in indices])
        result = run_interactive_quiz(quiz)
        if not result.completed:
            print("Review interrupted. No progress file written.", file=sys.stderr)
            return 1
        for attempt in result.attempts:
            original = indices[attempt.question_index]
            deck.questions[original].record(args.as_of, attempt.is_correct)
        write_output(args.out, deck.snapshot(), exclusive=True)
        after, _ = deck.queue(args.as_of, args.limit)
        print(f"Saved {args.out}. Remaining today: {after['ready']}. Next return: {after['next']}.")
        return 0
    except ValidationError as exc:
        # Avoid echoing the source text or a long stack of invalid rows.
        first = exc.errors(include_input=False, include_url=False)[0]
        where = ".".join(map(str, first["loc"])) or "deck"
        print(f"Invalid review at {where}: {first['msg']}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid review: {exc}", file=sys.stderr)
        return 1
