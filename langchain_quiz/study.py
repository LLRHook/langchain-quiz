"""Interactive offline study runner with shuffle, missed-question retry, and scoring."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, TextIO

from langchain_quiz.models import OPTION_LETTERS, Quiz, StudyAttempt, StudySessionResult

_DIGIT_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}


def _parse_choice(raw: str) -> str | None:
    cleaned = raw.strip().upper()
    if cleaned in ("Q", "QUIT", "EXIT"):
        return "Q"
    if cleaned in OPTION_LETTERS:
        return cleaned
    return _DIGIT_TO_LETTER.get(cleaned)


def run_interactive_quiz(
    quiz: Quiz,
    *,
    shuffle: bool = False,
    seed: int | None = None,
    retry_missed: bool = False,
    input_fn: Callable[[str], str] = input,
    output_stream: TextIO | None = None,
) -> StudySessionResult:
    """Run an interactive terminal study session over a Quiz."""
    out = output_stream if output_stream is not None else sys.stdout
    active_quiz = quiz.shuffled(seed=seed) if shuffle else quiz
    total = len(active_quiz.questions)

    if total == 0:
        print("No questions available to study.", file=out)
        return StudySessionResult(
            total_questions=0,
            answered=0,
            initial_correct=0,
            final_correct=0,
            rounds_completed=0,
            completed=True,
        )

    print(f"\n{'=' * 50}", file=out)
    print(f"  Quiz: {total} questions (enter A-D, 1-4, or Q to quit)", file=out)
    print(f"{'=' * 50}\n", file=out)

    attempts: list[StudyAttempt] = []
    mastered: set[int] = set()
    initial_correct = 0
    answered_initial = 0
    round_indices = list(range(total))
    round_number = 1
    aborted = False

    while round_indices:
        if round_number > 1:
            print(f"\n{'=' * 50}", file=out)
            print(
                f"  Review Round {round_number}: retrying {len(round_indices)} missed question(s)",
                file=out,
            )
            print(f"{'=' * 50}\n", file=out)

        next_missed: list[int] = []
        round_total = len(round_indices)

        for pos, q_idx in enumerate(round_indices, start=1):
            q = active_quiz.questions[q_idx]
            print(f"Question {pos}/{round_total}", file=out)
            print(f"  {q.question}\n", file=out)

            for opt_idx, option in enumerate(q.options):
                print(f"    {OPTION_LETTERS[opt_idx]}) {option}", file=out)

            parsed: str | None = None
            while parsed is None:
                try:
                    raw_answer = input_fn("\nYour answer (A/B/C/D or Q to quit): ")
                except (EOFError, KeyboardInterrupt):
                    print("\nSession ended early.", file=out)
                    aborted = True
                    break
                parsed = _parse_choice(raw_answer)
                if parsed is None:
                    print("  Invalid input. Enter A, B, C, D (or 1-4, Q to quit).", file=out)

            if aborted or parsed == "Q":
                aborted = True
                break

            chosen = OPTION_LETTERS.index(parsed)
            correct = q.correct_index
            is_correct = chosen == correct

            if round_number == 1:
                answered_initial += 1
                if is_correct:
                    initial_correct += 1

            attempts.append(
                StudyAttempt(
                    question_index=q_idx,
                    question=q.question,
                    chosen_index=chosen,
                    correct_index=correct,
                    is_correct=is_correct,
                    round_number=round_number,
                )
            )

            if is_correct:
                print(f"  Correct! {OPTION_LETTERS[correct]}) {q.options[correct]}", file=out)
                mastered.add(q_idx)
            else:
                print(f"  Wrong. You chose {OPTION_LETTERS[chosen]}) {q.options[chosen]}", file=out)
                print(
                    f"  Correct answer: {OPTION_LETTERS[correct]}) {q.options[correct]}",
                    file=out,
                )
                next_missed.append(q_idx)

            print(f"  Explanation: {q.explanation}", file=out)
            if q.sources:
                print("  Sources:", file=out)
                for url in q.sources:
                    print(f"    - {url}", file=out)
            print("", file=out)
            print("-" * 50, file=out)

        if aborted:
            break

        if not retry_missed or not next_missed:
            round_indices = next_missed
            break

        round_indices = next_missed
        round_number += 1

    final_correct = len(mastered)
    missed_final = [idx for idx in range(total) if idx not in mastered]
    result = StudySessionResult(
        total_questions=total,
        answered=answered_initial,
        initial_correct=initial_correct,
        final_correct=final_correct,
        rounds_completed=round_number if attempts else 0,
        completed=not aborted,
        missed_indices=missed_final,
        attempts=attempts,
    )

    denom = total if result.completed else max(1, result.answered)
    pct = round(final_correct / denom * 100) if result.answered > 0 else 0
    print(f"\n{'=' * 50}", file=out)
    if retry_missed and round_number > 1:
        init_pct = round(initial_correct / total * 100)
        print(f"  Initial score: {initial_correct}/{total} ({init_pct}%)", file=out)
        print(f"  Final mastery: {final_correct}/{total} ({pct}%)", file=out)
    elif result.completed:
        print(f"  Score: {final_correct}/{total} ({pct}%)", file=out)
    else:
        print(f"  Partial score: {final_correct}/{result.answered} answered ({pct}%)", file=out)
    print(f"{'=' * 50}\n", file=out)
    return result


def save_study_results(result: StudySessionResult, path: str | Path) -> Path:
    """Persist interactive study session results as UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result.model_dump(), indent=2) + "\n", encoding="utf-8")
    return target
