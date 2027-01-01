"""Round trips from the standalone QuizMe page through the offline CLI."""
from __future__ import annotations

import io
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from langchain_quiz import cli, review
from langchain_quiz.models import load_quiz
from langchain_quiz.review import FORMAT, Progress, ReviewDeck, local_date, next_date

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "beacons.json"
FIRST = date(2027, 1, 1)


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def run(monkeypatch, capsys, argv, answers=""):
    monkeypatch.setattr(sys, "stdin", io.StringIO(answers))
    code = cli.main(["review", *map(str, argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_unseen_deck_status_never_needs_generation(monkeypatch, capsys):
    monkeypatch.setattr(cli, "generate_quiz", lambda *a, **kw: pytest.fail("generation"))
    code, out, err = run(monkeypatch, capsys, [EXAMPLE, "--as-of", "2027-01-01"])
    assert code == 0 and err == ""
    assert json.loads(out) == {
        "day": "2027-01-01", "total": 2, "due": 0, "new": 2, "ready": 2,
        "answered": 0, "correct": 0, "missed": 0, "next": None, "round": 2,
    }


def test_miss_returns_tomorrow_correct_returns_in_three_days(tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "day1.json", tmp_path / "day2.json"
    code, out, _ = run(monkeypatch, capsys, [EXAMPLE, "--as-of", FIRST, "--out", first], "A\nB\n")
    assert code == 0 and "1/2" in out
    saved = json.loads(first.read_text(encoding="utf-8"))
    assert saved["format"] == FORMAT
    assert [q["review"]["due"] for q in saved["questions"]] == ["2027-01-04", "2027-01-02"]
    assert load_quiz(first, strict=True) == load_quiz(EXAMPLE, strict=True)
    code, out, _ = run(monkeypatch, capsys, [first, "--as-of", FIRST, "--out", second])
    assert code == 0 and not second.exists() and "No questions due" in out
    code, out, _ = run(monkeypatch, capsys, [first, "--as-of", "2027-01-02", "--out", second], "C\n")
    assert code == 0 and "1/1" in out
    again = ReviewDeck.load(second)
    assert again.questions[1].review == Progress(seen=2, correct=1, streak=1,
                                                last="2027-01-02", due="2027-01-05")
    assert again.questions[0].review.seen == 1
    assert again.queue(date(2027, 1, 4), 10)[1] == [0]
    assert again.queue(date(2027, 1, 5), 10)[1] == [0, 1]
    assert again.queue(date(2027, 1, 2), 10)[0]["missed"] == 0


def test_sequence_across_misses_and_calendar_changes():
    card = ReviewDeck.load(EXAMPLE).questions[0]
    day = date(2028, 2, 26)
    for hit, interval in zip([True, True, True, True, True, False, True], [3, 7, 14, 30, 30, 1, 3]):
        card.record(day, hit)
        with pytest.raises(ValueError):
            card.record(day, hit)
        day += timedelta(days=interval)
        assert card.review.due == day.isoformat()
    assert card.review.seen == 7 and card.review.correct == 6 and card.review.streak == 1
    assert next_date(date(2028, 2, 28), 0) == "2028-02-29"
    assert next_date(date(2027, 3, 13), 1) == "2027-03-16"
    assert next_date(date(2027, 11, 6), 1) == "2027-11-09"
    with pytest.raises(ValueError):
        next_date(date.max, 1)


def test_older_reviews_before_unseen_then_original_order():
    data = example()
    data["questions"] *= 3
    deck = ReviewDeck.model_validate(data)
    for i in (2, 4):
        deck.questions[i].record(FIRST, False)
    deck.questions[1].record(FIRST, True)
    counts, positions = deck.queue(date(2027, 1, 6), 4)
    assert positions == [2, 4, 1, 0]
    assert counts["ready"] == 6 and counts["round"] == 4
    assert deck.queue(date(2027, 1, 6), 1)[1] == [2]


def test_round_size_preserves_unseen_cards_and_existing_answers(tmp_path, monkeypatch, capsys):
    output = tmp_path / "one.json"
    assert run(monkeypatch, capsys, [EXAMPLE, "--limit", 1, "--as-of", FIRST, "--out", output], "A\n")[0] == 0
    deck = ReviewDeck.load(output)
    assert deck.queue(FIRST, 10)[1] == [1]
    assert deck.questions[1].review is None


@pytest.mark.parametrize("answer", ["Q\n", "", "A\nQ\n", "3\n"])
def test_incomplete_round_never_creates_a_checkpoint(answer, tmp_path, monkeypatch, capsys):
    output = tmp_path / "partial.json"
    code, _, err = run(monkeypatch, capsys, [EXAMPLE, "--out", output], answer)
    assert code == 1 and "interrupted" in err and not output.exists()


def test_progress_does_not_overwrite_an_existing_or_new_file(tmp_path, monkeypatch, capsys):
    saved = tmp_path / "notes.txt"
    saved.write_text("keep", encoding="utf-8")
    assert run(monkeypatch, capsys, [EXAMPLE, "--out", saved])[0] == 1
    assert saved.read_text() == "keep"
    raced = tmp_path / "new.json"
    real_run = review.run_interactive_quiz

    def finish(quiz):
        raced.write_text("first", encoding="utf-8")
        return real_run(quiz, input_fn=lambda _: "A")

    monkeypatch.setattr(review, "run_interactive_quiz", finish)
    assert run(monkeypatch, capsys, [EXAMPLE, "--out", raced])[0] == 1
    assert raced.read_text() == "first"


@pytest.mark.parametrize("args", [
    ["--limit", "0"], ["--limit", "101"], ["--status", "--out", "other.json"],
    ["--web"], ["--as-of", "2027-02-29"], ["--as-of", "20270102"],
])
def test_flags_are_checked_before_study(args):
    with pytest.raises(SystemExit) as error:
        cli.main(["review", str(EXAMPLE), *args])
    assert error.value.code == 2


@pytest.mark.parametrize("patch", [
    {"correct": 2}, {"streak": 0}, {"streak": -1}, {"last": "2027-02-31"},
    {"seen": True}, {"correct": "1"}, {"due": "2027-01-03"},
])
def test_malformed_progress_is_rejected(patch):
    values = dict(seen=1, correct=1, streak=1, last="2027-01-01", due="2027-01-04")
    with pytest.raises(ValidationError):
        Progress.model_validate({**values, **patch}, strict=True)


def test_bom_supported_and_unknown_progress_versions_do_not_reset(tmp_path, monkeypatch, capsys):
    path = tmp_path / "deck.json"
    path.write_bytes(b"\xef\xbb\xbf" + EXAMPLE.read_bytes())
    assert load_quiz(path, strict=True) == load_quiz(EXAMPLE)
    assert len(ReviewDeck.load(path).questions) == 2
    data = example()
    data["format"] = "future/95"
    path.write_text(json.dumps(data))
    code, out, err = run(monkeypatch, capsys, [path, "--status"])
    assert code == 1 and not out and "Invalid review" in err and "beacon" not in err
    with pytest.raises(ValueError):
        local_date("2027-02-30")


def test_progress_requires_version_and_exports_only_quiz_and_review_fields():
    data = example()
    data["questions"][0]["review"] = dict(seen=1, correct=1, streak=1, last="2027-01-01", due="2027-01-04")
    data["questions"][0]["sources"] = ["https://example.org/reference"]
    data["title"] = "Custom topic"
    data["provider"] = "ignored"
    with pytest.raises(ValidationError):
        ReviewDeck.model_validate(data)
    data["format"] = FORMAT
    encoded = ReviewDeck.model_validate(data).snapshot()
    assert "provider" not in encoded
    decoded = ReviewDeck.model_validate_json(encoded, strict=True)
    assert decoded.title == "Custom topic"
    assert decoded.questions[0].sources == ["https://example.org/reference"]
    assert decoded.questions[0].review.streak == 1
