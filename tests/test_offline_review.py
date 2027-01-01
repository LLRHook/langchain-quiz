"""Exercise the real CLI with a fictional QuizMe deck and piped answers."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from langchain_quiz import cli

ENTRY = Path(__file__).resolve().parents[1] / "quiz.py"


@pytest.fixture
def deck(tmp_path):
    path = tmp_path / "deck.json"
    path.write_bytes((ENTRY.parent / "examples" / "beacons.json").read_bytes())
    return path


def run_cli(deck, *flags, answers="", mode="--study"):
    home = str(deck.parent / "unused-home")
    env = dict(
        os.environ, HOME=home, USERPROFILE=home, XDG_CACHE_HOME=home, PYTHONUTF8="1"
    )
    proc = subprocess.run(
        [sys.executable, "-B", str(ENTRY), mode, deck.name, *flags],
        cwd=deck.parent,
        input=answers,
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=10,
    )
    assert "Traceback" not in proc.stderr
    assert not Path(home).exists()
    return proc


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_missed_deck_can_be_studied_again_and_perfect_run_writes_nothing(deck):
    original = deck.read_bytes()
    first = run_cli(deck, "--save-missed", "later.json", answers="z\n1\nB\n")
    assert first.returncode == 0, first.stderr
    assert "Invalid input" in first.stdout and "Score: 1/2" in first.stdout
    later = deck.with_name("later.json")
    assert read(later) == {"questions": [read(deck)["questions"][1]]}
    assert deck.read_bytes() == original

    second = run_cli(later, "--save-missed", "next/review.json", answers="3\n")
    assert second.returncode == 0, second.stderr
    assert "Score: 1/1" in second.stdout and "No missed questions" in second.stderr
    assert set(deck.parent.iterdir()) == {deck, later}


def test_retry_preserves_first_pass_misses_once_and_reports_final_mastery(deck):
    proc = run_cli(
        deck,
        "--retry-missed",
        "--save-results",
        "stats.json",
        "--save-missed",
        "later.json",
        mode="--from-quiz",
        answers="B\nD\nB\nC\nA\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert "Review Round 3" in proc.stdout and "Final mastery: 2/2" in proc.stdout
    stats = read(deck.with_name("stats.json"))
    assert stats["initial_correct"] == 0 and stats["missed_indices"] == []
    assert stats["rounds_completed"] == 3
    assert [q["question"] for q in read(deck.with_name("later.json"))["questions"]] == [
        q["question"] for q in read(deck)["questions"]
    ]


def test_shuffled_review_uses_displayed_question_and_remapped_answer_with_exports(deck):
    # Seed 1 shows Luma first and moves its correct answer from C to A.
    proc = run_cli(
        deck,
        "--shuffle",
        "--seed",
        "1",
        "--save",
        "shown.json",
        "--export-md",
        "sheet.md",
        "--export-anki",
        "cards.tsv",
        "--save-missed",
        "review.json",
        answers="C\nA\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert "Score: 1/2" in proc.stdout
    shown = read(deck.with_name("shown.json"))["questions"][0]
    assert shown["question"] == "Where does Luma dock?"
    assert shown["correct_index"] == 0 and shown["options"][0] == "Café"
    assert shown["sources"] == ["https://luma.invalid/map"]
    assert "A) Café" in deck.with_name("sheet.md").read_text(encoding="utf-8")
    assert "A) Café" in deck.with_name("cards.tsv").read_text(encoding="utf-8")
    review = deck.with_name("review.json")
    assert read(review) == {"questions": [shown]}
    assert "Score: 1/1" in run_cli(review, answers="A\n").stdout


@pytest.mark.parametrize("answers", ["B\nq\n", "B\n"])
def test_interrupted_session_does_not_publish_a_partial_deck(deck, answers):
    proc = run_cli(
        deck,
        "--save-missed",
        "later.json",
        "--save-results",
        "stats.json",
        answers=answers,
    )
    assert proc.returncode == 1 and "interrupted" in proc.stderr
    stats = read(deck.with_name("stats.json"))
    assert not stats["completed"] and stats["rounds_completed"] == 0
    assert stats["answered"] == 1 and stats["missed_indices"] == [0]
    assert not deck.with_name("later.json").exists()


def test_ctrl_c_during_retry_skips_deck(deck, monkeypatch):
    class InterruptedInput(io.StringIO):
        def readline(self, *args):
            line = super().readline(*args)
            if not line:
                raise KeyboardInterrupt
            return line

    monkeypatch.setattr(sys, "stdin", InterruptedInput("B\nC\n"))
    later = deck.with_name("later.json")
    assert (
        cli.main(["--study", str(deck), "--retry-missed", "--save-missed", str(later)])
        == 1
    )
    assert not later.exists()


@pytest.mark.parametrize(
    "flag",
    ["--save-missed", "--save-results", "--save", "--export-md", "--export-anki"],
)
def test_existing_study_outputs_refused_before_prompt_even_on_perfect_run(deck, flag):
    existing = deck.with_name("existing.json")
    existing.write_bytes(b"previous run")
    proc = run_cli(deck, flag, existing.name, answers="A\nC\n")
    assert proc.returncode == 2 and "Refusing to overwrite" in proc.stderr
    assert "Your answer" not in proc.stdout
    assert existing.read_bytes() == b"previous run"


def test_output_conflicts_and_late_creation_do_not_clobber(deck, monkeypatch, capsys):
    original = deck.read_bytes()
    assert run_cli(deck, "--save-missed", deck.name).returncode == 2
    assert deck.read_bytes() == original
    assert (
        run_cli(
            deck, "--save-missed", "out.json", "--save-results", "./out.json"
        ).returncode
        == 2
    )
    out = deck.with_name("out.json")
    assert not out.exists()
    runner = cli.run_interactive_quiz

    def racing_runner(*args, **kwargs):
        out.write_bytes(b"created during study")
        return runner(*args, **kwargs, input_fn=lambda _: "B")

    monkeypatch.setattr(cli, "run_interactive_quiz", racing_runner)
    assert cli.main(["--study", str(deck), "--save-missed", str(out)]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert out.read_bytes() == b"created during study"


def test_nested_output_conflicts_fail_before_creating_files(deck):
    proc = run_cli(deck, "--save-missed", "notes", "--save-results", "notes/stats.json")
    assert proc.returncode == 2 and "distinct" in proc.stderr
    proc = run_cli(deck, "--save-missed", "deck.json/review.json")
    assert proc.returncode == 2 and "directory" in proc.stderr
    assert not proc.stdout and list(deck.parent.iterdir()) == [deck]


@pytest.mark.parametrize(
    "bad", [b"\xff", b"{", b'{"questions":[]}', b'{"questions":[{}]}']
)
def test_invalid_deck_never_prompts_or_writes(deck, bad):
    deck.write_bytes(bad)
    proc = run_cli(deck, "--save-missed", "later.json")
    assert proc.returncode == 1 and "Error loading quiz" in proc.stderr
    assert not proc.stdout and list(deck.parent.iterdir()) == [deck]


def test_invalid_answer_index_is_not_coerced_to_an_integer(deck):
    invalid = read(deck)
    invalid["questions"][0]["correct_index"] = True
    deck.write_text(json.dumps(invalid), encoding="utf-8")
    proc = run_cli(deck, "--save-missed", "later.json")
    assert proc.returncode == 1 and "correct_index" in proc.stderr
    assert not proc.stdout and list(deck.parent.iterdir()) == [deck]


def test_study_rejects_incompatible_modes_before_generation(deck, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline study accessed generation, cache or profile")

    for name in ("generate_quiz", "search_topics_with_sources", "QuizCache"):
        monkeypatch.setattr(cli, name, forbidden)
    monkeypatch.setattr(Path, "home", forbidden)
    for flags in (
        ["--web"],
        ["--json"],
        ["--dry-run"],
        ["text.txt"],
        ["--from-quiz", str(deck)],
    ):
        with pytest.raises(SystemExit, match="2"):
            cli.main(["--study", str(deck), *flags])
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--save-missed", "output.json"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("A\nC\n"))
    assert cli.main(["--study", str(deck)]) == 0
    assert list(deck.parent.iterdir()) == [deck]
