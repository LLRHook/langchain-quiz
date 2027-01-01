"""Deterministic offline tests for interactive study workflow and CLI."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

import quiz as quiz_entry
from langchain_quiz.cli import main
from langchain_quiz.models import Quiz, QuizQuestion, save_quiz
from langchain_quiz.study import run_interactive_quiz

REPO_ROOT = Path(__file__).resolve().parent.parent


def _two_question_quiz() -> Quiz:
    return Quiz(
        questions=[
            QuizQuestion(
                question="What material coats JWST's mirror?",
                options=["Silver", "Gold", "Copper", "Nickel"],
                correct_index=1,
                explanation="Gold reflects infrared light efficiently.",
            ),
            QuizQuestion(
                question="Which rocket launched JWST?",
                options=["Falcon 9", "Atlas V", "Ariane 5", "Delta IV"],
                correct_index=2,
                explanation="JWST launched on an Ariane 5 rocket in December 2021.",
            ),
        ]
    )


def test_cli_help_and_dry_run_work_without_langchain_installed() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "quiz.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--from-quiz" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout

    dry_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "quiz.py"),
            str(REPO_ROOT / "sample.txt"),
            "--dry-run",
            "--json",
            "-n",
            "6",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0
    payload = json.loads(dry_proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["plan"]["num_questions"] == 6
    assert payload["plan"]["num_predict"] == 1680
    assert payload["plan"]["num_ctx"] >= 4096


def test_interactive_quiz_retry_missed_and_numeric_inputs() -> None:
    quiz = _two_question_quiz()
    # Q1 wrong ('A'), Q2 right ('3' -> 'C'), Retry Round Q1 invalid ('Z') then right ('B').
    answers = iter(["A", "3", "Z", "B"])
    buf = io.StringIO()

    result = run_interactive_quiz(
        quiz,
        retry_missed=True,
        input_fn=lambda _: next(answers),
        output_stream=buf,
    )

    assert result.completed is True
    assert result.initial_correct == 1
    assert result.final_correct == 2
    assert result.rounds_completed == 2
    assert result.missed_indices == []
    assert result.score_percent == 100
    assert "Review Round 2" in buf.getvalue()
    assert "Final mastery: 2/2 (100%)" in buf.getvalue()


def test_interactive_quiz_handles_quit_and_eof_cleanly() -> None:
    quiz = _two_question_quiz()
    buf = io.StringIO()
    answers = iter(["B", "Q"])
    res_quit = run_interactive_quiz(quiz, input_fn=lambda _: next(answers), output_stream=buf)
    assert res_quit.completed is False
    assert res_quit.answered == 1
    assert res_quit.final_correct == 1
    assert "Partial score: 1/1 answered (100%)" in buf.getvalue()

    def _eof(_prompt: str) -> str:
        raise EOFError

    buf2 = io.StringIO()
    res_eof = run_interactive_quiz(quiz, input_fn=_eof, output_stream=buf2)
    assert res_eof.completed is False
    assert res_eof.answered == 0
    assert "Session ended early." in buf2.getvalue()


def test_cli_from_quiz_export_and_pure_json_stdout(tmp_path, capsys) -> None:
    saved = tmp_path / "bank.json"
    md_out = tmp_path / "study.md"
    anki_out = tmp_path / "deck.tsv"
    save_quiz(_two_question_quiz(), saved)

    exit_code = main(
        [
            "--from-quiz",
            str(saved),
            "--shuffle",
            "--seed",
            "7",
            "--export-md",
            str(md_out),
            "--export-anki",
            str(anki_out),
            "--json",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    parsed = json.loads(captured.out)
    assert len(parsed["questions"]) == 2
    assert "Exported Markdown" in captured.err
    assert md_out.is_file()
    assert anki_out.is_file()


def test_cli_json_stdout_is_pure_json_during_generation(monkeypatch, tmp_path, capsys) -> None:
    lc_core_msg = types.ModuleType("langchain_core.messages")
    lc_core_msg.HumanMessage = lambda content: types.SimpleNamespace(content=content)
    lc_core_msg.SystemMessage = lambda content: types.SimpleNamespace(content=content)
    lc_core = types.ModuleType("langchain_core")
    lc_core.messages = lc_core_msg
    lc_ollama = types.ModuleType("langchain_ollama")

    class FakeChat:
        def __init__(self, **kwargs) -> None:
            pass

        def with_structured_output(self, schema):
            return types.SimpleNamespace(invoke=lambda _msgs: _two_question_quiz())

    lc_ollama.ChatOllama = FakeChat
    monkeypatch.setitem(sys.modules, "langchain_core", lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", lc_core_msg)
    monkeypatch.setitem(sys.modules, "langchain_ollama", lc_ollama)

    exit_code = main(
        [
            str(REPO_ROOT / "sample.txt"),
            "--json",
            "-n",
            "2",
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    # Stdout must parse strictly as JSON with no progress text contamination.
    parsed = json.loads(captured.out)
    assert len(parsed["questions"]) == 2
    assert "Generating 2 questions" in captured.err


def test_cli_rejects_out_of_bounds_arguments() -> None:
    with pytest.raises(SystemExit) as exc_low:
        main([str(REPO_ROOT / "sample.txt"), "-n", "0", "--dry-run"])
    assert exc_low.value.code == 2

    with pytest.raises(SystemExit) as exc_high:
        main([str(REPO_ROOT / "sample.txt"), "-n", "100", "--dry-run"])
    assert exc_high.value.code == 2


def test_quiz_module_backward_compatible_exports() -> None:
    for symbol in (
        "Quiz",
        "QuizQuestion",
        "TopicList",
        "generate_quiz",
        "search_topics",
        "build_quiz_prompt",
        "run_interactive_quiz",
        "main",
    ):
        assert hasattr(quiz_entry, symbol)
