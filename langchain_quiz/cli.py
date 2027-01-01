"""Command-line interface for langchain-quiz."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from langchain_quiz.cache import QuizCache
from langchain_quiz.generator import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    SYSTEM_PROMPT,
    WEB_ENHANCED_SYSTEM_PROMPT,
    generate_quiz,
    search_topics_with_sources,
)
from langchain_quiz.models import (
    export_anki_tsv,
    export_markdown,
    load_quiz,
    save_quiz,
    write_output,
)
from langchain_quiz.preprocessing import (
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_MAX_TOPICS,
    DEFAULT_MAX_WEB_CHARS,
    DEFAULT_QUESTIONS,
    DEFAULT_TIMEOUT_SECONDS,
    HARD_MAX_INPUT_CHARS,
    HARD_MAX_TOPICS,
    HARD_MAX_WEB_CHARS,
    MAX_QUESTIONS,
    MIN_INPUT_CHARS,
    MIN_QUESTIONS,
    compute_prompt_plan,
)
from langchain_quiz.study import missed_quiz, run_interactive_quiz, save_study_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langchain-quiz",
        epilog="For daily recall and portable progress, use langchain-quiz review --help.",
        description="Study saved quizzes offline or generate multiple-choice quizzes with Ollama.",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Text file for generation (reads stdin if no file or saved deck is supplied)",
    )
    deck = parser.add_mutually_exclusive_group()
    deck.add_argument(
        "--from-quiz",
        metavar="PATH",
        help="Load an existing quiz JSON file for offline study or export (no LLM calls)",
    )
    deck.add_argument(
        "--study",
        metavar="PATH",
        help="Study a saved JSON deck offline, even with piped answers and exports",
    )
    parser.add_argument(
        "--save-missed",
        metavar="PATH",
        help="Save first-round mistakes to a new deck after completing --study or --from-quiz",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "-u",
        "--url",
        default=DEFAULT_BASE_URL,
        help=f"Ollama base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "-n",
        "--num-questions",
        type=int,
        default=DEFAULT_QUESTIONS,
        help=f"Number of questions ({MIN_QUESTIONS}-{MAX_QUESTIONS}, default: {DEFAULT_QUESTIONS})",
    )
    parser.add_argument(
        "-d",
        "--difficulty",
        choices=["easy", "medium", "hard"],
        default="medium",
        help="Question difficulty (default: medium)",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.7,
        help="LLM sampling temperature (0.0-2.0, default: 0.7)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output quiz (or dry-run plan) as pure JSON on stdout",
    )
    parser.add_argument(
        "--save",
        metavar="PATH",
        help="Save generated or loaded quiz to a reusable JSON file",
    )
    parser.add_argument(
        "--export-md",
        metavar="PATH",
        help="Export quiz as a Markdown study worksheet with answer key",
    )
    parser.add_argument(
        "--export-anki",
        metavar="PATH",
        help="Export quiz as a TSV flashcard file for Anki import",
    )
    parser.add_argument(
        "--save-results",
        metavar="PATH",
        help="Save interactive study session results as JSON",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle question order and answer options",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic seed for --shuffle",
    )
    parser.add_argument(
        "--retry-missed",
        action="store_true",
        help="Retry missed questions in follow-up study rounds",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview normalized input bounds and token budget without calling Ollama or Tavily",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Enrich questions with Tavily web search",
    )
    parser.add_argument(
        "--tavily-key",
        default=None,
        help="Tavily API key (also reads TAVILY_API_KEY env var)",
    )
    parser.add_argument(
        "--max-input-chars",
        type=int,
        default=DEFAULT_MAX_INPUT_CHARS,
        help=f"Max source text characters sent to LLM (default: {DEFAULT_MAX_INPUT_CHARS}, max: {HARD_MAX_INPUT_CHARS})",
    )
    parser.add_argument(
        "--max-web-chars",
        type=int,
        default=DEFAULT_MAX_WEB_CHARS,
        help=f"Max total web research characters (default: {DEFAULT_MAX_WEB_CHARS}, max: {HARD_MAX_WEB_CHARS})",
    )
    parser.add_argument(
        "--max-topics",
        type=int,
        default=DEFAULT_MAX_TOPICS,
        help=f"Max web search topics (1-{HARD_MAX_TOPICS}, default: {DEFAULT_MAX_TOPICS})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP timeout in seconds for Ollama calls (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory for content-addressed quiz and search cache",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse the last quiz made from the same text and settings instead of making a new one",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading and writing the local cache",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress messages on stderr",
    )
    return parser


def _validate_study(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not (args.study or args.from_quiz):
        parser.error("Offline study requires --study PATH or --from-quiz PATH")
    if args.input is not None or args.web or args.dry_run or args.json:
        parser.error("Offline study cannot be combined with input text, --web, --dry-run or --json")
    outputs: set[Path] = set()
    for value in (args.save_missed, args.save_results, args.save, args.export_md, args.export_anki):
        if value is None:
            continue
        path = Path(value)
        if path.exists() or path.is_symlink():
            parser.error(f"Refusing to overwrite '{path}'. Choose a new output path.")
        resolved = path.resolve()
        parent = next((p for p in resolved.parents if p.exists()), None)
        if parent is None or not parent.is_dir():
            parser.error(f"Invalid output directory for '{path}'")
        if any(resolved.is_relative_to(p) or p.is_relative_to(resolved) for p in outputs):
            parser.error("Use a distinct file path for each study output")
        outputs.add(resolved)


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not (MIN_QUESTIONS <= args.num_questions <= MAX_QUESTIONS):
        parser.error(f"--num-questions must be between {MIN_QUESTIONS} and {MAX_QUESTIONS}")
    if not (0.0 <= args.temperature <= 2.0):
        parser.error("--temperature must be between 0.0 and 2.0")
    if not (200 <= args.max_input_chars <= HARD_MAX_INPUT_CHARS):
        parser.error(f"--max-input-chars must be between 200 and {HARD_MAX_INPUT_CHARS}")
    if not (0 <= args.max_web_chars <= HARD_MAX_WEB_CHARS):
        parser.error(f"--max-web-chars must be between 0 and {HARD_MAX_WEB_CHARS}")
    if not (1 <= args.max_topics <= HARD_MAX_TOPICS):
        parser.error(f"--max-topics must be between 1 and {HARD_MAX_TOPICS}")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than 0")
    if args.reuse and args.no_cache:
        parser.error("--reuse needs the local cache. Remove --no-cache.")


def _status(message: str, *, quiet: bool) -> None:
    if not quiet:
        print(message, file=sys.stderr)


def _read_source_text(parser: argparse.ArgumentParser, input_path: str | None) -> str:
    if input_path:
        path = Path(input_path)
        if not path.is_file():
            parser.error(f"Input file not found: {input_path}")
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            parser.error(f"Unable to read input file '{input_path}': {exc}")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    parser.error("Provide a text file, pipe text via stdin, or pass --from-quiz PATH")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _run(argv)
    except FileExistsError as exc:
        print(f"Refusing to overwrite '{exc.filename}'. Choose a new output path.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"File error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


def _run(argv: Sequence[str] | None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    if values[:1] == ["review"]:
        from langchain_quiz.review import command
        return command(values[1:])
    parser = build_parser()
    args = parser.parse_args(values)
    _validate_args(parser, args)
    study = args.study is not None or args.save_missed is not None
    if study:
        _validate_study(parser, args)
    deck_path = args.study or args.from_quiz

    # Path 1: Offline study/export from an existing quiz JSON.
    if deck_path is not None:
        try:
            quiz = load_quiz(deck_path, strict=study)
        except Exception as exc:
            print(f"Error loading quiz '{deck_path}': {exc}", file=sys.stderr)
            return 1
    else:
        raw_text = _read_source_text(parser, args.input)
        system_prompt = WEB_ENHANCED_SYSTEM_PROMPT if args.web else SYSTEM_PROMPT
        bounded_text, plan = compute_prompt_plan(
            raw_text,
            num_questions=args.num_questions,
            max_input_chars=args.max_input_chars,
            system_prompt_chars=len(system_prompt),
        )
        if len(bounded_text) < MIN_INPUT_CHARS:
            parser.error(
                f"Input text is too short ({len(bounded_text)} chars; minimum is {MIN_INPUT_CHARS})"
            )

        # Path 2: Deterministic offline dry-run preview (zero LLM/network calls).
        if args.dry_run:
            summary = {
                "mode": "dry_run",
                "model": args.model,
                "difficulty": args.difficulty,
                "web_enabled": args.web,
                "max_input_chars": args.max_input_chars,
                "max_web_chars": args.max_web_chars,
                "max_topics": args.max_topics,
                "timeout_seconds": args.timeout,
                "plan": plan.model_dump(),
            }
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print("Dry run (no LLM or web calls made):")
                print(f"  Model: {args.model} | Difficulty: {args.difficulty} | Questions: {plan.num_questions}")
                print(
                    f"  Input chars: {plan.original_chars} raw -> {plan.normalized_chars} normalized "
                    f"-> {plan.bounded_chars} bounded (truncated={plan.truncated})"
                )
                print(
                    f"  Budget: ~{plan.estimated_prompt_tokens} prompt tokens, "
                    f"num_predict={plan.num_predict}, num_ctx={plan.num_ctx}, timeout={args.timeout}s"
                )
            return 0

        cache = None if args.no_cache else QuizCache(args.cache_dir)
        web_context = ""
        allowed_urls: list[str] | None = None

        if args.web:
            tavily_key = args.tavily_key or os.environ.get("TAVILY_API_KEY")
            if not tavily_key:
                parser.error(
                    "--web requires a Tavily API key via --tavily-key or TAVILY_API_KEY env var"
                )
            _status("Searching web for supplementary context...", quiet=args.quiet)
            try:
                search_res = search_topics_with_sources(
                    text=bounded_text,
                    tavily_api_key=tavily_key,
                    model=args.model,
                    base_url=args.url,
                    num_topics=args.max_topics,
                    max_web_chars=args.max_web_chars,
                    timeout=args.timeout,
                    cache=cache,
                )
                web_context = search_res.context
                allowed_urls = search_res.urls
                if web_context:
                    origin = "cache" if search_res.cache_hit else f"{search_res.search_calls} search(es)"
                    _status(
                        f"Found web context ({len(web_context)} chars, {len(allowed_urls)} source(s), {origin})",
                        quiet=args.quiet,
                    )
                else:
                    _status("No web results found, proceeding with text only", quiet=args.quiet)
            except Exception as exc:
                print(
                    f"Warning: web search failed ({exc}), proceeding with text only",
                    file=sys.stderr,
                )

        if plan.truncated:
            _status(
                f"Input bounded from {plan.normalized_chars} to {plan.bounded_chars} chars "
                f"(preserving start, middle, and end).",
                quiet=args.quiet,
            )

        try:
            quiz = generate_quiz(
                text=bounded_text,
                model=args.model,
                base_url=args.url,
                num_questions=args.num_questions,
                difficulty=args.difficulty,
                temperature=args.temperature,
                web_context=web_context,
                max_input_chars=args.max_input_chars,
                max_web_chars=args.max_web_chars,
                timeout=args.timeout,
                allowed_urls=allowed_urls,
                cache=cache,
                reuse_saved=args.reuse,
                status=lambda message: _status(message, quiet=args.quiet),
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    # Keep one displayed order for scoring, exports, and review deck indices.
    if args.shuffle:
        quiz = quiz.shuffled(seed=args.seed)

    # Optional persistence & study exports.
    if args.save:
        save_quiz(quiz, args.save, exclusive=study)
        _status(f"Saved quiz JSON to {args.save}", quiet=args.quiet)
    if args.export_md:
        write_output(args.export_md, export_markdown(quiz), exclusive=study)
        _status(f"Exported Markdown study sheet to {args.export_md}", quiet=args.quiet)
    if args.export_anki:
        write_output(args.export_anki, export_anki_tsv(quiz), exclusive=study)
        _status(f"Exported Anki TSV deck to {args.export_anki}", quiet=args.quiet)

    if args.json:
        print(json.dumps(quiz.model_dump(), indent=2))
        return 0

    # If user only asked for export/save in non-interactive pipe without a tty, skip prompt cleanly.
    if not study and (args.save or args.export_md or args.export_anki) and not sys.stdin.isatty():
        return 0

    session_result = run_interactive_quiz(
        quiz,
        shuffle=False,  # Already shuffled above if requested.
        retry_missed=args.retry_missed,
    )
    if args.save_results:
        save_study_results(session_result, args.save_results, exclusive=study)
        _status(f"Saved study results to {args.save_results}", quiet=args.quiet)
    if study and not session_result.completed:
        print("Study interrupted. No review deck written.", file=sys.stderr)
        return 1
    if args.save_missed:
        review = missed_quiz(quiz, session_result)
        if review is None:
            _status("No missed questions. No deck written.", quiet=args.quiet)
        else:
            save_quiz(review, args.save_missed, exclusive=True)
            _status(
                f"Saved {len(review.questions)} missed question(s) to {args.save_missed}",
                quiet=args.quiet,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
