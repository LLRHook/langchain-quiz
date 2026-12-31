#!/usr/bin/env python3
"""Generate and study multiple-choice quizzes from text using LangChain ChatOllama.

Thin compatibility entrypoint re-exporting the `langchain_quiz` package API.
"""

from langchain_quiz import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    SYSTEM_PROMPT,
    TOPIC_EXTRACTION_PROMPT,
    WEB_ENHANCED_SYSTEM_PROMPT,
    PromptPlan,
    Quiz,
    QuizCache,
    QuizQuestion,
    StudyAttempt,
    StudySessionResult,
    TopicList,
    WebSearchResult,
    bound_text,
    build_quiz_prompt,
    compute_prompt_plan,
    export_anki_tsv,
    export_markdown,
    generate_quiz,
    load_quiz,
    normalize_text,
    run_interactive_quiz,
    save_quiz,
    search_topics,
    search_topics_with_sources,
)
from langchain_quiz.cli import build_parser, main

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "PromptPlan",
    "Quiz",
    "QuizCache",
    "QuizQuestion",
    "SYSTEM_PROMPT",
    "StudyAttempt",
    "StudySessionResult",
    "TOPIC_EXTRACTION_PROMPT",
    "TopicList",
    "WEB_ENHANCED_SYSTEM_PROMPT",
    "WebSearchResult",
    "bound_text",
    "build_parser",
    "build_quiz_prompt",
    "compute_prompt_plan",
    "export_anki_tsv",
    "export_markdown",
    "generate_quiz",
    "load_quiz",
    "main",
    "normalize_text",
    "run_interactive_quiz",
    "save_quiz",
    "search_topics",
    "search_topics_with_sources",
]

if __name__ == "__main__":
    raise SystemExit(main())
