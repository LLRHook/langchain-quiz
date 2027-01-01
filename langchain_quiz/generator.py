"""Quiz generation and web-research orchestration with lazy LangChain imports."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from langchain_quiz.cache import QuizCache
from langchain_quiz.models import Quiz, TopicList
from langchain_quiz.preprocessing import (
    DEFAULT_MAX_INPUT_CHARS,
    DEFAULT_MAX_SNIPPET_CHARS,
    DEFAULT_MAX_TOPIC_CHARS,
    DEFAULT_MAX_TOPICS,
    DEFAULT_MAX_WEB_CHARS,
    DEFAULT_QUESTIONS,
    DEFAULT_TIMEOUT_SECONDS,
    HARD_MAX_TOPICS,
    bound_text,
    compute_prompt_plan,
    dedupe_topics,
    estimate_tokens,
    format_web_results,
    normalize_text,
)

# Verified against official Ollama Structured Outputs blog and LangChain ChatOllama docs.
DEFAULT_MODEL = "llama3.1"
DEFAULT_BASE_URL = "http://localhost:11434"

SYSTEM_PROMPT = """You are a quiz generator. Given text content, create multiple-choice questions that test understanding of the key concepts.

Rules:
- Focus on the substantive content. Ignore ads, navigation, promotional material, or boilerplate.
- Each question should have exactly 4 distinct options with one correct answer.
- Questions should range from factual recall to conceptual understanding.
- Explanations should be concise but educational.
- Make wrong options plausible but clearly incorrect to someone who understood the material."""

WEB_ENHANCED_SYSTEM_PROMPT = """You are a quiz generator. Given text content and supplementary web research, create multiple-choice questions that test deep understanding of the key concepts.

Rules:
- Focus on the substantive content. Ignore ads, navigation, promotional material, or boilerplate.
- Each question should have exactly 4 distinct options with one correct answer.
- Questions should range from factual recall to conceptual understanding.
- Use the web research to craft deeper questions and richer explanations than the source text alone would allow.
- Explanations should be concise but educational, incorporating insights from web sources where relevant.
- Make wrong options plausible but clearly incorrect to someone who understood the material.
- For each question, include only URLs from the provided web research that actually informed that specific question."""

TOPIC_EXTRACTION_PROMPT = """Extract the {num_topics} most important topics or specific claims from the following text. These will be used as web search queries to find supplementary information.

Return short, search-friendly phrases (not full sentences).

Text:
{text}"""


@dataclass
class WebSearchResult:
    context: str
    urls: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    search_calls: int = 0
    cache_hit: bool = False


def _import_chat_ollama():
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise RuntimeError(
            "LangChain Ollama dependencies are not installed. "
            "Install them with: pip install -r requirements.txt"
        ) from exc
    return ChatOllama, HumanMessage, SystemMessage


def _import_tavily_search():
    try:
        from langchain_tavily import TavilySearch
    except ImportError as exc:
        raise RuntimeError(
            "Web-enriched mode requires langchain-tavily. "
            "Install it with: pip install langchain-tavily"
        ) from exc
    return TavilySearch


def build_quiz_prompt(
    text: str,
    num_questions: int,
    difficulty: str,
    web_context: str = "",
) -> str:
    prompt = (
        f"Generate {num_questions} multiple-choice questions at {difficulty} difficulty "
        f"based on the following text:\n\n{text}"
    )
    if web_context:
        prompt += (
            "\n\n--- Supplementary Web Research ---\n"
            "Use these sources for deeper questions and richer explanations. "
            "Include relevant source URLs in each question's sources field.\n\n"
            f"{web_context}"
        )
    return prompt


def search_topics_with_sources(
    text: str,
    tavily_api_key: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    num_topics: int = DEFAULT_MAX_TOPICS,
    *,
    max_topic_chars: int = DEFAULT_MAX_TOPIC_CHARS,
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_web_chars: int = DEFAULT_MAX_WEB_CHARS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    cache: QuizCache | None = None,
) -> WebSearchResult:
    """Extract bounded, deduplicated topics via LLM and search concurrently with Tavily."""
    clamped_topics = max(1, min(num_topics, HARD_MAX_TOPICS))
    normalized = normalize_text(text)
    bounded_input, _ = bound_text(normalized, max_chars=max_topic_chars)

    cache_payload = {
        "text": bounded_input,
        "model": model,
        "num_topics": clamped_topics,
        "max_snippet_chars": max_snippet_chars,
        "max_web_chars": max_web_chars,
    }
    if cache is not None:
        cached = cache.get("web_search", cache_payload)
        if cached is not None:
            return WebSearchResult(
                context=str(cached.get("context", "")),
                urls=list(cached.get("urls", [])),
                topics=list(cached.get("topics", [])),
                search_calls=0,
                cache_hit=True,
            )

    ChatOllama, HumanMessage, _ = _import_chat_ollama()
    TavilySearch = _import_tavily_search()

    topic_prompt = TOPIC_EXTRACTION_PROMPT.format(num_topics=clamped_topics, text=bounded_input)
    topic_ctx = min(8192, max(2048, estimate_tokens(topic_prompt) + 512))

    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.0,
        num_predict=256,
        num_ctx=topic_ctx,
        client_kwargs={"timeout": timeout},
    )
    structured_llm = llm.with_structured_output(TopicList)
    topic_list = structured_llm.invoke([HumanMessage(content=topic_prompt)])
    topics = dedupe_topics(list(topic_list.topics), max_topics=clamped_topics)

    if not topics:
        result = WebSearchResult(context="", urls=[], topics=[], search_calls=0, cache_hit=False)
        return result

    def _query_one(topic: str) -> list[dict[str, Any]]:
        try:
            search = TavilySearch(
                max_results=2,
                topic="general",
                tavily_api_key=tavily_api_key,
            )
            response = search.invoke({"query": topic})
            if isinstance(response, dict):
                raw_results = response.get("results", [])
                return raw_results if isinstance(raw_results, list) else []
            return []
        except Exception as exc:
            print(f"  Warning: search failed for '{topic}': {exc}", file=sys.stderr)
            return []

    max_workers = min(3, len(topics))
    aggregated: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for batch in executor.map(_query_one, topics):
            aggregated.extend(batch)

    context, verified_urls = format_web_results(
        aggregated,
        max_snippet_chars=max_snippet_chars,
        max_web_chars=max_web_chars,
    )
    result = WebSearchResult(
        context=context,
        urls=verified_urls,
        topics=topics,
        search_calls=len(topics),
        cache_hit=False,
    )
    # An empty result may only mean that the search service was down. Keeping it
    # would hide web results for this text from then on.
    if cache is not None and context:
        try:
            cache.set(
                "web_search",
                cache_payload,
                {"context": context, "urls": verified_urls, "topics": topics},
            )
        except OSError as exc:
            # The results are ready. Failing to keep a copy must not lose them.
            print(f"  Warning: could not save the web results: {exc}", file=sys.stderr)
    return result


def search_topics(
    text: str,
    tavily_api_key: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    num_topics: int = DEFAULT_MAX_TOPICS,
    *,
    max_topic_chars: int = DEFAULT_MAX_TOPIC_CHARS,
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_web_chars: int = DEFAULT_MAX_WEB_CHARS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    cache: QuizCache | None = None,
) -> str:
    """Backward-compatible wrapper returning bounded web context string."""
    return search_topics_with_sources(
        text=text,
        tavily_api_key=tavily_api_key,
        model=model,
        base_url=base_url,
        num_topics=num_topics,
        max_topic_chars=max_topic_chars,
        max_snippet_chars=max_snippet_chars,
        max_web_chars=max_web_chars,
        timeout=timeout,
        cache=cache,
    ).context


def generate_quiz(
    text: str,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
    num_questions: int = DEFAULT_QUESTIONS,
    difficulty: str = "medium",
    temperature: float = 0.7,
    web_context: str = "",
    *,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
    max_web_chars: int = DEFAULT_MAX_WEB_CHARS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allowed_urls: Iterable[str] | None = None,
    cache: QuizCache | None = None,
    reuse_saved: bool = False,
    status: Callable[[str], None] = lambda message: None,
) -> Quiz:
    """Generate a validated, bounded multiple-choice quiz via ChatOllama.

    Every call makes new questions. With `reuse_saved`, a quiz already in
    `cache` for the same text and settings is returned instead. `status`
    receives one line saying which of the two happened.
    """
    bounded_web = web_context
    if bounded_web and max_web_chars > 0 and len(bounded_web) > max_web_chars:
        bounded_web, _ = bound_text(bounded_web, max_chars=max_web_chars)

    system_prompt = WEB_ENHANCED_SYSTEM_PROMPT if bounded_web else SYSTEM_PROMPT
    bounded_text, plan = compute_prompt_plan(
        text,
        num_questions=num_questions,
        max_input_chars=max_input_chars,
        web_context=bounded_web,
        system_prompt_chars=len(system_prompt),
    )

    cache_payload = {
        "text": bounded_text,
        "web_context": bounded_web,
        "model": model,
        "num_questions": num_questions,
        "difficulty": difficulty,
        "temperature": round(temperature, 4),
    }
    if cache is not None and reuse_saved:
        cached = cache.get("quiz", cache_payload)
        if cached is not None:
            status("Reusing the saved quiz for this text. Run without --reuse for new questions.")
            return Quiz.model_validate(cached)
    status(f"Generating {num_questions} questions with {model}...")

    ChatOllama, HumanMessage, SystemMessage = _import_chat_ollama()

    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        num_predict=plan.num_predict,
        num_ctx=plan.num_ctx,
        client_kwargs={"timeout": timeout},
    )
    structured_llm = llm.with_structured_output(Quiz)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=build_quiz_prompt(bounded_text, num_questions, difficulty, bounded_web)
        ),
    ]

    raw_quiz = structured_llm.invoke(messages)
    quiz = raw_quiz if isinstance(raw_quiz, Quiz) else Quiz.model_validate(raw_quiz)
    quiz = quiz.trim_questions(num_questions)

    if allowed_urls is not None:
        quiz = quiz.sanitize_sources(allowed_urls)
    elif not bounded_web:
        # Without web research, strip any hallucinated source URLs.
        quiz = quiz.sanitize_sources(())

    if cache is not None:
        try:
            cache.set("quiz", cache_payload, quiz.model_dump())
        except OSError as exc:
            # The quiz is ready. Failing to keep a copy must not lose it.
            status(f"Could not keep a copy of this quiz for --reuse: {exc}")

    return quiz
