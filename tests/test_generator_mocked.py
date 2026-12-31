"""Mocked LangChain/Tavily tests verifying bounds, concurrency, caching, and source filtering."""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

from langchain_quiz.cache import QuizCache
from langchain_quiz.generator import generate_quiz, search_topics, search_topics_with_sources


def _install_fake_langchain(monkeypatch, *, search_delay: float = 0.0):
    state = {
        "chat_inits": [],
        "invokes": [],
        "tavily_queries": [],
        "max_concurrent_searches": 0,
    }
    lock = threading.Lock()
    active = 0

    lc_core_msg = types.ModuleType("langchain_core.messages")

    class _Msg:
        def __init__(self, content: str) -> None:
            self.content = content

    lc_core_msg.HumanMessage = _Msg
    lc_core_msg.SystemMessage = _Msg
    lc_core = types.ModuleType("langchain_core")
    lc_core.messages = lc_core_msg

    lc_ollama = types.ModuleType("langchain_ollama")

    class FakeChatOllama:
        def __init__(self, **kwargs) -> None:
            state["chat_inits"].append(kwargs)

        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, messages):
                    chars = sum(len(m.content) for m in messages)
                    state["invokes"].append({"schema": schema.__name__, "chars": chars})
                    if schema.__name__ == "TopicList":
                        return schema(
                            topics=[
                                "JWST infrared",
                                "jwst infrared",
                                "Lagrange L2",
                                "NIRCam",
                                "MIRI",
                                "Ariane 5",
                                "Lagrange L2",
                            ]
                        )
                    return schema(
                        questions=[
                            {
                                "question": f"Question {i}?",
                                "options": ["Opt A", "Opt B", "Opt C", "Opt D"],
                                "correct_index": 1,
                                "explanation": f"Explanation {i}.",
                                "sources": [
                                    "https://example.com/1",
                                    "https://hallucinated.invalid/fake",
                                ],
                            }
                            for i in range(1, 5)
                        ]
                    )

            return _Runner()

    lc_ollama.ChatOllama = FakeChatOllama

    lc_tavily = types.ModuleType("langchain_tavily")

    class FakeTavilySearch:
        def __init__(self, **kwargs) -> None:
            pass

        def invoke(self, payload):
            nonlocal active
            query = payload["query"]
            with lock:
                active += 1
                state["max_concurrent_searches"] = max(state["max_concurrent_searches"], active)
                state["tavily_queries"].append(query)
                idx = len(state["tavily_queries"])
            try:
                if search_delay > 0:
                    time.sleep(search_delay)
                return {
                    "results": [
                        {
                            "url": "https://example.com/1",
                            "content": f"Primary detail about {query}. " * 80,
                        },
                        {
                            "url": f"https://example.com/{idx + 1}",
                            "content": f"Secondary detail about {query}. " * 80,
                        },
                    ]
                }
            finally:
                with lock:
                    active -= 1

    lc_tavily.TavilySearch = FakeTavilySearch

    monkeypatch.setitem(sys.modules, "langchain_core", lc_core)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", lc_core_msg)
    monkeypatch.setitem(sys.modules, "langchain_ollama", lc_ollama)
    monkeypatch.setitem(sys.modules, "langchain_tavily", lc_tavily)
    return state


def test_bounded_web_search_dedupes_runs_concurrently_and_filters_hallucinated_sources(
    monkeypatch, tmp_path
) -> None:
    state = _install_fake_langchain(monkeypatch, search_delay=0.05)
    sample = (Path(__file__).resolve().parent.parent / "sample.txt").read_text(encoding="utf-8")
    large_doc = ("\n\n   \n\n".join([sample] * 55))

    cache = QuizCache(tmp_path / "cache")
    search_res = search_topics_with_sources(
        large_doc,
        tavily_api_key="synthetic-key",
        num_topics=3,
        max_topic_chars=4000,
        max_snippet_chars=600,
        max_web_chars=3000,
        timeout=45.0,
        cache=cache,
    )

    assert search_res.search_calls == 3
    assert search_res.topics == ["JWST infrared", "Lagrange L2", "NIRCam"]
    assert len(state["tavily_queries"]) == 3
    assert state["max_concurrent_searches"] >= 2
    assert len(search_res.context) <= 3000
    assert state["invokes"][0]["chars"] <= 4300

    quiz = generate_quiz(
        large_doc,
        num_questions=2,
        web_context=search_res.context,
        max_input_chars=12000,
        max_web_chars=3000,
        timeout=45.0,
        allowed_urls=search_res.urls,
        cache=cache,
    )

    # Extra LLM questions trimmed to requested num_questions=2.
    assert len(quiz.questions) == 2
    # Hallucinated URL stripped, retrieved URL preserved.
    assert quiz.questions[0].sources == ["https://example.com/1"]

    # ChatOllama received explicit bounded parameters and timeout.
    quiz_init = state["chat_inits"][-1]
    assert quiz_init["num_predict"] == 560
    assert quiz_init["num_ctx"] >= 4096
    assert quiz_init["client_kwargs"] == {"timeout": 45.0}

    # Repeat calls hit cache with zero additional LLM or Tavily calls.
    before_llm = len(state["invokes"])
    before_tavily = len(state["tavily_queries"])
    cached_search = search_topics_with_sources(
        large_doc,
        tavily_api_key="synthetic-key",
        num_topics=3,
        max_topic_chars=4000,
        max_snippet_chars=600,
        max_web_chars=3000,
        timeout=45.0,
        cache=cache,
    )
    cached_quiz = generate_quiz(
        large_doc,
        num_questions=2,
        web_context=cached_search.context,
        max_input_chars=12000,
        max_web_chars=3000,
        timeout=45.0,
        allowed_urls=cached_search.urls,
        cache=cache,
    )
    assert cached_search.cache_hit is True
    assert cached_quiz.model_dump() == quiz.model_dump()
    assert len(state["invokes"]) == before_llm
    assert len(state["tavily_queries"]) == before_tavily


def test_search_topics_backward_compatible_return_type(monkeypatch) -> None:
    _install_fake_langchain(monkeypatch)
    context = search_topics("James Webb Space Telescope infrared astronomy " * 5, "synthetic-key")
    assert isinstance(context, str)
    assert "[Source: https://example.com/1]" in context


def test_generate_quiz_strips_hallucinated_sources_when_no_web_context(monkeypatch) -> None:
    _install_fake_langchain(monkeypatch)
    quiz = generate_quiz("James Webb Space Telescope infrared astronomy " * 5, num_questions=2)
    assert all(q.sources == [] for q in quiz.questions)
