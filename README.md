# langchain-quiz

A practical CLI and reusable study workflow that generates validated multiple-choice quizzes from text using LangChain and local LLMs via Ollama, with optional Tavily web enrichment, bounded prompts, content-addressed caching, and offline review/export.

## Quick Start

```bash
pip install -r requirements.txt
python quiz.py sample.txt --save jwst_quiz.json
```

Or install as a CLI package:

```bash
# Offline study/export only (minimal install, no LangChain needed)
pip install -e .

# Full generation + web enrichment
pip install -e ".[web]"
langchain-quiz sample.txt --save jwst_quiz.json
```

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally with a structured-output-capable model pulled (default: `llama3.1`; lightweight alternative: `llama3.2` or `qwen3:8b`) — **not required** for offline study (`--from-quiz`), exports, or `--dry-run`

## Usage

```bash
# Generate, save, and take an interactive quiz
python quiz.py sample.txt --save jwst_quiz.json

# Preview normalized bounds and token/context budget without calling Ollama
python quiz.py sample.txt --dry-run
python quiz.py sample.txt --dry-run --json

# Pipe clean JSON to jq (status logs go to stderr, stdout is pure JSON)
python quiz.py sample.txt --json | jq .

# Study a saved quiz completely offline (shuffle answers, retry missed questions)
python quiz.py --from-quiz jwst_quiz.json --shuffle --seed 42 --retry-missed --save-results session.json

# Export a reusable Markdown worksheet or Anki flashcard TSV deck
python quiz.py --from-quiz jwst_quiz.json --export-md study_sheet.md --export-anki jwst.tsv --json > /dev/null

# Customize model, bounds, and web-enriched mode
python quiz.py article.txt -m llama3.2 -n 10 -d hard --max-input-chars 8000
python quiz.py article.txt --web --tavily-key tvly-YOUR_KEY --max-topics 3 --max-web-chars 3000
```

## Options

| Flag | Description | Default |
|------|-------------|---------|
| `-m, --model` | Ollama model name | `llama3.1` |
| `-u, --url` | Ollama base URL | `http://localhost:11434` |
| `-n, --num-questions` | Number of questions (`1`–`25`) | `5` |
| `-d, --difficulty` | `easy`, `medium`, or `hard` | `medium` |
| `-t, --temperature` | LLM sampling temperature (`0.0`–`2.0`) | `0.7` |
| `--json` | Output pure JSON to stdout (logs go to stderr) | off |
| `--dry-run` | Show normalized input & token/context bounds without calling Ollama/Tavily | off |
| `--from-quiz PATH` | Load a saved quiz JSON for offline study/export | - |
| `--save PATH` | Save quiz JSON to disk | - |
| `--export-md PATH` | Export Markdown study worksheet + answer key | - |
| `--export-anki PATH` | Export Anki-importable `Front<TAB>Back` TSV flashcards | - |
| `--save-results PATH` | Save interactive study session results as JSON | - |
| `--shuffle` | Shuffle question order and answer options (remaps `correct_index`) | off |
| `--seed INT` | Deterministic RNG seed for `--shuffle` | - |
| `--retry-missed` | Re-quiz missed questions until mastered | off |
| `--web` | Enrich questions with concurrent, bounded Tavily web search | off |
| `--tavily-key` | Tavily API key (also reads `TAVILY_API_KEY` env var) | - |
| `--max-input-chars` | Cap source text characters sent to LLM (`200`–`48000`) | `12000` |
| `--max-web-chars` | Cap total web context characters (`0`–`12000`) | `3000` |
| `--max-topics` | Cap web search topics (`1`–`5`) | `3` |
| `--timeout` | HTTP timeout in seconds for Ollama requests | `120.0` |
| `--cache-dir PATH` | Custom directory for content-addressed cache | `~/.cache/langchain-quiz` |
| `--no-cache` | Bypass reading/writing local cache | off |
| `-q, --quiet` | Suppress progress output on stderr | off |

## Performance & Reliability Controls

- **Lazy LangChain imports:** CLI `--help`, `--dry-run`, `--from-quiz`, and exports run instantly without importing `langchain-ollama` or `langchain-tavily`.
- **Bounded input & output:** Long documents are normalized and excerpted across start, middle, and end up to `--max-input-chars`; `ChatOllama` receives scaled `num_predict`, `num_ctx`, and `client_kwargs={"timeout": ...}`.
- **Bounded concurrent web search:** `--web` caps topic-extraction input (4,000 chars), deduplicates & clamps topics, queries Tavily concurrently, deduplicates URLs, caps snippet/total context length, and strips hallucinated URLs not returned by Tavily.
- **Content-addressed caching:** Repeated runs on identical bounded inputs reuse cached web search and quiz results locally (bounded to 100 entries, bypassable with `--no-cache`).
- **Validated schemas & clean I/O:** Rejects blank questions/options and duplicate choices, guards against empty quizzes, handles UTF-8 explicitly, and keeps `stdout` free of progress text.

## Running Offline Tests

All unit and CLI tests run deterministically offline with zero live LLM or network calls:

```bash
pip install pydantic pytest
python -m pytest -v
```

## JSON Output Format

```json
{
  "questions": [
    {
      "question": "What is the primary mirror of the JWST made of?",
      "options": ["Aluminum", "Gold-plated beryllium", "Glass", "Carbon fiber"],
      "correct_index": 1,
      "explanation": "The JWST uses 18 hexagonal gold-plated beryllium segments...",
      "sources": ["https://example.com/jwst-specs"]
    }
  ]
}
```

## Related

See [QuizMe](https://github.com/LLRHook/quizme) for a Chrome extension that generates quizzes directly from any web page.
