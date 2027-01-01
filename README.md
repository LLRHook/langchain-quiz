# langchain-quiz

A practical CLI and reusable study workflow that generates validated multiple-choice quizzes from text using LangChain and local LLMs via Ollama, with optional Tavily web enrichment, bounded prompts, content-addressed caching, and offline review/export.

## Continue a daily review

Use the same progress file here and in [QuizMe's offline review page](https://github.com/LLRHook/quizme). Python 3.11+ and Pydantic 2 are sufficient. Neither an account nor a model is needed. To try a two-day example with fixed local dates, run the following from this checkout.

```bash
python quiz.py review examples/beacons.json --status --as-of 2027-01-01
python quiz.py review examples/beacons.json --out day-one.json --as-of 2027-01-01
python quiz.py review day-one.json --out day-two.json --as-of 2027-01-02
```

Answer `A` and `B` in the first session. Only the second question returns tomorrow. Answer `C` then to schedule its next review for January 5. The first question returns January 4. Open `day-two.json` in QuizMe or use `langchain-quiz review day-two.json` after installing the package.

- **Status** is the default. It prints counts and the next date as JSON without exposing question text. Omit `--as-of` for the local calendar day.
- **Study** with `--out NEW.json`. The oldest due questions come first, followed by new ones. Use `--limit 1` through `--limit 100` to change the default round of ten. Finish the round to save. If you quit, or nothing is due, no file is created. Existing files are never overwritten.
- **Return dates** use a simple rule. Misses return tomorrow. Correct answers advance the interval to 3, 7, 14, then 30 days. A miss resets the streak. Practice with `--study` for an extra round without changing these dates.
- **Portability** uses a `quizme-review/v1` JSON file. Each reviewed question carries `seen`, `correct`, `streak`, `last` and `due` under `review`. Unseen questions have no record or a null one. Imported source links remain in the file. Keep the file private. Daily review accepts up to 10,000 questions and 16 MiB, with room needed for progress.

## Study a saved deck offline

With Python 3.11+ and Pydantic 2 installed, try the two-question fictional deck from the checkout.

```bash
python quiz.py --study examples/beacons.json --save-missed review.json
```

Enter `A` and then `B` to get one right and one wrong. The CLI saves just the second question in `review.json`. Open that file in a new session and try it until you get it right.

```bash
python quiz.py --study review.json --retry-missed
```

Use any saved [QuizMe JSON deck](#json-output-format), including a single question. Each question needs four distinct options, a zero-based integer `correct_index`, and an explanation. The `sources` list is optional. Study reads answers from the terminal or one per line on stdin. It uses no provider, network, account, or cache and writes only the files you request.

- Answer with `A`–`D` or `1`–`4`. Invalid answers prompt again without affecting the score.
- `--save-missed PATH` keeps each first-round mistake once, even if you correct it with `--retry-missed`. A perfect first round creates no review file. Choose a new path each time. Study refuses existing files before the first prompt, including an earlier review deck.
- `--shuffle --seed 42` shuffles questions and options. Saved decks use the displayed order with the correct answer index adjusted. Add `--save-results PATH` for a separate score and attempt log. Its `missed_indices` reflect the final round.
- `Q`, end of input, or Ctrl+C at the prompt ends study with a nonzero exit and skips the review deck. A requested results log records the incomplete session and excludes unanswered questions from misses. Requested full-deck exports are written before study starts.

`--from-quiz PATH --save-missed FILE` also starts an offline session. Use `--from-quiz PATH --json` for noninteractive JSON output. Explicit study accepts `--save`, Markdown and Anki exports alongside piped answers and rejects generation input, `--web`, `--dry-run`, and `--json`.

## Generate a new deck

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
| `--study PATH` | Start an offline session from a saved JSON deck | - |
| `--from-quiz PATH` | Load a saved quiz JSON for offline study/export | - |
| `--save-missed PATH` | Save first-round mistakes as a new deck after completing study | - |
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
| `--reuse` | Reuse the last quiz made from the same text and settings | off |
| `--no-cache` | Bypass reading/writing local cache | off |
| `-q, --quiet` | Suppress progress output on stderr | off |

## Performance & Reliability Controls

- **Lazy LangChain imports:** CLI `--help`, `--dry-run`, `--from-quiz`, and exports run instantly without importing `langchain-ollama` or `langchain-tavily`.
- **Bounded input & output:** Long documents are normalized and excerpted across start, middle, and end up to `--max-input-chars`; `ChatOllama` receives scaled `num_predict`, `num_ctx`, and `client_kwargs={"timeout": ...}`.
- **Bounded concurrent web search:** `--web` caps topic-extraction input (4,000 chars), deduplicates & clamps topics, queries Tavily concurrently, deduplicates URLs, caps snippet/total context length, and strips hallucinated URLs not returned by Tavily.
- **Content-addressed caching:** Every run makes new questions. Add `--reuse` to get the last quiz for the same text and settings back without a model call; a message on stderr says when that happens. Web search results for the same text are reused automatically. The cache holds 100 entries and `--no-cache` turns it off.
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
