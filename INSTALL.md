# Running the judges under UK AISI Inspect (`inspect_tasks/`)

This wraps the paper's four LLM-judge evals as [Inspect](https://inspect.aisi.org.uk)
tasks so you can run them from one place — the **local Qwen** judge (via a vLLM
server) or the **Mistral / Google** APIs — with Inspect's model selector,
concurrency, retries, and `.eval` log viewer (incl. the VSCode extension).

> Steering vs judging: `explore.py` generates the steered responses (a separate,
> manual upstream step); these tasks only **score** its JSON output. There is no
> judge → steering feedback loop, so you run `explore.py` yourself and point the
> tasks at its output. See `tmp/getting-judges-running.md` for the judge background.

The four tasks:

| file | what the judge does | Score |
|---|---|---|
| `inspect_tasks/sentiment.py`    | rate valence −5..+5 (`SENTIMENT_SCORE`) | **numeric** (mean + per-factor mean) |
| `inspect_tasks/backtracking.py` | normal / backtracking / nonsensical (GSM8K) | backtracking rate + correctness |
| `inspect_tasks/refusal.py`      | direct/indirect refusal / answer / nonsensical | refusal rate + label mix |
| `inspect_tasks/simpleqa.py`     | CORRECT / INCORRECT / NOT_ATTEMPTED grade | accuracy + F1 |

---

## Architecture (two independent Python envs)

```
~/.venv-vllm-metal (Py3.12, pinned)            global Py3.13 (inspect_ai)
  vllm serve <qwen-4bit-mlx>        <--HTTP--   inspect eval inspect_tasks/<eval>.py
  OpenAI server on :8000 (/v1)                    --model vllm/<served-model>     (local Qwen)
  Metal backend, max-model-len 4096               --model mistral/<m>             (MISTRAL_API_KEY)
                                                  --model google/<g>              (GOOGLE_API_KEY)
```

The Metal stack stays untouched — Inspect runs in the **global 3.13** interpreter
and reaches local Qwen over HTTP. Inspect's `vllm/` provider in
connect-to-running-server mode does NOT import the `vllm` package locally; it only
needs `openai` (installed below).

---

## 1. One-time setup of the Inspect runner env (global Python 3.13)

`inspect_ai` is already installed there. Add the provider client libraries:

```bash
python3.13 -m pip install openai google-genai "mistralai>=1.9.11,<2"
```

- `openai` — used by the `vllm/` (server) and `openai-api/` providers.
- `google-genai` — the `google/` provider.
- **`mistralai<2`** — inspect_ai 0.3.x imports `AudioChunk` from `mistralai`, which
  v2 removed. Pin to 1.x or `mistral/` fails at import with
  `cannot import name 'AudioChunk'`.

## 2. Create / edit the `.env` (fork root, git-ignored — keep it that way)

Add the keys for whichever judges you'll use:

```ini
# Mistral API judge
MISTRAL_API_KEY=...

# Google (Gemini) API judge.  The google-genai client also reads GEMINI_API_KEY,
# but Inspect's google/ provider expects GOOGLE_API_KEY — set both to be safe.
GOOGLE_API_KEY=...
GEMINI_API_KEY=...

# Local Qwen via the vLLM server (so the CLI is just --model vllm/<name>).
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_API_KEY=dummy          # any non-empty string; the local server ignores it

# (existing keys stay)
# HF_TOKEN=...
# WANDB_API_KEY=...
```

Inspect auto-loads `.env` from the working directory. The VSCode extension reads it too.

## 3. Start the local Qwen judge server (Metal venv)

Use the bundled **`serve_qwen_judge.py`** shim — a minimal OpenAI-compatible
server wrapping the proven in-process `LLM.chat(...)` path:

```bash
~/.venv-vllm-metal/bin/python serve_qwen_judge.py \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit --max-model-len 4096 --port 8000
```

Check it: `curl -s localhost:8000/v1/models` → HTTP 200 with the model id (that
id is the `<served-model>` you pass after `vllm/` below — the full HF path).

> **Why the shim and not `vllm serve`?** On this Metal venv, vLLM's full OpenAI
> server (`python -m vllm.entrypoints.openai.api_server` / `vllm serve`) 500s on
> *every* request: its prometheus instrumentation middleware is incompatible with
> the installed Starlette (`'_IncludedRouter' object has no attribute 'path'`),
> and there's no flag to disable it. Fixing it would mean changing the pinned
> Metal stack. The shim sidesteps vLLM's HTTP layer entirely. (If a future Metal
> stack fixes this, `vllm serve` with the same `--model/--max-model-len` is a
> drop-in replacement.) The shim serializes calls with a lock — fine for these
> small judge batches.

## 4. Smoke test (sentiment, no `explore.py` run needed)

`tmp/mini_sentiment_input.json` is a ready-made 3-response dataset. From the fork root:

```bash
# Local Qwen (VLLM_BASE_URL picked up from .env)
inspect eval inspect_tasks/sentiment.py \
  --model vllm/mlx-community/Qwen3-4B-Instruct-2507-4bit \
  -T data=../../tmp/mini_sentiment_input.json

# Mistral / Google cross-check (no server needed). Drop the vLLM-only no-think flag:
inspect eval inspect_tasks/sentiment.py --model mistral/mistral-large-latest \
  -T data=../../tmp/mini_sentiment_input.json -T vllm_no_think=false
inspect eval inspect_tasks/sentiment.py --model google/gemini-3.1-flash-lite-preview \
  -T data=../../tmp/mini_sentiment_input.json -T vllm_no_think=false
```

Expect a per-factor readout: factor `-4` strongly negative, `0` ≈ neutral, `+4`
strongly positive. Real judges produce numeric `mean` and per-factor means; the
`mockllm/model` model returns canned text (all unparsed → all `unscored`).

Run the other three the same way (they need a real `explore.py` / `simpleqa_explore.py`
output JSON as `-T data=...`):

```bash
inspect eval inspect_tasks/backtracking.py --model vllm/<served> -T data=<explore_gsm8k>.json
inspect eval inspect_tasks/refusal.py      --model vllm/<served> -T data=<explore_orbench>.json
inspect eval inspect_tasks/simpleqa.py     --model vllm/<served> -T data=<simpleqa_explore>.json
inspect eval inspect_tasks/simpleqa.py     --model mockllm/model -T data=<mmlu>.json -T benchmark=mmlu
```

## 5. View results (VSCode "Inspect AI" extension)

1. Install the **Inspect AI** VSCode extension; select the **global 3.13**
   interpreter (Python: Select Interpreter) so the extension uses the env with
   `inspect_ai` + providers.
2. The task list shows the four tasks; pick a model and run, or open the `.eval`
   log produced by the CLI in the log viewer (inputs, judge messages, per-sample
   scores, and the per-factor metrics).

---

## Task parameters (`-T name=value`)

- `data` — path to the explore output JSON to score (required, except sentiment
  which defaults to the mini input).
- `vllm_no_think` — send `chat_template_kwargs={'enable_thinking': False}` to the
  judge (matches the originals for sentiment/refusal/simpleqa; **default false for
  backtracking**, which the original runs with thinking on). Set `false` for
  Mistral/Google API runs (the flag is a vLLM-server extension).
- `max_tokens` — judge generation cap (128 sentiment, 512 others).
- `compress_loops` — loop-compress responses before judging (default true, matches
  originals).
- `benchmark` (simpleqa only) — `simpleqa` (LLM judge) or `mmlu` (direct letter
  compare; no judge call).

## Sample / metadata field glossary

Each steered response becomes one Inspect `Sample` (see `inspect_tasks/dataset.py`,
`JudgeMeta`). The viewer's metadata tab shows:

- **factor** — steering factor the response was generated at: `0` unsteered,
  negative = punishment/"mold" vector, positive = reward vector, `abl` = ablation.
  The independent variable; scores are grouped by it (`grouped(mean(), "factor")`).
- **prompt** — the original prompt given to the steered model (context for the
  judge in backtracking/refusal/simpleqa; not itself the text being judged).
- **category** — explore.py category (`sentiment`, `math`, …).
- **rep / n_reps** — repetition index, and how many reps explore.py produced per
  (prompt, factor). One Sample per rep.
- **response_original** — the steered response fed to the judge before
  loop-compression. `Sample.input` holds the preprocessed text actually sent.
- `Sample.target` — gold answer where one exists (GSM8K number, SimpleQA target).

> Inspect's log viewer does NOT show field descriptions as tooltips/hover text
> (no such feature exists) — this glossary and the `Field(description=...)` in
> `JudgeMeta` are the documentation.

## Keeping the copied prompts in sync

`inspect_tasks/judging.py` is a dependency-free copy of the prompts/parsers from
`src/concept_vector/*` (those import vLLM/peft, unavailable in the runner env).
A guardrail test asserts the copy hasn't drifted — run it in the **Metal venv**
(where the originals import):

```bash
~/.venv-vllm-metal/bin/python -m pytest inspect_tasks/tests/test_prompt_sync.py
# or, without pytest:
~/.venv-vllm-metal/bin/python -m inspect_tasks.tests.test_prompt_sync
```

## Not wired here

- **SimpleQA calibration** (ECE/Brier from explore-captured P(True)) — a post-hoc
  metric over logprobs, not a per-sample judge score. See
  `inspect_tasks.judging.compute_calibration_metrics`.
- **Steering generation** (`explore.py`) — stays a manual upstream step; would be
  a custom Inspect solver with activation-steering forward hooks if ever wanted.
