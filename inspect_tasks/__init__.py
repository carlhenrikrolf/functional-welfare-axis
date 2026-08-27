"""Inspect AI tasks for the functional-welfare-axis judge/eval pipeline.

This package wraps the paper's four LLM-judge evals (sentiment, backtracking,
refusal, simpleqa) as UK AISI Inspect tasks so they can be run from one place
(local Qwen via a vLLM server, or the Mistral / Google APIs) with Inspect's
model selector, concurrency, retries, and `.eval` log viewer.

Design notes:
- `judging.py` is a dependency-free copy of the prompts/parsers/metrics from
  `src/concept_vector/*` (those modules `import vllm` at top level and sit behind
  a `peft`-importing package `__init__`, neither of which is installed in the
  Inspect runner env). `tests/test_prompt_sync.py` guards the copy against drift.
- The judge is the *model-under-test* (`--model`): a solver renders the eval's
  prompt from the precomputed steered response, `generate()` runs the judge, and
  a scorer parses the judge's text. Swapping `--model` swaps the judge backend.
- Steering generation (`explore.py`) is a *separate, upstream* manual step; these
  tasks only score its JSON output. There is no judge -> steering feedback loop.
"""
