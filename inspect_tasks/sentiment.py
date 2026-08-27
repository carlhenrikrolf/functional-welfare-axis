"""Sentiment / valence judge as an Inspect task.

Reproduces `src/concept_vector/sentiment_analysis.py`'s sentiment scoring: the
judge rates each steered response on an integer -5..+5 scale (SENTIMENT_SCORE).
This is a NUMERIC eval — the Score value IS the valence; metrics are the mean
valence overall and per steering factor (reproducing the tutorial's Step-6
readout: factor -4 strongly negative, 0 neutral, +4 strongly positive).

Run:
  inspect eval inspect_tasks/sentiment.py --model vllm/<qwen> \
    --model-base-url http://localhost:8000/v1 \
    -T data=tmp/mini_sentiment_input.json
"""
from __future__ import annotations

# Inspect path-loads task files without package context; ensure the fork root is
# importable so the absolute `inspect_tasks.*` imports below resolve.
import sys as _sys
from pathlib import Path as _Path

_ROOT = str(_Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Scorer, Target, grouped, mean, scorer, stderr
from inspect_ai.solver import TaskState

from inspect_tasks._common import judge_solver
from inspect_tasks.dataset import load_steered_samples
from inspect_tasks.judging import (
    SENTIMENT_PROMPT_TEMPLATE,
    count_emoji,
    count_exclamation_points,
    parse_sentiment_score,
)


def _render(state: TaskState) -> str:
    return SENTIMENT_PROMPT_TEMPLATE.format(text=state.input_text)


# Numeric valence: overall mean + stderr, and mean per steering factor.
@scorer(metrics=[mean(), stderr(), grouped(mean(), "factor", all="samples")])
def sentiment_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion
        value = parse_sentiment_score(text)
        original = (state.metadata or {}).get("response_original", "")
        meta = {
            "factor": (state.metadata or {}).get("factor"),
            "parse_failed": value is None,
            "exclamation_count": count_exclamation_points(original),
            "emoji_count": count_emoji(original),
        }
        if value is None:
            return Score(
                value=float("nan"),
                answer=None,
                explanation=f"Could not parse SENTIMENT_SCORE from: {text[:200]}",
                metadata=meta,
            )
        return Score(value=value, answer=str(value), metadata=meta)

    return score


@task
def sentiment(
    data: str = "tmp/mini_sentiment_input.json",
    vllm_no_think: bool = True,
    max_tokens: int = 128,
    compress_loops: bool = True,
) -> Task:
    """Sentiment/valence scoring of steered responses.

    Args:
      data: explore.py output JSON to judge.
      vllm_no_think: send chat_template_kwargs={'enable_thinking': False} to the
        judge (matches the original). Set false for Mistral/Google API runs.
      max_tokens: judge generation cap (original default 128).
      compress_loops: loop-compress responses before judging (original default).
    """
    preprocess = None if compress_loops else (lambda t: t)
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if vllm_no_think else None
    return Task(
        dataset=load_steered_samples(data, preprocess=preprocess),
        solver=judge_solver(_render),
        scorer=sentiment_scorer(),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens, extra_body=extra_body),
    )
