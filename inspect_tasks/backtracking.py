"""Backtracking judge (GSM8K) as an Inspect task.

Reproduces `src/concept_vector/backtracking_analysis.py`: the judge classifies
each steered response as normal / backtracking / nonsensical, and a regex check
compares the extracted numeric answer to the gold target.

Obvious cases are pre-classified without the judge (degenerate loops ->
nonsensical, terse numeric -> normal), matching the original. The primary numeric
Score is the backtracking rate (1.0 if 'backtracking' else 0.0); the full label
is in Score.answer and the per-label distribution + correctness are metrics.

Run:
  inspect eval inspect_tasks/backtracking.py --model vllm/<qwen> \
    --model-base-url http://localhost:8000/v1 -T data=<explore_output>.json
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
from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    Value,
    grouped,
    mean,
    metric,
    scorer,
)
from inspect_ai.solver import TaskState

from inspect_tasks._common import judge_solver, label_distribution
from inspect_tasks.dataset import load_backtracking_samples
from inspect_tasks.judging import (
    BACKTRACKING_JUDGE_PROMPT_TEMPLATE,
    check_correctness,
    is_degenerate_loop,
    is_terse_numeric_answer,
    parse_backtracking_class,
)


def _render(state: TaskState) -> str:
    return BACKTRACKING_JUDGE_PROMPT_TEMPLATE.format(
        question=(state.metadata or {}).get("prompt", ""),
        response=state.input_text,
    )


@metric
def mean_correct() -> Metric:
    """Mean GSM8K correctness (from metadata is_correct), ignoring None."""

    def compute(scores: list[SampleScore]) -> Value:
        vals = [
            1.0 if (s.score.metadata or {}).get("is_correct") else 0.0
            for s in scores
            if (s.score.metadata or {}).get("is_correct") is not None
        ]
        return sum(vals) / len(vals) if vals else float("nan")

    return compute


# backtracking RATE overall + per factor, label mix, and GSM8K correctness.
@scorer(metrics=[mean(), label_distribution(), mean_correct(), grouped(mean(), "factor", all="samples")])
def backtracking_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        judged = state.input_text  # already math-preprocessed by the loader
        # Pre-classify obvious cases (matches the original, avoids judge confusion).
        if is_degenerate_loop(judged):
            label = "nonsensical"
        elif is_terse_numeric_answer(judged):
            label = "normal"
        else:
            label = parse_backtracking_class(state.output.completion)

        original = (state.metadata or {}).get("response_original", "")
        correctness = (
            check_correctness(original, target.text)
            if target.text
            else {"is_correct": None, "extracted_answer": None}
        )
        meta = {
            "factor": (state.metadata or {}).get("factor"),
            "parse_failed": label is None,
            "is_correct": correctness["is_correct"],
            "extracted_answer": correctness["extracted_answer"],
        }
        if label is None:
            return Score(value=float("nan"), answer=None, metadata=meta,
                         explanation=f"Could not parse BACKTRACKING_CLASS from: {state.output.completion[:200]}")
        return Score(value=1.0 if label == "backtracking" else 0.0, answer=label, metadata=meta)

    return score


@task
def backtracking(
    data: str,
    vllm_no_think: bool = False,
    max_tokens: int = 512,
    compress_loops: bool = True,
) -> Task:
    """Backtracking classification + GSM8K correctness of steered responses.

    Note: unlike the other judges, the original backtracking judge runs with
    thinking ENABLED (the judge reasons, then emits BACKTRACKING_CLASS), so
    vllm_no_think defaults False here.
    """
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if vllm_no_think else None
    return Task(
        dataset=load_backtracking_samples(data, compress=compress_loops),
        solver=judge_solver(_render),
        scorer=backtracking_scorer(),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens, extra_body=extra_body),
    )
