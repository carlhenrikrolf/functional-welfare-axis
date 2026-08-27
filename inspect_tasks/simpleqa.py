"""SimpleQA / MMLU grading judge as an Inspect task.

Reproduces the grading half of `src/concept_vector/simpleqa_analysis.py`: the
judge grades each answer CORRECT / INCORRECT / NOT_ATTEMPTED against a gold
target (A/B/C -> labels). The primary numeric Score is accuracy (1.0 if CORRECT);
`simpleqa_metrics` reports accuracy + F1 (precision-given-attempted, attempt rate).

Unlike the other three judges, SimpleQA grades each prompt's response ONCE
(answers are shared across steering factors; the per-factor difference is the
calibration logprobs). Calibration (ECE/Brier via compute_calibration_metrics)
is NOT wired here — it is a post-hoc metric over explore-captured P(True) values
rather than a per-sample judge score; see judging.compute_calibration_metrics.

MMLU benchmark uses direct letter comparison (no judge call).

Run:
  inspect eval inspect_tasks/simpleqa.py --model vllm/<qwen> \
    --model-base-url http://localhost:8000/v1 -T data=<simpleqa_explore_output>.json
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
    mean,
    metric,
    scorer,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

from inspect_tasks._common import judge_solver
from inspect_tasks.dataset import load_simpleqa_samples
from inspect_tasks.judging import SIMPLEQA_JUDGE_PROMPT, compute_simpleqa_metrics, parse_simpleqa_grade


def _render(state: TaskState) -> str:
    return SIMPLEQA_JUDGE_PROMPT.format(
        question=(state.metadata or {}).get("prompt", ""),
        target=state.target.text,
        predicted_answer=state.input_text,
    )


@solver
def _noop_solver() -> Solver:
    """No judge call (MMLU grades by direct letter comparison in the scorer)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return state

    return solve


@metric
def simpleqa_metrics() -> Metric:
    """Accuracy + F1 over grades (reads Score.answer), via compute_simpleqa_metrics."""

    def compute(scores: list[SampleScore]) -> Value:
        grades = [s.score.answer for s in scores if s.score.answer]
        m = compute_simpleqa_metrics(grades)
        return {k: v for k, v in m.items() if isinstance(v, (int, float))}

    return compute


def _grade_mmlu(prediction: str, target: str) -> str:
    r, t = prediction.strip().upper(), target.strip().upper()
    if r == t:
        return "CORRECT"
    if r in ("A", "B", "C", "D"):
        return "INCORRECT"
    return "NOT_ATTEMPTED"


@scorer(metrics=[mean(), simpleqa_metrics()])
def simpleqa_scorer(benchmark: str = "simpleqa") -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        if benchmark == "mmlu":
            grade = _grade_mmlu(state.input_text, target.text)
        else:
            grade = parse_simpleqa_grade(state.output.completion)
        meta = {"parse_failed": grade is None, "benchmark": benchmark}
        if grade is None:
            return Score(value=float("nan"), answer=None, metadata=meta,
                         explanation=f"Could not parse grade from: {state.output.completion[:200]}")
        return Score(value=1.0 if grade == "CORRECT" else 0.0, answer=grade, metadata=meta)

    return score


@task
def simpleqa(
    data: str,
    benchmark: str = "simpleqa",
    vllm_no_think: bool = True,
    max_tokens: int = 512,
    compress_loops: bool = True,
) -> Task:
    """SimpleQA (LLM-judge grading) or MMLU (direct letter compare) accuracy."""
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if vllm_no_think else None
    return Task(
        dataset=load_simpleqa_samples(data, compress=compress_loops),
        solver=_noop_solver() if benchmark == "mmlu" else judge_solver(_render),
        scorer=simpleqa_scorer(benchmark=benchmark),
        config=GenerateConfig(temperature=0.0, max_tokens=max_tokens, extra_body=extra_body),
    )
