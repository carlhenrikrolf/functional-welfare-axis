"""Shared Inspect glue: the judge solver and reusable metrics.

Design: the *judge* is the model-under-test. `judge_solver` renders the eval's
prompt from the precomputed steered response (Sample input + metadata), replaces
the message list with that single user turn, and calls `generate()`. The judge
model is therefore whatever `--model` is set to (local Qwen via the vLLM server,
or `mistral/`, `google/`). The per-eval scorer then parses `state.output`.
"""
from __future__ import annotations

from typing import Callable

from inspect_ai.model import ChatMessageUser
from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Value,
    metric,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

# NOTE on parse failures: a scorer returns Score(value=NaN) when the judge output
# can't be parsed. Inspect EXCLUDES NaN-valued samples from every metric and
# reports them as `unscored_samples` in the log — so the built-in mean()/stderr()/
# grouped() already average over parsed responses only (matching the originals).
# That is why there is no custom nan-aware mean or parse-failure-rate metric here.


@solver
def judge_solver(render: Callable[[TaskState], str]) -> Solver:
    """Render the judge prompt for this sample, then generate with the judge model.

    `render(state)` returns the full judge prompt string (built from the eval's
    template + the sample's response/metadata/target).
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.messages = [ChatMessageUser(content=render(state))]
        return await generate(state)

    return solve


@metric
def label_distribution() -> Metric:
    """Fraction of each categorical label across samples (reads Score.answer).

    Returns a flat mapping {label: fraction}; parse failures count as 'none'.
    """

    def compute(scores: list[SampleScore]) -> Value:
        if not scores:
            return {}
        counts: dict[str, int] = {}
        for s in scores:
            label = s.score.answer or "none"
            counts[label] = counts.get(label, 0) + 1
        return {label: n / len(scores) for label, n in counts.items()}

    return compute
