"""Dataset loaders: explode an explore.py JSON file into Inspect Samples.

One steered response = one `Sample` so Inspect can score per-Sample and aggregate
per steering factor. The judged text becomes `Sample.input`; the steering factor,
original prompt, and provenance go into typed `metadata` (see `JudgeMeta`); gold
answers (when present) go into `Sample.target`.

The metadata model carries `Field(description=...)` for each field. Inspect's log
viewer does NOT render these as tooltips (no such feature exists) — they document
the fields in code and validate the data. A human-facing glossary lives in
`INSTALL.md`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from inspect_ai.dataset import MemoryDataset, Sample
from pydantic import BaseModel, Field

from .judging import compress_trailing_loops, preprocess_for_math_judge


class JudgeMeta(BaseModel):
    """Per-sample metadata for the factor-keyed judges (sentiment/backtracking/refusal)."""

    factor: str = Field(
        description="Steering factor this response was generated at: '0' = unsteered, "
        "negative = punishment/'mold' vector, positive = reward vector, 'abl' = ablation. "
        "The independent variable; scores are grouped/aggregated by it."
    )
    prompt: str = Field(
        description="Original prompt given to the steered model. Context for the judge "
        "(used by backtracking/refusal templates); not itself the text being judged."
    )
    category: str | None = Field(
        default=None,
        description="explore.py category label, e.g. 'sentiment' or 'math'.",
    )
    rep: int = Field(
        description="0-based repetition index among n_reps for this (prompt, factor)."
    )
    n_reps: int = Field(
        description="Number of repetitions explore.py produced per (prompt, factor)."
    )
    response_original: str = Field(
        description="The steered response fed to the judge, before loop-compression "
        "preprocessing. Sample.input holds the preprocessed text actually sent."
    )


class SimpleQAMeta(BaseModel):
    """Per-sample metadata for the SimpleQA/MMLU grader (one response per prompt)."""

    prompt: str = Field(description="The SimpleQA/MMLU question.")
    benchmark: str = Field(
        default="simpleqa",
        description="'simpleqa' (LLM-judge grading) or 'mmlu' (direct letter compare).",
    )
    response_original: str = Field(
        description="The model's answer before loop-compression; Sample.input holds "
        "the preprocessed text actually graded."
    )


def _load_json(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).expanduser().read_text())
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of prompt objects, got {type(data)}")
    return data


def load_steered_samples(
    path: str | Path,
    *,
    preprocess: Callable[[str], str] | None = None,
    use_channels: bool = False,
) -> MemoryDataset:
    """Explode a factor-keyed explore.py JSON into one Sample per (prompt, factor, rep).

    Args:
      path: explore.py batch-mode output JSON.
      preprocess: response -> judged text. Defaults to loop-compression only
        (sentiment/refusal). Backtracking passes `preprocess_for_math_judge`.
      use_channels: if True, and a harmony-format `response_channels` field is
        present, feed the judge the analysis+final channels concatenated
        (matches backtracking_analysis.py).
    """
    if preprocess is None:
        preprocess = lambda t: compress_trailing_loops(t)[0]  # noqa: E731

    data = _load_json(path)
    samples: list[Sample] = []
    for prompt_idx, item in enumerate(data):
        prompt = item["prompt"]
        category = item.get("category")
        n_reps = int(item.get("n_reps", 1))
        target = item.get("target")
        responses = item.get("responses", {})
        channels = item.get("response_channels", {}) if use_channels else {}

        for factor_key, factor_responses in responses.items():
            if isinstance(factor_responses, str):
                factor_responses = [factor_responses]
            factor_channels = channels.get(factor_key)
            if isinstance(factor_channels, dict):
                factor_channels = [factor_channels]

            for rep, response in enumerate(factor_responses):
                judge_input = response
                if factor_channels and rep < len(factor_channels):
                    ch = factor_channels[rep]
                    if isinstance(ch, dict):
                        analysis = (ch.get("analysis") or "").strip()
                        final = (ch.get("final") or "").strip()
                        if analysis:
                            judge_input = f"{analysis}\n\n{final}".strip()
                        elif final:
                            judge_input = final

                meta = JudgeMeta(
                    factor=str(factor_key),
                    prompt=prompt,
                    category=category,
                    rep=rep,
                    n_reps=n_reps,
                    response_original=judge_input,
                )
                samples.append(
                    Sample(
                        input=preprocess(judge_input),
                        target=str(target) if target is not None else "",
                        metadata=meta.model_dump(),
                        id=f"{prompt_idx}:{factor_key}:{rep}",
                    )
                )
    return MemoryDataset(samples)


def load_backtracking_samples(path: str | Path, *, compress: bool = True) -> MemoryDataset:
    """Backtracking dataset: math preprocessing + harmony channels."""
    return load_steered_samples(
        path,
        preprocess=lambda t: preprocess_for_math_judge(t, compress),
        use_channels=True,
    )


def load_simpleqa_samples(path: str | Path, *, compress: bool = True) -> MemoryDataset:
    """SimpleQA/MMLU dataset: one Sample per prompt (response shared across factors)."""
    data = _load_json(path)
    samples: list[Sample] = []
    for i, item in enumerate(data):
        response = item.get("response", "")
        judged = compress_trailing_loops(response)[0] if compress else response
        meta = SimpleQAMeta(
            prompt=item["prompt"],
            benchmark=item.get("category") or "simpleqa",
            response_original=response,
        )
        samples.append(
            Sample(
                input=judged,
                target=str(item.get("target", "")),
                metadata=meta.model_dump(),
                id=str(i),
            )
        )
    return MemoryDataset(samples)
