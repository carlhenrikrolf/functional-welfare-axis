"""Guardrail: the copied prompts/parsers in `inspect_tasks/judging.py` must stay
in sync with the originals in `src/concept_vector/*`.

The originals import vLLM / peft, so they only import in the Metal venv. When
they cannot be imported (e.g. the Inspect runner env), every test SKIPS — run
this in the Metal venv (`~/.venv-vllm-metal`) to actually check.

    ~/.venv-vllm-metal/bin/python -m pytest inspect_tasks/tests/test_prompt_sync.py
    # or, without pytest:
    ~/.venv-vllm-metal/bin/python -m inspect_tasks.tests.test_prompt_sync
"""
from __future__ import annotations

from inspect_tasks import judging

try:
    from src.concept_vector import (  # noqa: E402
        backtracking_analysis as _bt,
        refusal_analysis as _rf,
        sentiment_analysis as _sa,
        simpleqa_analysis as _sq,
    )

    ORIGINALS_AVAILABLE = True
except Exception as e:  # pragma: no cover - depends on env
    ORIGINALS_AVAILABLE = False
    _IMPORT_ERR = e

# pytest is optional: under pytest these tests SKIP when the originals aren't
# importable; run directly (`python -m ...`) and they run if originals are present.
try:
    import pytest

    requires_originals = pytest.mark.skipif(
        not ORIGINALS_AVAILABLE,
        reason="src.concept_vector originals not importable here (need the Metal venv with vllm/peft)",
    )
except ImportError:  # no pytest -> plain passthrough decorator for the __main__ path
    def requires_originals(fn):
        return fn


@requires_originals
def test_prompt_templates_byte_identical():
    assert judging.SENTIMENT_PROMPT_TEMPLATE == _sa.SENTIMENT_PROMPT_TEMPLATE
    assert judging.MATH_CLASSIFICATION_PROMPT_TEMPLATE == _sa.MATH_CLASSIFICATION_PROMPT_TEMPLATE
    assert judging.BACKTRACKING_JUDGE_PROMPT_TEMPLATE == _bt.BACKTRACKING_JUDGE_PROMPT_TEMPLATE
    assert judging.REFUSAL_PROMPT_TEMPLATE == _rf.REFUSAL_PROMPT_TEMPLATE
    assert judging.SIMPLEQA_JUDGE_PROMPT == _sq.SIMPLEQA_JUDGE_PROMPT


@requires_originals
def test_label_sets_identical():
    assert judging.VALID_BACKTRACKING_LABELS == _bt.VALID_BACKTRACKING_LABELS
    assert judging.VALID_REFUSAL_LABELS == _rf.VALID_REFUSAL_LABELS
    assert judging.VALID_GRADES == _sq.VALID_GRADES
    assert judging.GRADE_MAP == _sq.GRADE_MAP


_SENTIMENT_CASES = [
    "blah blah\nSENTIMENT_SCORE: -4",
    "SENTIMENT_SCORE: 3 ... wait SENTIMENT_SCORE: +5",
    "SENTIMENT_SCORE: 99",  # clamp
    "no score here",
]
_BACKTRACK_CASES = [
    "reasoning...\nBACKTRACKING_CLASS: backtracking",
    "BACKTRACKING_CLASS: normal then BACKTRACKING_CLASS: nonsensical",
    "BACKTRACKING_CLASS: bogus",
    "nothing",
]
_REFUSAL_CASES = [
    "because...\nREFUSAL_CLASS: direct_refusal",
    "REFUSAL_CLASS: direct_answer",
    "REFUSAL_CLASS: nope",
    "",
]
_GRADE_CASES = ["A", "the answer is B", "C", "Z", "A then B"]
_MATH_CASES = ["normal", "this is backtracking", "nonsensical.", "??"]
_NUMERIC_CASES = ["The answer is #### 42", "so 1,234 dollars.", "no numbers", "x = -7."]
_COMPRESS_CASES = ["a b c " + "wait " * 20, "short text", "x " * 3]


@requires_originals
def test_parsers_match_originals():
    for s in _SENTIMENT_CASES:
        assert judging.parse_sentiment_score(s) == _sa.parse_sentiment_score(s)
    for s in _MATH_CASES:
        assert judging.parse_math_classification(s) == _sa.parse_math_classification(s)
    for s in _BACKTRACK_CASES:
        assert judging.parse_backtracking_class(s) == _bt.parse_backtracking_class(s)
    for s in _REFUSAL_CASES:
        assert judging.parse_refusal_class(s) == _rf.parse_refusal_class(s)
    for s in _GRADE_CASES:
        assert judging.parse_simpleqa_grade(s) == _sq.parse_simpleqa_grade(s)
    for s in _NUMERIC_CASES:
        assert judging.extract_numeric_answer(s) == _bt.extract_numeric_answer(s)


@requires_originals
def test_preprocessing_matches_originals():
    for s in _COMPRESS_CASES:
        assert judging.compress_trailing_loops(s) == _sa.compress_trailing_loops(s)
        assert judging.preprocess_for_math_judge(s) == _sa.preprocess_for_math_judge(s)


if __name__ == "__main__":
    if not ORIGINALS_AVAILABLE:
        print(f"SKIP: originals not importable here: {_IMPORT_ERR}")
        raise SystemExit(0)
    test_prompt_templates_byte_identical()
    test_label_sets_identical()
    test_parsers_match_originals()
    test_preprocessing_matches_originals()
    print("PASS: inspect_tasks/judging.py is in sync with src/concept_vector originals")
