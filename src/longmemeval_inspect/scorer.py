"""Model-graded scoring with the LongMemEval judge prompts."""

import re
from typing import cast

from inspect_ai.model import GenerateConfig, Model, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    Value,
    accuracy,
    grouped,
    metric,
    scorer,
    stderr,
    value_to_float,
)
from inspect_ai.solver import TaskState

from longmemeval_inspect.prompts import judge_prompt

DEFAULT_GRADER = "openai/gpt-4o-2024-08-06"

# The prompts end with "Answer yes or no only", so the verdict is the first word.
VERDICT = re.compile(r"\W*(yes|no)\b", re.IGNORECASE)


@metric
def abstention_accuracy() -> Metric:
    """Accuracy on the questions that the history cannot answer (NaN when there are none)."""
    to_float = value_to_float()

    def compute(scores: list[SampleScore]) -> Value:
        values = [
            to_float(s.score.value) for s in scores if (s.sample_metadata or {}).get("abstention")
        ]
        return sum(values) / len(values) if values else float("nan")

    return cast(Metric, compute)


@scorer(
    metrics=[
        accuracy(),
        stderr(),
        abstention_accuracy(),
        grouped(accuracy(), "question_type", all="groups", all_label="task_averaged"),
    ]
)
def longmemeval_scorer(grader: str | Model | None = None) -> Scorer:
    """Ask a grader model whether each response is correct.

    A reply that does not start with "yes" or "no" is a failure of the grader, not of the
    evaluated model. The sample is then left unscored instead of being counted as wrong.

    Args:
        grader: Grader model. Defaults to the `grader` model role, or to the paper's grader
            when that role is not set.
    """

    async def score(state: TaskState, target: Target) -> Score:
        model = get_model(grader) if grader else get_model(role="grader", default=DEFAULT_GRADER)
        prompt = judge_prompt(
            question_type=state.metadata["question_type"],
            question=state.metadata["question"],
            answer=target.text,
            response=state.output.completion.strip(),
            abstention=state.metadata["abstention"],
        )
        result = await model.generate(prompt, config=GenerateConfig(temperature=0.0))
        verdict = VERDICT.match(result.completion)
        if verdict is None:
            return Score.unscored(
                reason="grader_parse_failure",
                answer=state.output.completion,
                explanation=result.completion,
            )
        return Score(
            value=CORRECT if verdict.group(1).lower() == "yes" else INCORRECT,
            answer=state.output.completion,
            explanation=result.completion,
        )

    return score
