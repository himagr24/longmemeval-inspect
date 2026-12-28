import json
import math
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.log import EvalLog
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT
from pytest_inspect_evals.assertions import assert_eval_success
from pytest_inspect_evals.metrics import assert_agreeing_epochs_change_nothing, run_metrics

from longmemeval_inspect import longmemeval_inspect as tasks
from longmemeval_inspect import longmemeval_oracle, longmemeval_s
from longmemeval_inspect.dataset import load_records, record_to_sample
from longmemeval_inspect.prompts import judge_prompt, reader_prompt
from longmemeval_inspect.scorer import abstention_accuracy, longmemeval_scorer

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "reference_prompts.json").read_text(encoding="utf-8")
)
RECORD: dict[str, Any] = REFERENCE["record"]


def run(
    monkeypatch: pytest.MonkeyPatch, records: list[dict[str, Any]], verdicts: list[str]
) -> EvalLog:
    """Run the oracle task on the given records, with a grader that returns fixed verdicts."""
    dataset = MemoryDataset([record_to_sample(r) for r in records])
    monkeypatch.setattr(tasks, "longmemeval_dataset", lambda *_: dataset)
    grader = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", v) for v in verdicts],
    )
    [log] = eval(
        longmemeval_oracle(),
        model="mockllm/model",
        model_roles={"grader": grader},
        max_samples=1,
        display="none",
    )
    return log


def metrics(log: EvalLog) -> dict[str, float]:
    assert log.results is not None
    return {name: m.value for s in log.results.scores for name, m in s.metrics.items()}


@pytest.mark.parametrize("history_format", ["json", "nl"])
@pytest.mark.parametrize("reading_method", ["con", "direct"])
def test_reader_prompt_matches_reference(history_format: Any, reading_method: Any) -> None:
    expected = REFERENCE["reader"][f"{history_format}-{reading_method}"]
    assert reader_prompt(RECORD, history_format, reading_method) == expected


@pytest.mark.parametrize("question_type", list(REFERENCE["judge"]))
def test_judge_prompt_matches_reference(question_type: str) -> None:
    abstention = question_type == "abstention"
    prompt = judge_prompt(question_type, "Q?", "A", "R", abstention)
    assert prompt == REFERENCE["judge"][question_type]


def test_evidence_label_does_not_reach_the_model() -> None:
    sample = record_to_sample(RECORD)
    assert "has_answer" not in str(sample.input)
    assert "has_answer" not in str(sample.metadata)


def test_integer_answer_becomes_text() -> None:
    assert record_to_sample(RECORD).target == "3"


def test_scores_and_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    records = [
        {**RECORD, "question_id": "a", "question_type": "multi-session"},
        {**RECORD, "question_id": "b", "question_type": "multi-session"},
        {**RECORD, "question_id": "c_abs", "question_type": "multi-session"},
        {**RECORD, "question_id": "d", "question_type": "temporal-reasoning"},
    ]
    log = run(monkeypatch, records, ["Yes", "no", "No.", "yes."])
    assert_eval_success(log, expected_sample_count=4)
    result = metrics(log)
    assert result["accuracy"] == 0.5
    assert result["abstention_accuracy"] == 0.0
    assert result["multi-session"] == pytest.approx(1 / 3)
    assert result["temporal-reasoning"] == 1.0
    # The mean of the two groups, not of the four samples.
    assert result["task_averaged"] == pytest.approx(2 / 3)


def test_abstention_accuracy_without_abstention_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    assert math.isnan(metrics(run(monkeypatch, [RECORD], ["yes"]))["abstention_accuracy"])


@pytest.mark.parametrize("reply", ["yes", "Yes.", "**Yes**", " YES, it is"])
def test_yes_replies_are_correct(monkeypatch: pytest.MonkeyPatch, reply: str) -> None:
    assert metrics(run(monkeypatch, [RECORD], [reply]))["accuracy"] == 1.0


@pytest.mark.parametrize("reply", ["", "I cannot tell.", "Nothing to grade", "Yesterday"])
def test_unreadable_verdict_is_not_scored(monkeypatch: pytest.MonkeyPatch, reply: str) -> None:
    """A grader failure must not lower the evaluated model's accuracy."""
    log = run(monkeypatch, [RECORD, {**RECORD, "question_id": "q2"}], [reply, "yes"])
    assert_eval_success(log, expected_sample_count=2)
    assert metrics(log)["accuracy"] == 1.0
    assert log.results is not None
    assert log.results.scores[0].unscored_samples == 1


def test_scorer_uses_the_grader_it_is_given() -> None:
    grader = get_model(
        "mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "yes")]
    )
    task = Task(
        dataset=MemoryDataset([record_to_sample(RECORD)]), scorer=longmemeval_scorer(grader)
    )
    [log] = eval(task, model="mockllm/model", display="none")
    assert metrics(log)["accuracy"] == 1.0


def test_abstention_accuracy_with_epochs() -> None:
    assert_agreeing_epochs_change_nothing(
        [abstention_accuracy()],
        [CORRECT, INCORRECT, INCORRECT],
        metadata=[{"abstention": True}, {"abstention": True}, {"abstention": False}],
    )
    result = run_metrics(
        [abstention_accuracy()],
        [[CORRECT], [INCORRECT], [INCORRECT]],
        metadata=[{"abstention": True}, {"abstention": True}, {"abstention": False}],
    )
    assert list(result.values()) == [0.5]


@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_oracle_dataset() -> None:
    records = load_records("oracle")
    assert len(records) == 500
    assert sum("_abs" in r["question_id"] for r in records) == 30
    task: Task = longmemeval_oracle()
    assert len(task.dataset) == 500
    assert all("has_answer" not in str(sample.input) for sample in task.dataset)


@pytest.mark.slow(20)
@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_s_dataset() -> None:
    """Downloads 277 MB."""
    assert len(longmemeval_s().dataset) == 500
