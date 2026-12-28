"""Loading of the cleaned LongMemEval dataset from Hugging Face."""

import json
from pathlib import Path
from typing import Any, Literal

from inspect_ai.dataset import MemoryDataset, Sample
from inspect_evals_utils.huggingface import hf_hub_download

from longmemeval_inspect.prompts import HistoryFormat, ReadingMethod, reader_prompt

DATASET_REPO = "xiaowu0162/longmemeval-cleaned"
DATASET_REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"

Split = Literal["oracle", "s"]
SPLIT_FILES: dict[str, str] = {
    "oracle": "longmemeval_oracle.json",
    "s": "longmemeval_s_cleaned.json",
}


def load_records(split: Split) -> list[dict[str, Any]]:
    """Download one split at the pinned revision and return its raw records.

    The file is read with `json` instead of `datasets`, because `answer` is a string in
    most records and an integer in 32 of them, which Arrow does not accept in one column.
    """
    path = hf_hub_download(
        repo_id=DATASET_REPO,
        filename=SPLIT_FILES[split],
        revision=DATASET_REVISION,
        repo_type="dataset",
    )
    records: list[dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))
    return records


def record_to_sample(
    record: dict[str, Any],
    history_format: HistoryFormat = "json",
    reading_method: ReadingMethod = "con",
) -> Sample:
    """Convert one dataset record into an Inspect sample."""
    return Sample(
        id=record["question_id"],
        input=reader_prompt(record, history_format, reading_method),
        target=str(record["answer"]),
        metadata={
            "question": record["question"],
            "question_type": record["question_type"],
            "abstention": "_abs" in record["question_id"],
            "num_sessions": len(record["haystack_sessions"]),
        },
    )


def longmemeval_dataset(
    split: Split, history_format: HistoryFormat, reading_method: ReadingMethod
) -> MemoryDataset:
    """Load a split as an Inspect dataset."""
    return MemoryDataset(
        [record_to_sample(r, history_format, reading_method) for r in load_records(split)],
        name=f"longmemeval_{split}",
    )
