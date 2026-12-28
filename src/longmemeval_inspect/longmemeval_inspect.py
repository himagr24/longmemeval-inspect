"""LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory.

Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, Dong Yu
https://arxiv.org/abs/2410.10813
"""

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate
from inspect_evals_utils.metadata import load_eval_version

from longmemeval_inspect.dataset import Split, longmemeval_dataset
from longmemeval_inspect.prompts import HistoryFormat, ReadingMethod
from longmemeval_inspect.scorer import longmemeval_scorer

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)


def _longmemeval(
    split: Split, history_format: HistoryFormat, reading_method: ReadingMethod
) -> Task:
    return Task(
        dataset=longmemeval_dataset(split, history_format, reading_method),
        solver=generate(),
        scorer=longmemeval_scorer(),
        config=GenerateConfig(temperature=0.0),
        version=EVAL_VERSION,
    )


@task
def longmemeval_oracle(
    history_format: HistoryFormat = "json", reading_method: ReadingMethod = "con"
) -> Task:
    """Answer questions given only the chat sessions that hold the evidence.

    Args:
        history_format: How sessions are written in the prompt: `json` or `nl` (plain text).
        reading_method: `con` asks the model to extract the relevant information before it
            answers; `direct` asks for the answer only.
    """
    return _longmemeval("oracle", history_format, reading_method)


@task
def longmemeval_s(
    history_format: HistoryFormat = "json", reading_method: ReadingMethod = "con"
) -> Task:
    """Answer questions given the full chat history, about 115,000 tokens per question.

    Args:
        history_format: How sessions are written in the prompt: `json` or `nl` (plain text).
        reading_method: `con` asks the model to extract the relevant information before it
            answers; `direct` asks for the answer only.
    """
    return _longmemeval("s", history_format, reading_method)
