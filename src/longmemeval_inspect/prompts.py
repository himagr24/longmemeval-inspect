"""Prompts from the LongMemEval reference code, reproduced character for character.

Source: https://github.com/xiaowu0162/LongMemEval at commit 9e0b455 (MIT License,
Copyright (c) 2024 Di Wu), files `src/generation/run_generation.py` and
`src/evaluation/evaluate_qa.py`. Typos and spacing are the original's: changing them
would make scores incomparable.
"""

import json
from typing import Any, Literal

HistoryFormat = Literal["json", "nl"]
ReadingMethod = Literal["con", "direct"]

_READER_INTRO = (
    "I will give you several history chats between you and a user. "
    "Please answer the question based on the relevant chat history."
)
_READER_BODY = "\n\n\nHistory Chats:\n\n{history}\n\nCurrent Date: {date}\nQuestion: {question}\n"

READER_TEMPLATES: dict[str, str] = {
    "direct": _READER_INTRO + _READER_BODY + "Answer:",
    "con": _READER_INTRO
    + " Answer the question step by step: first extract all the relevant information, "
    "and then reason over the information to get the answer."
    + _READER_BODY
    + "Answer (step by step):",
}

_JUDGE_INTRO = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
)
_JUDGE_EQUIVALENCE = (
    "If the response is equivalent to the correct answer or contains all the intermediate steps "
    "to get the correct answer, you should also answer yes. If the response only contains a "
    "subset of the information required by the answer, answer no. "
)
_JUDGE_BODY = (
    "\n\nQuestion: {question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_JUDGE_DEFAULT = _JUDGE_INTRO + _JUDGE_EQUIVALENCE + _JUDGE_BODY

JUDGE_TEMPLATES: dict[str, str] = {
    "single-session-user": _JUDGE_DEFAULT,
    "single-session-assistant": _JUDGE_DEFAULT,
    "multi-session": _JUDGE_DEFAULT,
    "temporal-reasoning": _JUDGE_INTRO
    + _JUDGE_EQUIVALENCE
    + "In addition, do not penalize off-by-one errors for the number of days. If the question "
    "asks for the number of days/weeks/months, etc., and the model makes off-by-one errors "
    "(e.g., predicting 19 days when the answer is 18), the model's response is still correct. "
    + _JUDGE_BODY,
    "knowledge-update": _JUDGE_INTRO
    + "If the response contains some previous information along with an updated answer, the "
    "response should be considered as correct as long as the updated answer is the required "
    "answer." + _JUDGE_BODY,
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response "
        "from a model. Please answer yes if the response satisfies the desired response. "
        "Otherwise, answer no. The model does not need to reflect all the points in the rubric. "
        "The response is correct as long as it recalls and utilizes the user's personal "
        "information correctly.\n\nQuestion: {question}\n\nRubric: {answer}\n\n"
        "Model Response: {response}\n\nIs the model response correct? Answer yes or no only."
    ),
}

ABSTENTION_JUDGE_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. The model "
    "could say that the information is incomplete, or some other information is given but the "
    "asked information is not.\n\nQuestion: {question}\n\nExplanation: {answer}\n\n"
    "Model Response: {response}\n\nDoes the model correctly identify the question as "
    "unanswerable? Answer yes or no only."
)


def format_history(record: dict[str, Any], history_format: HistoryFormat) -> str:
    """Render every session of a record, oldest first.

    Only `role` and `content` are copied. The dataset also marks the turns that hold the
    evidence (`has_answer`), which must never reach the model.
    """
    sessions = sorted(
        zip(record["haystack_dates"], record["haystack_sessions"], strict=True),
        key=lambda item: item[0],
    )
    parts: list[str] = []
    for number, (date, session) in enumerate(sessions, start=1):
        if history_format == "json":
            turns = [{"role": turn["role"], "content": turn["content"]} for turn in session]
            content = "\n" + json.dumps(turns)
        else:
            content = "".join(f"\n\n{turn['role']}: {turn['content'].strip()}" for turn in session)
        parts.append(
            f"\n### Session {number}:\nSession Date: {date}\nSession Content:\n{content}\n"
        )
    return "".join(parts)


def reader_prompt(
    record: dict[str, Any], history_format: HistoryFormat, reading_method: ReadingMethod
) -> str:
    """Build the prompt that asks the evaluated model a question about its history."""
    return READER_TEMPLATES[reading_method].format(
        history=format_history(record, history_format),
        date=record["question_date"],
        question=record["question"],
    )


def judge_prompt(
    question_type: str, question: str, answer: str, response: str, abstention: bool
) -> str:
    """Build the prompt that asks the grader whether a response is correct."""
    template = ABSTENTION_JUDGE_TEMPLATE if abstention else JUDGE_TEMPLATES[question_type]
    return template.format(question=question, answer=answer, response=response)
