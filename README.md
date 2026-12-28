# longmemeval-inspect

An [Inspect](https://inspect.aisi.org.uk/) implementation of [LongMemEval](https://arxiv.org/abs/2410.10813), a benchmark for the long-term memory of chat assistants. A model gets a user's past chat sessions and answers a question about them.

| Task | What the model sees | What it measures |
| --- | --- | --- |
| `longmemeval_oracle` | Only the sessions that hold the evidence | Reading and reasoning, with retrieval already solved |
| `longmemeval_s` | The full history, about 115,000 tokens | The same, plus finding the evidence among unrelated sessions |

Both tasks ask the same 500 questions, so the difference between their scores estimates what is lost to the unrelated sessions.

This is an independent implementation, not made by the authors of LongMemEval.

<!-- Contributors: Automatically Generated -->
Contributed by [@himagr24](https://github.com/himagr24)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->
## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations:

```bash
uv run inspect eval longmemeval_inspect/longmemeval_oracle --model openai/gpt-5-nano
uv run inspect eval longmemeval_inspect/longmemeval_s --model openai/gpt-5-nano
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from longmemeval_inspect import longmemeval_oracle, longmemeval_s
eval(longmemeval_oracle)
```

If your directory name doesn't match your package name but you have registered your eval task, you can also run:

```bash
uv run inspect eval longmemeval_oracle --model openai/gpt-5-nano
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-opus-4-1-20250805
ANTHROPIC_API_KEY=<anthropic-api-key>
```
<!-- /Usage: Automatically Generated -->

<!-- Options: Automatically Generated -->
## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval longmemeval_inspect/longmemeval_oracle --limit 10
uv run inspect eval longmemeval_inspect/longmemeval_s --max-connections 10
uv run inspect eval longmemeval_inspect/longmemeval_oracle --temperature 0.5
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

<!-- Parameters: Automatically Generated -->
## Parameters

### `longmemeval_oracle`, `longmemeval_s`

- `history_format` (Literal['json', 'nl']): How sessions are written in the prompt: `json` or `nl` (plain text). (default: `'json'`)
- `reading_method` (Literal['con', 'direct']): `con` asks the model to extract the relevant information before it answers; `direct` asks for the answer only. (default: `'con'`)
<!-- /Parameters: Automatically Generated -->

## Dataset

The data is [longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) (MIT License), pinned to one revision. The authors published it to replace the original files, after removing history sessions that interfered with the correct answers. Scores are therefore not directly comparable with results on the original files, including those in the paper.

| Question type | Questions | Of which cannot be answered |
| --- | --- | --- |
| `temporal-reasoning` | 133 | 6 |
| `multi-session` | 133 | 12 |
| `knowledge-update` | 78 | 6 |
| `single-session-user` | 70 | 6 |
| `single-session-assistant` | 56 | 0 |
| `single-session-preference` | 30 | 0 |

The first run of `longmemeval_oracle` downloads 15 MB, and that of `longmemeval_s` 277 MB. The dataset labels the turns that hold the evidence (`has_answer`); the label is removed before the prompt is built. The larger `longmemeval_m` split does not fit in a 128k context and is not included.

## Scoring

A grader model compares each response with the reference answer, using the paper's prompt for that question type. A reply that starts with "yes" is correct, one that starts with "no" is wrong, and any other reply leaves the question unscored. Unscored questions are excluded from the metrics and counted in the log (`unscored_samples`). The default grader is the paper's, `openai/gpt-4o-2024-08-06`. To use another one:

```bash
uv run inspect eval longmemeval_inspect/longmemeval_oracle --model <model> --model-role grader=<grader>
```

Scores from different graders are not comparable, so report the grader with the score.

| Metric | Meaning |
| --- | --- |
| `accuracy`, `stderr` | Over all questions |
| one per question type | Accuracy on that type |
| `task_averaged` | Mean of the six question types |
| `abstention_accuracy` | Accuracy on the 30 questions that the history cannot answer |

## Deviations from the original implementation

The prompts are identical to those of the [reference code](https://github.com/xiaowu0162/LongMemEval) at commit `9e0b455`, and the tests compare them with its output.

| What changed | Why | Expected effect on scores |
| --- | --- | --- |
| Output is not limited to 800 tokens (500 for `direct`). Set `--max-tokens` to add a limit. | The limit would cut off models that reason before they answer. | Higher for models that write long answers |
| A history that is too long for the model is not cut. The original drops the end of the history. | A silent cut can remove the evidence. | None for models with enough context |
| The grader's output is not limited to 10 tokens. | Graders that reason would return nothing. | None expected with the default grader |
| A grader reply that does not start with "yes" or "no" is left unscored. The original counts any reply that contains "yes" as correct and all others as wrong. | It is a failure of the grader, not of the evaluated model. | None while the grader follows its instructions |

The retrieval, index expansion and `con-separate` experiments of the paper are not implemented.

## Getting started

```bash
uv sync
uv run pre-commit install
uv run inspect eval longmemeval_inspect/longmemeval_oracle --model anthropic/claude-sonnet-5-6 --limit 10
uv run inspect view
```

Put `INSPECT_EVAL_MODEL` and your API keys in a `.env` file (it is git-ignored) to avoid passing `--model` each time.

The dev dependencies include the `anthropic` and `openai` SDKs. Inspect needs one package per model provider, so add the package for any other provider with `uv add --dev <package>`; Inspect's error message names the package when it is missing.

## Checks and tests

```bash
make check   # ruff, basedpyright, inspect-evals-lint, generated README sections, pre-commit
make test    # pytest
```

Slow tests run with `uv run pytest --runslow`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the other gates and markers.

## Layout

```text
src/longmemeval_inspect/        the eval: tasks, dataset, prompts, scorer, eval.yaml
tests/test_longmemeval_inspect.py   its tests
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners for the transcript audit
```

## Citation

```bibtex
@article{wu2024longmemeval,
  title={LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
  author={Di Wu and Hongwei Wang and Wenhao Yu and Yuwei Zhang and Kai-Wei Chang and Dong Yu},
  year={2024},
  eprint={2410.10813},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2410.10813}
}
```

The prompts come from the LongMemEval repository; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Skills

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

A weekly workflow runs `copier update` and opens a pull request when the template changed.
`README.md`, `src/longmemeval_inspect/` and `tests/longmemeval_inspect/` are never overwritten by an update.
