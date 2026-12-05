"""Downstream evaluation of a causal language model through lm-evaluation-harness (`lm_eval`), with fixed suites.

`python -m staticlm_research.downstream MODEL_DIR --suite p1 --output_file scores.json` scores a saved model on a
suite and writes one JSON file; `DownstreamEvalCallback` scores the model being trained on a cheap suite at the
Trainer's evaluation steps and logs the scores beside the dev loss. Needs the `downstream` extra.

lm_eval's `hf` model does not score a StaticLM correctly as it is: the tokenizer of the static models is a BERT
tokenizer with neither a BOS nor an EOS token, so lm_eval's default encoding wraps every context in [CLS] ... [SEP] and
then splits context from continuation at the wrong token. `StaticLMHarnessModel` encodes without special tokens and
opens every context with the token the tokenizer puts before a text (`staticlm.special_tokens.text_boundary_tokens`: [CLS] for
these tokenizers, the BOS of a Llama one), as every training document opens.
"""

import argparse
import json
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import lm_eval
import numpy as np
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

import staticlm  # noqa: F401  registers static_lm with the Auto classes
import staticlm_research  # noqa: F401  and the research models
from staticlm.backend.onnx import OnnxBackend
from staticlm.special_tokens import text_boundary_tokens
from staticlm_research import input_variants
from staticlm_research.scored_steps import doubling_steps

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskSpec:
    """One lm_eval task (or group) at one number of shots.

    `metrics` are the keys read from lm_eval's results (its filter `none`); `limit` caps the examples of each task (of
    each subtask of a group), all of them when None.
    """

    task: str
    num_fewshot: int
    metrics: tuple[str, ...]
    limit: int | None = None

    @property
    def name(self) -> str:
        return f'{self.task}_{self.num_fewshot}shot'


_CHOICE = ('acc', 'acc_norm')  # acc_norm: the log-likelihood of a choice divided by its length in characters
# The tasks that move for models of 10M-200M parameters; the others stay at chance there. The lm_eval `wikitext` task
# scores the 62 test documents of WikiText-2 (the test articles of WikiText-103 too).
SUITES: dict[str, tuple[TaskSpec, ...]] = {
    'p1': (
        TaskSpec('lambada_openai', 0, ('acc', 'perplexity')),
        TaskSpec('sciq', 0, _CHOICE),
        TaskSpec('arc_easy', 0, _CHOICE),
        TaskSpec('piqa', 0, _CHOICE),
        TaskSpec('blimp', 0, ('acc',)),
        TaskSpec('hellaswag', 0, _CHOICE),
        TaskSpec('wikitext', 0, ('word_perplexity', 'bits_per_byte')),
    ),
    # GPT-3's few-shot setting, as an ablation. Shots come from each task's training split, and for LAMBADA from the
    # original development set (lambada_openai has only its test set). A K is dropped when more than 5% of its
    # contexts lose their start to the 512 positions. Share truncated, full sets: SciQ 5.000% at K = 1 (200 of 4,000
    # context and choice pairs: kept), LAMBADA 0 at 1, ARC-Easy 0 at 5, PIQA 0.218% at 5; first 200 items, dropped
    # far above the line: LAMBADA 28% at 5, SciQ 70% at 5.
    'p1_fewshot': (
        TaskSpec('lambada_openai_devshots', 1, ('acc', 'perplexity')),
        TaskSpec('sciq', 1, _CHOICE),
        *(TaskSpec(task, shots, _CHOICE) for task in ('arc_easy', 'piqa') for shots in (1, 5)),
    ),
    # Scored at the evaluation steps of training: fixed subsets, small enough to cost a few percent of training.
    'training': (
        TaskSpec('lambada_openai', 0, ('acc', 'perplexity'), limit=500),
        TaskSpec('sciq', 0, _CHOICE, limit=300),
        TaskSpec('arc_easy', 0, _CHOICE, limit=300),
    ),
    # `training` and the cheap tasks of `p1` for long runs: PIQA and HellaSwag on their first 500 items, the whole of
    # WikiText. BLiMP is left out: its 67 subtasks cost a task setup each, about 220 s of a point at any limit.
    'training_wide': (
        TaskSpec('lambada_openai', 0, ('acc', 'perplexity'), limit=500),
        TaskSpec('sciq', 0, _CHOICE, limit=300),
        TaskSpec('arc_easy', 0, _CHOICE, limit=300),
        TaskSpec('piqa', 0, _CHOICE, limit=500),
        TaskSpec('hellaswag', 0, _CHOICE, limit=500),
        TaskSpec('wikitext', 0, ('word_perplexity', 'bits_per_byte')),
    ),
}


class StaticLMHarnessModel(HFLM):
    """lm_eval's `hf` model for a causal model whose documents open with the token the tokenizer puts before a text
    ([CLS] for the static models' tokenizers).

    Text is encoded without special tokens; a context, and the empty context of a sentence scored alone, is opened by
    that token; a rolling log-likelihood (perplexity) scores every token of the text after it.
    """

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, batch_size: int) -> None:
        start = text_boundary_tokens(tokenizer).start
        if start is None:
            raise ValueError(
                f'the tokenizer {type(tokenizer).__name__} puts no token before a text, so no token opens the '
                'contexts as one opened every training document'
            )
        super().__init__(
            pretrained=model,
            tokenizer=tokenizer,
            backend='causal',
            batch_size=batch_size,
            add_bos_token=False,
            prefix_token_id=start,
        )

        self.pairs = 0
        self.truncated = 0

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        context_enc, continuation_enc = super()._encode_pair(context, continuation)
        context_enc = [self.prefix_token_id, *context_enc]
        # lm_eval keeps the last max_length + 1 tokens of context and continuation and cuts the rest from the left.
        self.pairs += 1
        self.truncated += len(context_enc) + len(continuation_enc) > self.max_length + 1
        return context_enc, continuation_enc


class OnnxHarnessModel(StaticLMHarnessModel):
    """`StaticLMHarnessModel` whose scores come from an ONNX graph of the model (`staticlm.backend.onnx`), each batch
    fed one position at a time as a deployment decodes; `model` gives lm_eval the config and the length.

    lm_eval pads a batch on the right, so the scores of a row's tokens never read its padding.
    """

    def __init__(
        self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, batch_size: int, backend: OnnxBackend
    ) -> None:
        super().__init__(model, tokenizer, batch_size)
        self.onnx = backend

    def _model_call(self, inps: torch.Tensor, attn_mask: Any = None, labels: Any = None) -> torch.Tensor:
        ids = inps.cpu().numpy()
        self.onnx.reset()
        scores = [
            self.onnx.logits(ids[:, t : t + 1], np.full((len(ids), 1), t, dtype=np.int64)) for t in range(ids.shape[1])
        ]
        return torch.from_numpy(np.stack(scores, axis=1))


TASKS = Path(__file__).parent / 'lm_eval_tasks'
"""Task files of our own (`lambada_openai_devshots`), added to lm_eval's."""


@cache
def task_manager() -> TaskManager:
    """lm_eval's index of its task files and ours, built once: building it takes about 20 s, which `simple_evaluate`
    would spend again for every task at every evaluation step."""
    return TaskManager(include_path=str(TASKS))


def scores_of(results: Mapping[str, Any], spec: TaskSpec) -> dict[str, float]:
    """The metrics of `spec` (and their standard errors where lm_eval gives one) from lm_eval's `results` entry."""
    entry = results[spec.task]
    scores = {}
    for metric in spec.metrics:
        scores[metric] = float(entry[f'{metric},none'])
        stderr = entry.get(f'{metric}_stderr,none')
        if isinstance(stderr, int | float):
            scores[f'{metric}_stderr'] = float(stderr)
    return scores


def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    specs: tuple[TaskSpec, ...],
    batch_size: int = 64,
    limit: int | None = None,
    bootstrap_iters: int = 1000,
) -> dict[str, dict[str, float]]:
    """Score `model` on each of `specs`, in eval mode; `limit`, when given, replaces each spec's own.

    Returns:
        `{spec.name: {metric: value, metric_stderr: value, 'seconds': wall seconds, 'truncated_share': the share of
        context and continuation pairs whose context lost its start to the model's length}}`.
    """
    return evaluate_harness(StaticLMHarnessModel(model, tokenizer, batch_size), specs, limit, bootstrap_iters)


def evaluate_harness(
    harness: StaticLMHarnessModel,
    specs: tuple[TaskSpec, ...],
    limit: int | None = None,
    bootstrap_iters: int = 1000,
) -> dict[str, dict[str, float]]:
    """`evaluate` with the harness model given."""
    scores = {}
    for spec in specs:
        start = time.perf_counter()
        harness.pairs = harness.truncated = 0
        output = lm_eval.simple_evaluate(
            model=harness,
            tasks=[spec.task],
            task_manager=task_manager(),
            num_fewshot=spec.num_fewshot,
            limit=limit if limit is not None else spec.limit,
            bootstrap_iters=bootstrap_iters,
            log_samples=False,
            verbosity='WARNING',
        )
        assert output is not None  # None only on the ranks other than 0 of a distributed run
        truncated = harness.truncated / harness.pairs if harness.pairs else 0.0
        scores[spec.name] = scores_of(output['results'], spec) | {
            'seconds': time.perf_counter() - start,
            'truncated_share': truncated,
        }
    return scores


def flat_scores(scores: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """`{'<spec name>/<metric>': value}` of `evaluate`'s scores, `truncated_share` included, without the standard
    errors and timings."""
    return {
        f'{name}/{metric}': value
        for name, metrics in scores.items()
        for metric, value in metrics.items()
        if metric != 'seconds' and not metric.endswith('_stderr')
    }


class DownstreamEvalCallback(TrainerCallback):
    """Score the model on `specs` after the dev-loss evaluation of every `every_steps`-th step and of the last step,
    or, with `first_step`, at `doubling_steps(first_step, max_steps)` (with a dev-loss evaluation there too), and log
    the scores and the truncated shares as `eval_<spec name>/<metric>` (W&B: `eval/...`), with
    `eval_downstream_seconds`, the wall time they took. The steps depend on the step alone, so a resumed run scores
    the steps an unbroken run scores.

    Only the main process scores; the others wait for it in the log that follows.
    """

    def __init__(
        self,
        trainer: Trainer,
        specs: tuple[TaskSpec, ...],
        every_steps: int,
        batch_size: int = 64,
        first_step: int | None = None,
    ) -> None:
        self.trainer = trainer
        self.specs = specs
        self.every_steps = every_steps
        self.batch_size = batch_size
        self.first_step = first_step

    def scores_at(self, state: TrainerState) -> bool:
        if self.first_step is not None:
            return state.global_step in doubling_steps(self.first_step, state.max_steps)
        return state.global_step % self.every_steps == 0 or state.global_step == state.max_steps

    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if self.first_step is not None and self.scores_at(state):
            control.should_evaluate = True

    def on_evaluate(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs: Any
    ) -> None:
        if not self.scores_at(state):
            return
        start = time.perf_counter()
        logs: dict[str, float] = {}
        if state.is_world_process_zero:
            model = self.trainer.accelerator.unwrap_model(self.trainer.model, keep_torch_compile=False)
            tokenizer = self.trainer.processing_class
            assert isinstance(tokenizer, PreTrainedTokenizerBase)
            try:
                scores = evaluate(model, tokenizer, self.specs, self.batch_size, bootstrap_iters=0)
            finally:
                model.train()
            logs = {f'eval_{key}': value for key, value in flat_scores(scores).items()}
        # Every process logs: the Trainer's log sums the token count over processes, a collective operation.
        self.trainer.log(logs | {'eval_downstream_seconds': time.perf_counter() - start})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Score a saved causal language model on a suite of lm_eval tasks.')
    parser.add_argument('model_name_or_path')
    parser.add_argument('--suite', choices=sorted(SUITES), required=True)
    parser.add_argument('--output_file', type=Path, required=True)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--limit', type=int, help='Examples per task in place of the suite own limits (for a check).')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    input_variants.register()
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path).to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    start = time.perf_counter()
    scores = evaluate(model, tokenizer, SUITES[args.suite], args.batch_size, args.limit)
    result = {
        'suite': args.suite,
        'limit': args.limit,
        'lm_eval_version': lm_eval.__version__,
        'device': torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
        'torch_threads': torch.get_num_threads(),
        'seconds': time.perf_counter() - start,
        'tasks': scores,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(result, indent=2) + '\n')
    for name, metrics in scores.items():
        print(name, json.dumps(metrics))


if __name__ == '__main__':
    main()
