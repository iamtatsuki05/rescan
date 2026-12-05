"""Scores through lm-evaluation-harness equal the same scores computed by hand from the model's log-likelihoods, with
[CLS] opening every context, as it opens every training document."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from staticlm import StaticLMForCausalLM
from staticlm.models.static_lm.modeling_static_lm import INPUT_EMBEDDINGS
from tests import tokenizer_families
from tests.text_data import FIRST_WORD_ID, save_tokenizer

lm_eval = pytest.importorskip('lm_eval')
from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from staticlm_research import downstream, scored_steps
from staticlm_research.downstream import StaticLMHarnessModel, TaskSpec, flat_scores, scores_of
from staticlm_research.input_variants import INPUT_VARIANTS
from staticlm_research.train import build_trainer
from tests.cli.conftest import Parse

V = 40
CLS = 2
Pair = tuple[StaticLMForCausalLM, PreTrainedTokenizerBase]
GPT2: dict[str, Any] = {'model_type': 'gpt2', 'n_embd': 16, 'n_layer': 1, 'n_head': 2, 'n_positions': 32}
GPT2 |= {'vocab_size': 1, 'bos_token_id': None, 'eos_token_id': None}
GPT2 |= dict.fromkeys(('resid_pdrop', 'embd_pdrop', 'attn_pdrop', 'summary_first_dropout'), 0.0)


@pytest.fixture
def model_and_tokenizer(tmp_path: Path) -> Pair:
    static_model = tmp_path / 'static_model'
    static_model.mkdir()
    rows = np.random.default_rng(0).standard_normal((V, 8)).astype(np.float32)
    save_file({'embeddings': rows}, static_model / 'model.safetensors')
    save_tokenizer(static_model, V)
    torch.manual_seed(0)
    model = StaticLMForCausalLM.from_model2vec(str(static_model), text_config=GPT2).eval()
    return model, AutoTokenizer.from_pretrained(static_model)


def words(*ids: int) -> str:
    return ' '.join(f'w{i - FIRST_WORD_ID}' for i in ids)


def by_hand(model: StaticLMForCausalLM, context: list[int], continuation: list[int]) -> float:
    """Sum of the log-probabilities of `continuation` after `context`, from one forward pass."""
    ids = torch.tensor([context + continuation])
    with torch.no_grad():
        logprobs = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
    return sum(logprobs[len(context) + i - 1, token].item() for i, token in enumerate(continuation))


def loglikelihoods(harness: HFLM, pairs: list[tuple[str, str]]) -> list[float]:
    requests = [Instance('loglikelihood', {}, pair, idx) for idx, pair in enumerate(pairs)]
    return [ll for ll, _ in harness.loglikelihood(requests, disable_tqdm=True)]


def test_a_context_is_opened_by_cls_and_split_from_its_continuation(model_and_tokenizer: Pair) -> None:
    model, tokenizer = model_and_tokenizer
    harness = StaticLMHarnessModel(model, tokenizer, batch_size=4)
    scored = loglikelihoods(harness, [(words(7, 8), ' ' + words(9, 10)), ('', words(11, 12, 13))])
    assert scored == pytest.approx([by_hand(model, [CLS, 7, 8], [9, 10]), by_hand(model, [CLS], [11, 12, 13])])


def test_a_context_is_opened_by_the_bos_of_a_llama_tokenizer(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('llama', tmp_path)
    rows = np.random.default_rng(0).standard_normal((len(tokenizer), 8)).astype(np.float32)
    save_file({'embeddings': rows}, tmp_path / 'model.safetensors')
    torch.manual_seed(0)
    model = StaticLMForCausalLM.from_model2vec(str(tmp_path), text_config=GPT2).eval()
    harness = StaticLMHarnessModel(model, tokenizer, batch_size=4)
    context, continuation = (tokenizer_families.word_ids(tokenizer, ids) for ids in ([1, 2], [3, 4]))

    scored = loglikelihoods(harness, [('w1 w2', ' w3 w4')])

    assert scored == pytest.approx([by_hand(model, [tokenizer.bos_token_id, *context], continuation)])


def test_the_harness_needs_a_token_before_every_text(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('gpt2', tmp_path)

    with pytest.raises(ValueError, match='puts no token before a text'):
        StaticLMHarnessModel(None, tokenizer, batch_size=4)  # type: ignore[arg-type]


def test_the_onnx_harness_scores_as_the_model(model_and_tokenizer: Pair, tmp_path: Path) -> None:
    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnxscript')
    from staticlm import export_onnx_model
    from staticlm.backend.onnx import OnnxBackend

    model, tokenizer = model_and_tokenizer
    model.save_pretrained(tmp_path / 'model')
    export_onnx_model(str(tmp_path / 'model'))
    session = ort.InferenceSession(str(tmp_path / 'model' / 'onnx' / 'model.onnx'), providers=['CPUExecutionProvider'])
    harness = downstream.OnnxHarnessModel(model, tokenizer, 4, OnnxBackend(session))
    # Rows of different lengths in one batch: lm_eval pads the shorter on the right.
    pairs = [(words(7, 8), ' ' + words(9, 10)), ('', words(11, 12, 13)), (words(*range(7, 20)), ' ' + words(9))]

    scored = loglikelihoods(harness, pairs)

    expected = [
        by_hand(model, [CLS, 7, 8], [9, 10]),
        by_hand(model, [CLS], [11, 12, 13]),
        by_hand(model, [CLS, *range(7, 20)], [9]),
    ]
    assert scored == pytest.approx(expected, abs=1e-4)


def test_hfs_defaults_score_other_tokens(model_and_tokenizer: Pair) -> None:
    # The two hazards the wrapper removes. With add_bos_token unset, lm_eval encodes with the tokenizer's default, which
    # for a BERT tokenizer wraps text in [CLS] ... [SEP], and the continuation is cut at the wrong token. Without
    # prefix_token_id it falls back to BOS, then EOS, and a BERT tokenizer has neither.
    model, tokenizer = model_and_tokenizer
    plain = HFLM(pretrained=model, tokenizer=tokenizer, backend='causal', batch_size=4, prefix_token_id=CLS)
    [with_context] = loglikelihoods(plain, [(words(7, 8), ' ' + words(9, 10))])
    assert with_context != pytest.approx(by_hand(model, [CLS, 7, 8], [9, 10]))
    no_prefix = HFLM(pretrained=model, tokenizer=tokenizer, backend='causal', batch_size=4, add_bos_token=False)
    with pytest.raises(TypeError):
        loglikelihoods(no_prefix, [('', words(11, 12, 13))])


def test_perplexity_scores_every_token_after_cls(model_and_tokenizer: Pair) -> None:
    model, tokenizer = model_and_tokenizer
    harness = StaticLMHarnessModel(model, tokenizer, batch_size=4)
    text = [7, 8, 9, 10, 11]
    [rolling] = harness.loglikelihood_rolling([Instance('loglikelihood_rolling', {}, (words(*text),), 0)], True)
    assert rolling == pytest.approx(by_hand(model, [CLS], text))


def test_a_task_scored_through_the_harness_matches_the_hand_score(model_and_tokenizer: Pair, tmp_path: Path) -> None:
    # A BLiMP-like task (sentences alone, the first the right one) and an ARC-like one (a question, then choices).
    model, tokenizer = model_and_tokenizer
    rng = np.random.default_rng(1)
    pairs = [[rng.integers(FIRST_WORD_ID, V, size=4).tolist() for _ in range(2)] for _ in range(24)]
    questions = [rng.integers(FIRST_WORD_ID, V, size=3).tolist() for _ in range(24)]
    choices = [[rng.integers(FIRST_WORD_ID, V, size=2).tolist() for _ in range(3)] for _ in range(24)]
    rows = [
        {'good': words(*good), 'bad': words(*bad), 'question': words(*q), 'choices': [words(*c) for c in cs]}
        for (good, bad), q, cs in zip(pairs, questions, choices, strict=True)
    ]
    (tmp_path / 'data.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    common = f'dataset_path: json\ndataset_kwargs:\n  data_files:\n    test: {tmp_path / "data.jsonl"}\n'
    common += 'test_split: test\noutput_type: multiple_choice\nmetric_list:\n  - metric: acc\n'
    (tmp_path / 'pairs.yaml').write_text(
        'task: toy_pairs\n' + common + 'doc_to_text: ""\ntarget_delimiter: ""\n'
        'doc_to_choice: "{{[good, bad]}}"\ndoc_to_target: 0\n'
    )
    (tmp_path / 'questions.yaml').write_text(
        'task: toy_questions\n' + common + 'doc_to_text: "{{question}}"\ndoc_to_choice: "{{choices}}"\n'
        'doc_to_target: 0\n'
    )
    harness = StaticLMHarnessModel(model, tokenizer, batch_size=8)
    output = lm_eval.simple_evaluate(
        model=harness,
        tasks=['toy_pairs', 'toy_questions'],
        task_manager=TaskManager(include_path=str(tmp_path)),
        bootstrap_iters=0,
        log_samples=False,
    )
    pairs_by_hand = np.mean([by_hand(model, [CLS], good) > by_hand(model, [CLS], bad) for good, bad in pairs])
    questions_by_hand = np.mean(
        [np.argmax([by_hand(model, [CLS, *q], c) for c in cs]) == 0 for q, cs in zip(questions, choices, strict=True)]
    )
    assert 0 < pairs_by_hand < 1 and 0 < questions_by_hand < 1  # the comparison would not catch a constant score
    assert scores_of(output['results'], TaskSpec('toy_pairs', 0, ('acc',)))['acc'] == pytest.approx(pairs_by_hand)
    assert scores_of(output['results'], TaskSpec('toy_questions', 0, ('acc',)))['acc'] == pytest.approx(
        questions_by_hand
    )


def test_flat_scores_name_each_metric_by_task_and_shots() -> None:
    scores = {'sciq_0shot': {'acc': 0.5, 'acc_stderr': 0.1, 'acc_norm': 0.4, 'seconds': 3.0}}
    assert flat_scores(scores) == {'sciq_0shot/acc': 0.5, 'sciq_0shot/acc_norm': 0.4}


def test_training_logs_the_suite_beside_the_dev_loss_at_its_steps(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    scored_at = []

    def fake_evaluate(model: Any, tokenizer: Any, specs: tuple[TaskSpec, ...], *args: Any, **kwargs: Any) -> Any:
        scored_at.append([spec.name for spec in specs])
        return {spec.name: {'acc': 0.25, 'acc_stderr': 0.1, 'seconds': 1.0, 'truncated_share': 0.02} for spec in specs}

    monkeypatch.setattr(downstream, 'evaluate', fake_evaluate)
    config = train_config | {'eval_strategy': 'steps', 'eval_steps': 10, 'downstream_eval_suite': 'training'}
    trainer = build_trainer(parse(config | {'downstream_eval_steps': 20, 'max_steps': 45}))
    trainer.train()

    eval_steps = [entry['step'] for entry in trainer.state.log_history if 'eval_loss' in entry]
    downstream_logs = [entry for entry in trainer.state.log_history if 'eval_sciq_0shot/acc' in entry]
    assert eval_steps == [10, 20, 30, 40, 45]
    assert [entry['step'] for entry in downstream_logs] == [20, 40, 45]  # and the last step
    assert downstream_logs[0]['eval_lambada_openai_0shot/acc'] == 0.25
    assert downstream_logs[0]['eval_lambada_openai_0shot/truncated_share'] == 0.02
    assert 'eval_downstream_seconds' in downstream_logs[0]
    assert scored_at == [[spec.name for spec in downstream.SUITES['training']]] * 3
    assert trainer.model is not None and trainer.model.training


def test_doubling_steps_are_evenly_spaced_in_log_steps() -> None:
    assert sorted(scored_steps.doubling_steps(4, 45)) == [4, 6, 8, 11, 16, 23, 32, 45]
    assert sorted(scored_steps.doubling_steps(64, 64)) == [64]


@pytest.mark.parametrize(
    ('steps', 'minutes', 'first', 'points'),
    [(5383, 5, 4096, 2), (86128, 156, 4096, 10), (689024, 1200, 64, 28), (7629395, 13500, 64, 35)],
    ids=['S0 0.353B: the floor', 'S3 5.65B', 'S3 45.2B', 'S3 0.5T'],
)
def test_the_first_scored_step_keeps_the_scores_within_their_share_of_a_run(
    steps: int, minutes: float, first: int, points: int
) -> None:
    assert scored_steps.first_step_for(steps, minutes * 60) == first
    assert len(scored_steps.doubling_steps(first, steps)) == points
    assert scored_steps.doubling_steps(first, steps) <= scored_steps.doubling_steps(64, steps)  # the same grid


def test_a_resumed_run_scores_the_doubling_steps_of_an_unbroken_run_once_each(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from staticlm_research.train import train
    from staticlm_research.trainer import ResearchTrainer

    monkeypatch.setattr(downstream, 'evaluate', lambda model, tokenizer, specs, *a, **k: {'sciq_0shot': {'acc': 0.5}})
    scored: list[int] = []
    log = ResearchTrainer.log

    def recording(self: ResearchTrainer, entry: dict[str, float], start_time: float | None = None) -> None:
        if 'eval_sciq_0shot/acc' in entry:
            scored.append(self.state.global_step)
        log(self, entry, start_time)

    monkeypatch.setattr(ResearchTrainer, 'log', recording)
    config = train_config | {'max_steps': 45, 'downstream_eval_suite': 'training', 'downstream_eval_first_step': 4}
    config |= {'eval_strategy': 'steps', 'eval_steps': 10, 'output_dir': str(tmp_path / 'run')}
    train(parse(config | {'max_train_hours': 1e-9}))  # stops at the first logging step, 5, with a checkpoint
    train(parse(config | {'max_train_hours': 1.0}))
    assert scored == [4, 6, 8, 11, 16, 23, 32, 45]


def test_downstream_eval_first_step_replaces_downstream_eval_steps(train_config: dict[str, Any], parse: Parse) -> None:
    config = train_config | {'downstream_eval_suite': 'training', 'downstream_eval_first_step': 4}
    with pytest.raises(ValueError, match='without downstream_eval_steps'):
        parse(config | {'downstream_eval_steps': 20})


def test_an_unknown_suite_fails_before_training(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='unknown downstream_eval_suite'):
        build_trainer(parse(train_config | {'downstream_eval_suite': 'nope'}))


def test_the_harness_counts_the_contexts_it_cuts_to_the_models_length(model_and_tokenizer: Pair) -> None:
    model, tokenizer = model_and_tokenizer
    harness = StaticLMHarnessModel(model, tokenizer, batch_size=4)
    assert harness.max_length == 32
    long_context = words(*([7] * 40))
    loglikelihoods(harness, [(words(7, 8), ' ' + words(9)), (long_context, ' ' + words(9))])
    assert (harness.pairs, harness.truncated) == (2, 1)


def test_lambada_few_shot_examples_come_from_the_development_set() -> None:
    assert 'lambada_openai_devshots' in downstream.task_manager().all_tasks
    assert all(
        spec.task == 'lambada_openai_devshots' for spec in downstream.SUITES['p1_fewshot'] if 'lambada' in spec.task
    )


def test_main_loads_an_input_variant_without_its_registration_by_the_caller(
    model_and_tokenizer: Pair, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, tokenizer = model_and_tokenizer
    monkeypatch.setitem(INPUT_EMBEDDINGS, 'static_small16', INPUT_VARIANTS['static_small16'])
    model = StaticLMForCausalLM.from_model2vec(
        str(tmp_path / 'static_model'), text_config=GPT2, input_embedding='static_small16'
    )
    model.save_pretrained(tmp_path / 'model')
    tokenizer.save_pretrained(tmp_path / 'model')
    monkeypatch.delitem(INPUT_EMBEDDINGS, 'static_small16')
    loaded: list[Any] = []

    def evaluate(model: Any, *args: Any) -> dict[str, Any]:
        loaded.append(model)
        return {}

    monkeypatch.setattr(downstream, 'SUITES', {'check': []})
    monkeypatch.setattr(downstream, 'evaluate', evaluate)

    downstream.main(
        [str(tmp_path / 'model'), '--suite', 'check', '--output_file', str(tmp_path / 'out.json'), '--device', 'cpu']
    )

    assert loaded[0].config.input_embedding == 'static_small16'
    assert loaded[0].model.input_embedding.small.weight.shape == (V, 16)
