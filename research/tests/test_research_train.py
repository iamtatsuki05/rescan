"""`python -m staticlm_research.train`: the research models and the options of the preliminary experiment."""

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError
from safetensors.numpy import save_file
from transformers import AutoModel, BertTokenizer

from staticlm import StaticLMForCausalLM
from staticlm_research import ReScanDecoder, SpanLM
from staticlm_research.train import build_trainer, check_whole_spans, fit_sample, main, train
from staticlm_research.trainer import ResearchTrainer
from staticlm_research.training_args import ResearchTrainingArguments
from tests.cli.conftest import Parse
from tests.text_configs import small_gpt2_overrides


def _losses(trainer: Any) -> list[float]:
    return [entry['loss'] for entry in trainer.state.log_history if 'loss' in entry]


def test_train_saves_a_loadable_model(train_config: dict[str, Any], parse: Parse) -> None:
    saved = train(parse(train_config))

    model = ReScanDecoder.from_pretrained(saved)
    assert saved == Path(train_config['output_dir'])
    # The Trainer's card would name the config file as the base model; a research model gets none.
    assert not (saved / 'README.md').exists()
    assert model.config.vocab_size == 40 and model.config.conditioning == 'residual'


def test_main_trains_from_a_config_file_and_flags(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parse(train_config)  # writes tmp_path / 'train.yaml'
    output_dir = tmp_path / 'from_flags'
    monkeypatch.setattr(
        'sys.argv', ['staticlm-research-train', str(tmp_path / 'train.yaml'), '--output_dir', str(output_dir)]
    )
    main()
    assert (output_dir / 'model.safetensors').exists()


def test_the_trainer_and_arguments_are_the_research_ones(train_config: dict[str, Any], parse: Parse) -> None:
    arguments = parse(train_config)
    assert isinstance(arguments.training_args, ResearchTrainingArguments)
    assert isinstance(build_trainer(arguments), ResearchTrainer)


def test_a_research_model_records_no_end_token_as_before(train_config: dict[str, Any], parse: Parse) -> None:
    # The research trainer never wrote one; runs made with it keep the generation config they had.
    static_lm = {'model_type': 'static_lm', 'config_overrides': 'input_embedding=learned'}
    static_lm['text_config_overrides'] = small_gpt2_overrides(n_embd=32, n_positions=8)
    trainer = build_trainer(parse(train_config | static_lm | {'max_steps': 1}))

    assert isinstance(trainer.model, StaticLMForCausalLM) and trainer.model.generation_config is not None
    assert trainer.model.generation_config.eos_token_id is None


def test_tiny_training_loss_goes_down(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(train_config))
    trainer.train()
    losses = _losses(trainer)
    assert len(losses) == 8
    assert losses[-1] < losses[0] - 0.5


def test_text_config_overrides_need_a_static_lm_model(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['text_config_overrides'] = 'n_layer=2'
    with pytest.raises(ValueError, match="text_config_overrides needs a static_lm model, got model_type='rescan'"):
        build_trainer(parse(train_config))


def _lr_factors(train_config: dict[str, Any], parse: Parse, **training: Any) -> list[float]:
    train_config.update(training)
    trainer = build_trainer(parse(train_config))
    trainer.create_optimizer_and_scheduler(num_training_steps=100)
    scheduler = trainer.lr_scheduler
    assert isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
    return [scheduler.lr_lambdas[0](step) for step in range(101)]


def test_prelim_cosine_matches_the_prelim_formula(train_config: dict[str, Any], parse: Parse) -> None:
    f = _lr_factors(train_config, parse, custom_lr_scheduler='prelim_cosine', warmup_steps=10)
    for step in (0, 4, 9, 10, 50, 99):
        expected = min(1.0, (step + 1) / 10) * 0.5 * (1 + math.cos(math.pi * step / 100))
        assert f[step] == pytest.approx(expected)


def test_without_a_custom_scheduler_lr_scheduler_type_applies(train_config: dict[str, Any], parse: Parse) -> None:
    f = _lr_factors(train_config, parse, custom_lr_scheduler=None, lr_scheduler_type='cosine', warmup_steps=10)
    assert f[5] == pytest.approx(0.5)
    assert f[10] == pytest.approx(1.0)
    assert f[55] == pytest.approx(0.5)


def test_prelim_cosine_run_writes_a_model_card(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['max_steps'] = 2
    trainer = build_trainer(parse(train_config))
    trainer.train()
    trainer.create_model_card()

    card = (Path(train_config['output_dir']) / 'README.md').read_text()
    assert 'lr_scheduler_warmup_steps: 4' in card


@pytest.mark.parametrize(
    'conflict',
    [
        {'custom_lr_scheduler': 'no_such_schedule'},
        {'lr_scheduler_type': 'cosine'},
        {'lr_scheduler_kwargs': {'num_decay_steps': 30}},
    ],
    ids=['unknown name', 'with lr_scheduler_type', 'with lr_scheduler_kwargs'],
)
def test_custom_scheduler_rejects_conflicting_settings(
    train_config: dict[str, Any], parse: Parse, conflict: dict[str, Any]
) -> None:
    train_config.update(conflict)
    with pytest.raises(ValueError):
        parse(train_config)


@pytest.mark.parametrize('decay_all', [True, False])
def test_weight_decay_groups(train_config: dict[str, Any], parse: Parse, decay_all: bool) -> None:
    train_config.update(decay_all_parameters=decay_all, weight_decay=0.01)
    trainer = build_trainer(parse(train_config))
    optimizer = trainer.create_optimizer()
    decay, no_decay = optimizer.param_groups[0], optimizer.param_groups[1]
    assert decay['weight_decay'] == 0.01 and no_decay['weight_decay'] == 0.0

    assert trainer.model is not None
    vectors = {id(p) for p in trainer.model.parameters() if p.dim() == 1}  # biases and LayerNorm parameters
    skipped = {id(p) for p in no_decay['params']}
    assert skipped == (set() if decay_all else vectors)


def test_flags_override_the_config_file(train_config: dict[str, Any], parse: Parse) -> None:
    arguments = parse(train_config, '--max_steps', '7', '--custom_lr_scheduler', 'prelim_cosine')
    args = arguments.training_args
    assert isinstance(args, ResearchTrainingArguments)
    assert (args.max_steps, args.custom_lr_scheduler) == (7, 'prelim_cosine')


def test_invalid_model_config_values_are_rejected(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['config_overrides'] += ',conditioning=mean'
    with pytest.raises(StrictDataclassClassValidationError, match="'mean' is not a valid Conditioning"):
        build_trainer(parse(train_config))


def test_misspelled_model_config_keys_are_rejected(train_config: dict[str, Any], parse: Parse, tmp_path: Path) -> None:
    (tmp_path / 'model.json').write_text('{"model_type": "rescan", "num_hidden_layer": 3}')
    train_config['config_name'] = str(tmp_path / 'model.json')
    with pytest.raises(ValueError, match=r"lacks: \['num_hidden_layer'\]"):
        build_trainer(parse(train_config))


def test_a_separate_output_table_needs_a_static_lm_model(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    output_model = tmp_path / 'output_model'
    output_model.mkdir()
    save_file({'embeddings': np.zeros((40, 4), dtype=np.float32)}, output_model / 'model.safetensors')
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', *(f'w{i}' for i in range(35))]
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(output_model)
    train_config['output_static_model_name_or_path'] = str(output_model)
    with pytest.raises(ValueError, match="needs a static_lm model, got model_type='rescan'"):
        build_trainer(parse(train_config))


def test_mlm_needs_a_model_with_a_masked_lm(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(ValueError, match='Unrecognized configuration class .*ReScanConfig.* AutoModelForMaskedLM'):
        build_trainer(parse(train_config | {'mlm': True}))


def test_packing_refuses_the_research_models(train_config: dict[str, Any], parse: Parse) -> None:
    with pytest.raises(
        ValueError, match=r'packing supports static_lm models \(StaticLMHeadModel\), not ReScanDecoder'
    ):
        build_trainer(parse(train_config | {'packing': True}))


def test_global_batch_size_sets_the_per_device_size(
    train_config: dict[str, Any], parse: Parse, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('WORLD_SIZE', '1')
    del train_config['per_device_train_batch_size']
    train_config.update(global_batch_size=16, gradient_accumulation_steps=2)
    assert parse(train_config).training_args.per_device_train_batch_size == 8


def test_global_and_per_device_batch_sizes_are_exclusive(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['global_batch_size'] = 16
    with pytest.raises(ValueError, match='not both'):
        parse(train_config)


def test_activation_checkpointing_keeps_the_training_run(train_config: dict[str, Any], parse: Parse) -> None:
    def run(**training: Any) -> tuple[list[float], dict[str, torch.Tensor]]:
        config = train_config | {'max_steps': 3, 'logging_steps': 1} | training
        trainer = build_trainer(parse(config))
        trainer.train()
        assert trainer.model is not None
        return _losses(trainer), {name: p.detach().clone() for name, p in trainer.model.named_parameters()}

    train_config['config_overrides'] += ',num_hidden_layers=2'
    losses, weights = run()
    ckpt_losses, ckpt_weights = run(activation_checkpointing=True)

    assert ckpt_losses == pytest.approx(losses, abs=1e-6)
    for name, value in weights.items():
        torch.testing.assert_close(ckpt_weights[name], value, rtol=0, atol=1e-6)


def test_activation_checkpointing_rejects_a_recurrent_backbone(train_config: dict[str, Any], parse: Parse) -> None:
    train_config['config_overrides'] += ',backbone=gru'
    train_config.update(max_steps=3, logging_steps=1, activation_checkpointing=True)
    with pytest.raises(ValueError, match="backbone='gru'"):
        build_trainer(parse(train_config)).train()


SPAN_MODEL = 'hidden_size=32,planner_layers=1,max_position_embeddings=8,span_length=4'


@pytest.mark.parametrize(
    'extra', ['', ',planner_only=true', ',plan=oracle,plan_noise=0.3', ',plan=flow,plan_noise=0.3']
)
def test_span_model_trains_evaluates_and_reloads(train_config: dict[str, Any], parse: Parse, extra: str) -> None:
    train_config.update(
        model_type='span_lm', config_overrides=SPAN_MODEL + extra, max_steps=100, eval_strategy='steps', eval_steps=50
    )
    trainer = build_trainer(parse(train_config))
    trainer.train()
    final_dir = Path(train_config['output_dir']) / 'final'
    trainer.save_model(str(final_dir))

    losses = _losses(trainer)
    assert losses[-1] < losses[0] - 0.5
    assert [entry['step'] for entry in trainer.state.log_history if 'eval_loss' in entry] == [50, 100]
    loaded = AutoModel.from_pretrained(final_dir)
    assert isinstance(loaded, SpanLM) and loaded.config.planner_only == ('planner_only' in extra)


def test_span_option_combinations_are_checked_with_the_config(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(
        model_type='span_lm', config_overrides='max_position_embeddings=8,span_length=4,plan_noise=0.3'
    )
    with pytest.raises(StrictDataclassClassValidationError, match='plan_noise applies to plan=oracle or flow only'):
        build_trainer(parse(train_config))


def test_span_model_blocks_must_hold_whole_spans(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(model_type='span_lm', config_overrides=SPAN_MODEL, block_size=6)
    with pytest.raises(ValueError, match=r'block_size 6 must be a multiple of the span_length of the model \(4\)'):
        build_trainer(parse(train_config))


def test_whole_spans_are_checked_against_the_block_size() -> None:
    check_whole_spans(None, 4)
    check_whole_spans(8, 4)
    with pytest.raises(ValueError, match=r'block_size 6 must be a multiple of the span_length of the model \(4\)'):
        check_whole_spans(6, 4)


def test_flow_standardization_is_fitted_on_training_blocks(train_config: dict[str, Any], parse: Parse) -> None:
    train_config.update(model_type='span_lm', config_overrides='max_position_embeddings=8,span_length=4,plan=flow')
    trainer = build_trainer(parse(train_config))
    model = trainer.model
    assert isinstance(model, SpanLM)
    # The training text repeats one line, so every block's spans have the same few vectors: not the zero/one default.
    assert not torch.equal(model.flow.code_mean, torch.zeros_like(model.flow.code_mean))
    assert not torch.equal(model.flow.code_std, torch.ones_like(model.flow.code_std))


def test_fit_sample_draws_the_same_blocks_for_a_seed(train_config: dict[str, Any], parse: Parse) -> None:
    trainer = build_trainer(parse(train_config))
    dataset = trainer.train_dataset
    assert dataset is not None
    first, again, other = fit_sample(dataset, 0), fit_sample(dataset, 0), fit_sample(dataset, 1)  # type: ignore[arg-type]
    assert first.shape == (256, 8) and torch.equal(first, again)
    assert not torch.equal(first, other)


class _ScaledOutput(torch.nn.Module):
    """An output layer registered outside staticlm, without `cost()`: the static rows times a learned scale."""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int, small_size: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, embedding_size)
        self.scale = torch.nn.Parameter(torch.ones(vocab_size))

    def forward(self, hidden: torch.Tensor, static_table: torch.Tensor | None) -> torch.Tensor:
        assert static_table is not None
        return torch.nn.functional.linear(self.proj(hidden), static_table) * self.scale


@pytest.mark.parametrize('entry', ['staticlm', 'research'])
def test_both_entry_points_train_an_output_layer_without_cost(
    train_config: dict[str, Any],
    parse: Parse,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    entry: str,
) -> None:
    from staticlm.cli.arguments import parse_arguments as parse_staticlm
    from staticlm.cli.train import build_trainer as build_staticlm_trainer
    from staticlm.models.static_lm.modeling_static_lm import OUTPUT_EMBEDDINGS, OutputSpec, TableUse
    from tests.config_files import write_config

    monkeypatch.setitem(OUTPUT_EMBEDDINGS, 'scaled', OutputSpec(TableUse.READ, small=False, build=_ScaledOutput))
    for key in ('custom_lr_scheduler', 'decay_all_parameters'):
        train_config.pop(key)
    train_config.update(
        model_type='static_lm',
        config_overrides='input_embedding=static,output_embedding=scaled',
        text_config_overrides=small_gpt2_overrides(n_embd=32, n_positions=8),
        max_steps=2,
    )
    with caplog.at_level(logging.INFO):
        if entry == 'staticlm':
            trainer = build_staticlm_trainer(parse_staticlm([str(write_config(tmp_path / 'lm.yaml', train_config))]))
        else:
            trainer = build_trainer(parse(train_config))
    trainer.train()

    assert any('output layer: _ScaledOutput has no cost()' in message for message in caplog.messages)
    assert trainer.state.global_step == 2


def test_a_static_lm_whose_body_has_no_position_limit_trains_with_a_block_size(
    train_config: dict[str, Any], parse: Parse, tmp_path: Path
) -> None:
    # Mamba's config has no max_position_embeddings (as Bloom's and xLSTM's): block_size alone sets the length.
    model_config = {
        'model_type': 'static_lm',
        'vocab_size': 40,
        'embedding_size': 8,
        'input_embedding': 'static',
        'output_embedding': 'learned',
        'text_config': {
            'model_type': 'mamba',
            'hidden_size': 16,
            'num_hidden_layers': 1,
            'vocab_size': 1,
            'pad_token_id': None,
            'bos_token_id': None,
            'eos_token_id': None,
        },
    }
    (tmp_path / 'mamba.json').write_text(json.dumps(model_config))
    config = {k: v for k, v in train_config.items() if k not in ('model_type', 'config_overrides')}
    trainer = build_trainer(
        parse(config | {'config_name': str(tmp_path / 'mamba.json'), 'block_size': 8, 'max_steps': 2})
    )
    trainer.train()
    assert trainer.state.global_step == 2


def test_a_budget_larger_than_the_training_data_is_refused(train_config: dict[str, Any], parse: Parse) -> None:
    # The training text cuts into 999 blocks of 8.
    with pytest.raises(ValueError, match='max_train_samples is 5000 blocks, but the training data hold 999'):
        build_trainer(parse(train_config | {'max_train_samples': 5000}))
