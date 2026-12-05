import copy
import logging
import os
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from datasets import Dataset, IterableDataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollator,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_pt_utils import AcceleratorConfig

from staticlm.cli.arguments import (
    DataTrainingArguments,
    ModelArguments,
    ParsedArguments,
)
from staticlm.data import JoinedBlocks, load_blocks, resolve_block_size
from staticlm.data_collator import (
    BlockMaskedLMCollator,
    PackedCausalLMCollator,
    PackedMaskedLMCollator,
    causal_lm_collator,
)
from staticlm.models.static_lm.configuration_static_lm import StaticLMConfig, check_known_keys
from staticlm.models.static_lm.modeling_static_lm import (
    StaticLMForCausalLM,
    StaticLMForMaskedLM,
    StaticLMHeadModel,
    StaticLMPreTrainedModel,
    require_packing_support,
)
from staticlm.sources import SourceStream, build_sources
from staticlm.special_tokens import TEXT_START_TOKEN_ID, appended_eos_token, text_boundary_tokens
from staticlm.static_table import load_static_table
from staticlm.tensor_parallel import shard_model
from staticlm.trainer import StaticLMTrainer
from staticlm.training_args import autotp_size, load_deepspeed_config

logger = logging.getLogger(__name__)


def build_model(model_args: ModelArguments, mlm: bool) -> PreTrainedModel:
    """A new model holding the static table, from `config_name` (or the default config of `model_type`): the
    `AutoModelForMaskedLM` model with `mlm`, else the `AutoModelForCausalLM` one.

    `config_overrides` applies on top of the config and `text_config_overrides` on top of a `static_lm` model's
    `text_config`. A `static_lm` model is built with `from_model2vec`, which reads the tables, sets the sizes and
    records where the tables came from. Another model type, such as a research model, gets the table's
    `vocab_size` and `embedding_size` and the table alone.
    """
    if model_args.config_name is not None:
        config = AutoConfig.from_pretrained(model_args.config_name)
        check_known_keys(type(config), config.to_dict(), model_args.config_name)
        if isinstance(config, StaticLMConfig):
            text_config = config.get_text_config()
            check_known_keys(type(text_config), text_config.to_dict(), f'text_config of {model_args.config_name}')
    else:
        config = AutoConfig.for_model(model_args.model_type)
    if model_args.config_overrides is not None:
        config.update_from_string(model_args.config_overrides)
    if model_args.text_config_overrides is not None:
        if not isinstance(config, StaticLMConfig):
            raise ValueError(f'text_config_overrides needs a static_lm model, got model_type={config.model_type!r}')
        config.get_text_config().update_from_string(model_args.text_config_overrides)
    if model_args.attn_implementation is not None:
        config._attn_implementation = model_args.attn_implementation
    if isinstance(config, StaticLMConfig):
        model_class = StaticLMForMaskedLM if mlm else StaticLMForCausalLM
        return model_class.from_model2vec(
            model_args.static_model_name_or_path,
            revision=model_args.static_model_revision,
            output_model_name_or_path=model_args.output_static_model_name_or_path,
            output_revision=model_args.output_static_model_revision,
            random_seed=model_args.static_table_random_seed,
            config=config,
        )
    if model_args.output_static_model_name_or_path is not None:
        raise ValueError(
            f'output_static_model_name_or_path needs a static_lm model, got model_type={config.model_type!r}'
        )
    table = load_static_table(
        model_args.static_model_name_or_path,
        revision=model_args.static_model_revision,
        random_seed=model_args.static_table_random_seed,
    )
    config.vocab_size, config.embedding_size = table.shape
    config.validate()
    auto_class = AutoModelForMaskedLM if mlm else AutoModelForCausalLM
    model: PreTrainedModel = auto_class.from_config(config, static_table=table)
    return model


def build_collator(tokenizer: PreTrainedTokenizerBase, data_args: DataTrainingArguments) -> DataCollator:
    """The collator of the blocks, or of the packed rows with `packing`."""
    if data_args.packing:
        if data_args.mlm:
            return PackedMaskedLMCollator(tokenizer, data_args.mlm_probability)
        return PackedCausalLMCollator(tokenizer, data_args.packing_mask_document_starts)
    if data_args.mlm:
        # The blocks hold no special_tokens_mask, so the collator finds [CLS], [SEP], [UNK] and the other special
        # tokens through the tokenizer and never masks them. run_mlm.py keeps the tokenizer's special_tokens_mask,
        # which marks only the [CLS] and [SEP] it adds, so [UNK] and a [MASK] written in the text could be masked.
        return BlockMaskedLMCollator(tokenizer, mlm=True, mlm_probability=data_args.mlm_probability)
    return causal_lm_collator


def log_output_cost(model: PreTrainedModel) -> None:
    """Log what the output layer of a `static_lm` model costs (`StaticLMHeadModel.output_cost`), or that it has no
    `cost()`, as an output layer registered outside StaticLM may not."""
    if not isinstance(model, StaticLMHeadModel):
        return
    try:
        logger.info(f'output layer: {model.output_cost()}')
    except NotImplementedError:
        logger.info(f'output layer: {type(model.lm_head).__name__} has no cost()')


class TrainingInputs(NamedTuple):
    """What `build_training_inputs` gives the trainer besides the model and its arguments."""

    tokenizer: PreTrainedTokenizerBase
    data_collator: DataCollator
    train_dataset: Dataset | IterableDataset | JoinedBlocks | SourceStream
    eval_dataset: Dataset | IterableDataset | JoinedBlocks | None
    end_token: int | None
    """The id every training text ends in (`text_end_token`), for a causal model with `add_special_tokens` or
    `append_eos_token`; else none."""
    start_token: int | None
    """The id every training text begins with, for a causal model with `add_special_tokens`; else none."""


def log_model(model: PreTrainedModel, log: logging.Logger = logger) -> None:
    """Log the model's trainable parameters and its output layer's cost with `log`."""
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f'{model.config.model_type}: {num_parameters} trainable parameters')
    log_output_cost(model)


def build_training_inputs(
    model: PreTrainedModel, model_args: ModelArguments, data_args: DataTrainingArguments, args: TrainingArguments
) -> TrainingInputs:
    """The tokenizer, collator and datasets that train `model`, which `build_model` built: the tokenizer of the
    static table at the commit the table was read at, which must hold one token per row, and the blocks of
    `block_size` (unset: the Transformer's `max_position_embeddings`), cut on the main process first, or the stream
    of `train_sources`. With `packing`, it also sets `args.remove_unused_columns` false, so that the collator gets
    `seq_lengths`."""
    # A static_lm model records the commit its table was read at; its tokenizer is read there too.
    revision = getattr(model.config, 'static_model_revision', model_args.static_model_revision)
    tokenizer = AutoTokenizer.from_pretrained(model_args.static_model_name_or_path, revision=revision)
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f'the tokenizer of {model_args.static_model_name_or_path} has {len(tokenizer)} tokens, but its static '
            f'table has {model.config.vocab_size} rows; the two must cover one vocabulary'
        )
    # Before tokenizing, so that a packed collator stops a tokenizer without a pad token at once.
    data_collator = build_collator(tokenizer, data_args)
    # Before any data is read, so that texts that would end in no token stop the run at once.
    end_token = start_token = None
    if (data_args.add_special_tokens or data_args.append_eos_token) and model.can_generate():
        end_token = text_end_token(tokenizer, data_args)
    if data_args.add_special_tokens and model.can_generate():
        start_token = text_boundary_tokens(tokenizer).start
    block_size = resolve_block_size(
        data_args.block_size, getattr(model.config.get_text_config(), 'max_position_embeddings', None)
    )
    blocks = partial(load_blocks, data_args, tokenizer=tokenizer, block_size=block_size)
    with args.main_process_first(desc='tokenizing and grouping the texts'):
        if data_args.train_sources is not None:
            train_dataset: Dataset | IterableDataset | JoinedBlocks | SourceStream = build_train_stream(
                data_args, args, tokenizer, block_size
            )
        else:
            train_dataset = blocks('train', count=data_args.max_train_samples)
        eval_dataset = None
        if args.do_eval:
            eval_dataset = blocks('validation', count=data_args.max_eval_samples)
    if data_args.packing:
        # The collator reads seq_lengths, which the model's forward does not take and the Trainer would drop.
        args.remove_unused_columns = False
    return TrainingInputs(tokenizer, data_collator, train_dataset, eval_dataset, end_token, start_token)


def text_end_token(tokenizer: PreTrainedTokenizerBase, data_args: DataTrainingArguments) -> int:
    """The id every text of the training data ends in, on which a causal language model learns to stop: the EOS with
    `append_eos_token`, else, with `add_special_tokens`, the id the tokenizer's template puts after a text
    (`text_boundary_tokens`).

    Raises:
        ValueError: The texts would end in no token, so the model would never read one; the message names the
            settings that give them one.
    """
    if data_args.append_eos_token:
        return appended_eos_token(tokenizer, data_args.add_special_tokens)
    end = text_boundary_tokens(tokenizer).end
    if end is not None:
        return end
    name = type(tokenizer).__name__
    off = 'or set add_special_tokens false to train without an end token (generation then runs to max_new_tokens)'
    if tokenizer.eos_token_id is None:
        raise ValueError(
            f'the tokenizer {name} puts no token after a text and has no EOS token, so the model could not learn '
            f'where a text ends: name one of its tokens as its EOS (tokenizer.eos_token = ...; '
            f'tokenizer.save_pretrained(...)) and set append_eos_token true, {off}'
        )
    fixes = ['set append_eos_token true, which puts the EOS after every text']
    if _appends_eos_when_told(tokenizer):
        fixes.append('save the tokenizer with tokenizer.add_eos_token = True, after which it appends the EOS itself')
    raise ValueError(
        f'the tokenizer {name} has the EOS token {tokenizer.eos_token!r} (id {tokenizer.eos_token_id}) but does not '
        f'put it after a text, so the model would never read it and could not learn to stop: {", ".join(fixes)}, '
        f'{off}'
    )


def _appends_eos_when_told(tokenizer: PreTrainedTokenizerBase) -> bool:
    # Transformers' add_eos_token rebuilds the template of a tokenizers-backed tokenizer from add_bos_token and
    # add_eos_token alone, which drops any other token of a template; offered only where the rebuilt template keeps
    # the start token and appends the EOS.
    if not hasattr(type(tokenizer), 'add_eos_token'):
        return False
    told = copy.deepcopy(tokenizer)
    told.add_eos_token = True
    return text_boundary_tokens(told) == (text_boundary_tokens(tokenizer).start, tokenizer.eos_token_id)


def check_global_batch_size(trainer: StaticLMTrainer) -> None:
    """Raise if the trainer runs another number of blocks per step than `global_batch_size` asks for."""
    args = trainer.args
    if args.global_batch_size is not None and trainer.get_total_train_batch_size(args) != args.global_batch_size:
        # WORLD_SIZE missed the GPUs, as in a single process that sees several GPUs and wraps the model in
        # nn.DataParallel.
        raise ValueError(
            f'global_batch_size ({args.global_batch_size}) gave per_device_train_batch_size '
            f'{args.per_device_train_batch_size}, but the Trainer runs {trainer.get_total_train_batch_size(args)} '
            f'blocks per step ({args.n_gpu} GPUs in one process); start one process per GPU with torchrun or '
            'accelerate launch'
        )


def build_trainer(arguments: ParsedArguments) -> StaticLMTrainer:
    """Build the model, datasets and trainer described by `arguments`.

    Returns:
        A trainer ready for `train()`.
    """
    model_args, data_args, args = arguments
    set_seed(args.seed)
    model = build_model(model_args, data_args.mlm)
    if data_args.packing:
        require_packing_support(model, StaticLMHeadModel)
    log_model(model)
    if args.tensor_parallel_size() > 1:
        model = shard_model(model, args.tensor_parallel_size(), args.device)
    inputs = build_training_inputs(model, model_args, data_args, args)
    if inputs.end_token is not None:
        # Every text of the training data ends in this token, so generate stops where the model writes one.
        model.generation_config.eos_token_id = inputs.end_token
    if model.can_generate():
        # What a prompt starts with at generation (prompt_start_ids): null where the texts began with no token.
        setattr(model.config, TEXT_START_TOKEN_ID, inputs.start_token)
    trainer = StaticLMTrainer(
        model=model,
        args=args,
        train_dataset=inputs.train_dataset,
        eval_dataset=inputs.eval_dataset,
        data_collator=inputs.data_collator,
        # Saved next to the weights, so that AutoTokenizer.from_pretrained reads the model directory.
        processing_class=inputs.tokenizer,
        card_datasets=card_datasets(data_args),
    )
    check_global_batch_size(trainer)
    return trainer


def build_train_stream(
    data_args: DataTrainingArguments, args: TrainingArguments, tokenizer: PreTrainedTokenizerBase, block_size: int
) -> SourceStream:
    """The `SourceStream` of `data_args.train_sources`: the first `max_train_samples` blocks (endless without it, the
    Trainer stopping at `max_steps`), in the order of `data_seed` (else `seed`), with its record and unit counts in
    `<output_dir>/data_sources`.

    Raises:
        ValueError: `dataloader_num_workers` is not 0 (the stream runs its own processes), or the processes of a
            distributed run would each read the stream (`dispatch_batches` false) or share batches (DeepSpeed AutoTP,
            `parallelism_config`): only the main process reads it, and hands each process a share of its own.
    """
    assert data_args.train_sources is not None
    dispatch = (
        args.accelerator_config.dispatch_batches if isinstance(args.accelerator_config, AcceleratorConfig) else None
    )
    shared = autotp_size(load_deepspeed_config(args.deepspeed)) > 1 or args.parallelism_config is not None
    if dispatch is False or shared:
        raise ValueError(
            'train_sources is read by the main process alone, one share per process: not with dispatch_batches false, '
            'AutoTP or parallelism_config'
        )
    if args.dataloader_num_workers:
        raise ValueError(
            f'train_sources tokenizes in processes of its own (source_workers), so dataloader_num_workers must be 0, '
            f'not {args.dataloader_num_workers}'
        )
    usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 2
    return SourceStream(
        build_sources(data_args.train_sources, data_args.train_source_weights),
        tokenizer,
        block_size,
        data_args.add_special_tokens,
        seed=args.seed if args.data_seed is None else args.data_seed,
        total_blocks=data_args.max_train_samples,
        record_dir=None if args.output_dir is None else Path(args.output_dir) / 'data_sources',
        workers=data_args.source_workers or max(1, usable - 1),
        cache_dir=None if data_args.source_cache_dir is None else Path(data_args.source_cache_dir),
        on_exhausted=data_args.source_exhausted,
        exclude_ids=read_exclude_ids(data_args.source_exclude_ids),
        download=data_args.source_download,
        window_units=data_args.source_window_units,
        append_eos_token=data_args.append_eos_token,
    )


def read_exclude_ids(path: str | None) -> frozenset[str]:
    """The ids of `source_exclude_ids`, one a line; none without a file.

    Raises:
        ValueError: The file lists no id, which would exclude nothing.
    """
    if path is None:
        return frozenset()
    ids = frozenset(line.strip() for line in Path(path).read_text().splitlines() if line.strip())
    if not ids:
        raise ValueError(f'source_exclude_ids {path} lists no id')
    return ids


def card_datasets(data_args: DataTrainingArguments) -> list[str] | None:
    """The training dataset for the model card: `dataset_name` when it names a Hub dataset. A local directory is left
    out, since a push would publish the card."""
    dataset = data_args.dataset_name
    return None if dataset is None or Path(dataset).exists() else [dataset]


def save_final_model(trainer: StaticLMTrainer) -> Path:
    """Save the trained model and its tokenizer at the root of `output_dir`, as `run_clm.py` does, with the model
    card of a StaticLM model (`StaticLMTrainer.create_model_card`).

    With `push_to_hub`, `save_model` uploads `output_dir` after `Trainer.push_to_hub` writes the card, the same card
    as the one written here. A research model gets no card: the Trainer's card for it would name its config file, a
    local path, as the base model.

    Returns:
        `output_dir`.
    """
    trainer.save_model()
    if isinstance(trainer.model, StaticLMPreTrainedModel):
        trainer.create_model_card()
    output_dir = trainer.args.output_dir
    assert output_dir is not None  # TrainingArguments fills in a default
    logger.info(f'Saved model to {output_dir}')
    return Path(output_dir)


def end_distributed() -> None:
    """Wait for every process of a distributed run, then end its process group; nothing in a single process.

    Repeated two-process gloo runs of the DDP tests of research/tests/test_time_limit.py on Linux aborted while
    exiting (SIGABRT, "terminate called without an active exception", no Python frame), after their work was done, in
    3 of 60 that left without ending the group and 6 of 240 that ended it without the wait; with the wait, 0 of 220.
    Which native thread aborts was not found, and NCCL was not measured. The other processes wait here while the main
    process saves the final model and removes the checkpoints, up to the process group's timeout.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def train(arguments: ParsedArguments) -> Path:
    """Train a model and save it, with its tokenizer and model card, at the root of `output_dir`.

    Returns:
        `output_dir`, the directory of the saved model.
    """
    trainer = build_trainer(arguments)
    trainer.train(resume_from_checkpoint=trainer.args.resume_from_checkpoint)
    return save_final_model(trainer)
