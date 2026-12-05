"""Text cut into blocks of tokens, as transformers' `run_clm.py` and `run_mlm.py` (v4.55.0) prepare it.

The texts are read with `datasets.load_dataset`, tokenized with the model's tokenizer (which puts its special tokens
around every text), concatenated and cut into blocks of `block_size` tokens (`group_texts`), or with `packing`, packed
whole into rows of at most `block_size` tokens (`pack_documents`), which the collators of `staticlm.data_collator`
batch. Both `datasets.map` steps cache their result in the `datasets` cache (`HF_DATASETS_CACHE`), except with
`streaming`.

`save_token_blocks` stores such blocks in a token block directory, with each id in the smallest unsigned integer that
holds the vocabulary, and `read_token_blocks` reads one or several of them, memory-mapped, in place of the text;
`read_joined_token_blocks` reads every few consecutive stored blocks as one longer block (`JoinedBlocks`).
`load_blocks` takes the blocks of a split from whichever the arguments name.
"""

import hashlib
import json
import logging
import os
import shlex
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import (
    Dataset,
    Features,
    IterableDataset,
    List,
    Value,
    concatenate_datasets,
    load_dataset,
    load_from_disk,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.dataclasses import dataclass
from torch.utils.data import Dataset as TorchDataset
from transformers import PreTrainedTokenizerBase
from transformers.utils.versions import require_version

from staticlm.parquet import SynchronousParquet
from staticlm.special_tokens import appended_eos_token

TRL_REQUIREMENT = 'trl>=1.19.0'
"""The trl of the `packing` extra in pyproject.toml."""
PACKING_STRATEGIES = ('bfd_split', 'bfd')
"""`trl.data_utils.pack_dataset` strategies that keep the documents apart: `bfd_split` packs the rest of a document
longer than a row as further documents, `bfd` cuts it off. trl's third, `wrapped`, cuts the concatenation as
`group_texts` does without packing."""

logger = logging.getLogger(__name__)

type Split = Literal['train', 'validation']
type TextDataset = Dataset | IterableDataset

FILE_BUILDERS = {'txt': 'text', 'csv': 'csv', 'json': 'json', 'parquet': 'parquet'}
"""File extension -> `datasets` builder that reads it."""


def _extension(path: str) -> str:
    return path.rsplit('.', 1)[-1]


@dataclass(config=ConfigDict(extra='forbid'))
class DataArguments:
    """The text a model is scored on, and how it is cut into blocks. `staticlm train` adds the training data."""

    _argument_group_name: ClassVar[str] = 'data'

    dataset_name: Annotated[
        str | None,
        Field(
            description='Dataset passed to datasets.load_dataset: a Hub id such as Salesforce/wikitext, or a local '
            'directory. Not combined with train_file or validation_file.'
        ),
    ] = None
    dataset_config_name: Annotated[
        str | None, Field(description='Configuration of dataset_name, such as wikitext-103-raw-v1.')
    ] = None
    validation_file: Annotated[
        str | None,
        Field(
            description=f'Text file to score on, with an extension in {sorted(FILE_BUILDERS)}; local, or an hf:// '
            'path. The column text is read, or the first column if there is none.'
        ),
    ] = None
    validation_split_percentage: Annotated[
        int,
        Field(
            gt=0,
            lt=100,
            description='When the data has no validation split, the first this many percent of the train split are '
            'scored on and the rest is trained on.',
        ),
    ] = 5
    keep_linebreaks: Annotated[bool, Field(description='Keep the line breaks of .txt files (one text per line).')] = (
        True
    )
    add_special_tokens: Annotated[
        bool,
        Field(
            description='Put the special tokens of the tokenizer around every text ([CLS] and [SEP] for the potion '
            'tokenizers), so that a model sees where a text starts and ends, as run_clm.py does. false keeps the '
            'text tokens only. Score a model with the setting it was trained with.'
        ),
    ] = True
    append_eos_token: Annotated[
        bool,
        Field(
            description="Put the tokenizer's EOS token after every text, for a tokenizer that has one but does not "
            "append it itself (GPT-2's; Llama's without add_eos_token), so that a causal language model learns to "
            'stop. Refused when the tokenizer has no EOS, or when add_special_tokens already ends every text with a '
            'token. Recorded with the data: in token_blocks.json of a token block directory and in the record of '
            'train_sources.'
        ),
    ] = False
    block_size: Annotated[
        int | None,
        Field(
            ge=1,
            description='Tokens per block. Defaults to, and must not exceed, the max_position_embeddings of the '
            "model's Transformer; a Transformer without one (Bloom, Mamba) has no limit and needs this set.",
        ),
    ] = None
    max_eval_samples: Annotated[
        int | None,
        Field(
            ge=1,
            description='Score only this many blocks, the first ones of the validation data. With packing, the first '
            'rows, which hold the longest texts of the first batches of 1,000 texts.',
        ),
    ] = None
    streaming: Annotated[
        bool,
        Field(
            description='Read and tokenize the texts while iterating, without writing the datasets cache. Training '
            'then reads the blocks in file order and needs max_steps.'
        ),
    ] = False
    preprocessing_num_workers: Annotated[
        int | None,
        Field(ge=1, description='Processes that tokenize and group the texts (datasets.map num_proc).'),
    ] = None
    overwrite_cache: Annotated[
        bool, Field(description='Tokenize and group again instead of reading the datasets cache.')
    ] = False
    packing: Annotated[
        bool,
        Field(
            description='Pack whole texts into rows of at most block_size tokens instead of cutting their '
            'concatenation into blocks, and let a token attend only to the tokens of its own text. Needs trl '
            "1.19 or later (pip install 'staticlm[packing]') and a static_lm model whose Transformer attends to the "
            'whole sequence in every layer (GPT-2, BERT; not ModernBERT).'
        ),
    ] = False
    packing_strategy: Annotated[
        str,
        Field(
            description=f'Packing strategy of trl.data_utils.pack_dataset, from {list(PACKING_STRATEGIES)}: '
            'bfd_split packs the rest of a text longer than block_size as further texts, bfd cuts it off (48 percent '
            'of the tokens of FineWeb at block_size 512).'
        ),
    ] = 'bfd_split'
    packing_mask_document_starts: Annotated[
        bool,
        Field(
            description='With packing, leave the first token of every text out of the causal language model loss, '
            'instead of scoring the last token of the text before it on predicting it.'
        ),
    ] = True
    validation_blocks: Annotated[
        list[str] | None,
        Field(
            min_length=1,
            description='Token block directories written by staticlm tokenize to score on, read in the order given '
            'in place of text. Not combined with the arguments that read or cut text (dataset_name, '
            'validation_file, streaming, packing and the others of TEXT_ARGUMENTS).',
        ),
    ] = None
    join_token_blocks: Annotated[
        bool,
        Field(
            description='Read each block of block_size tokens as consecutive blocks of the token block directories '
            'of train_blocks and validation_blocks joined (not of train_sources), block_size being a multiple of '
            'their block size (2048 from blocks of 512). A directory of n blocks gives n // k blocks of k = '
            'block_size / its block size; nothing is copied. A joined block is a run of the text tokens except '
            'where it spans the end of a batch of 1,000 texts (or of a share of preprocessing_num_workers): the '
            'tokens after the last full stored block of the batch (fewer than one stored block) were dropped, so a '
            'text is cut short there and the next one starts without the end token between them.'
        ),
    ] = False

    TEXT_ARGUMENTS: ClassVar[tuple[str, ...]] = (
        'dataset_name',
        'dataset_config_name',
        'validation_file',
        'validation_split_percentage',
        'keep_linebreaks',
        'streaming',
        'preprocessing_num_workers',
        'overwrite_cache',
        'packing',
    )
    """Arguments that read or cut text, which a token block directory holds already cut."""

    def __post_init__(self) -> None:
        if self.token_block_dirs():
            given = [name for name in self.TEXT_ARGUMENTS if getattr(self, name) != getattr(type(self), name)]
            if given:
                raise ValueError(f'{given} read or cut text, so are not combined with token block directories')
        elif self.join_token_blocks:
            raise ValueError('join_token_blocks joins the blocks of token block directories; name some to read')
        files = self.data_files()
        if self.dataset_name is not None and files:
            raise ValueError(f'set dataset_name or data files, not both: got {self.dataset_name!r} and {files}')
        for path in files.values():
            if _extension(path) not in FILE_BUILDERS:
                raise ValueError(f'{path} must end in one of {sorted(FILE_BUILDERS)}')
        if len({_extension(path) for path in files.values()}) > 1:
            raise ValueError(f'the data files are read by one datasets builder, so need one extension: {files}')
        if self.streaming and (self.preprocessing_num_workers is not None or self.overwrite_cache):
            raise ValueError(
                'streaming tokenizes while iterating, so preprocessing_num_workers and overwrite_cache do not apply'
            )
        self._check_packing()

    def _check_packing(self) -> None:
        if not self.packing:
            for name in ('packing_strategy', 'packing_mask_document_starts'):
                if getattr(self, name) != getattr(DataArguments, name):
                    raise ValueError(f'{name} applies only with packing=true')
            return
        if self.packing_strategy not in PACKING_STRATEGIES:
            raise ValueError(
                f'packing_strategy must be one of {list(PACKING_STRATEGIES)}, got {self.packing_strategy!r}'
            )
        if self.streaming:
            raise ValueError('packing needs the whole dataset to pack, so it cannot be combined with streaming')
        try:
            require_version(TRL_REQUIREMENT)
        except ImportError as error:
            raise ImportError(f"packing needs {TRL_REQUIREMENT}: pip install 'staticlm[packing]'") from error

    def data_files(self) -> dict[str, str]:
        """The files given, by split."""
        return {} if self.validation_file is None else {'validation': self.validation_file}

    def token_block_dirs(self) -> dict[Split, list[str]]:
        """The token block directories given, by split."""
        return {} if self.validation_blocks is None else {'validation': self.validation_blocks}


def load_raw_dataset(args: DataArguments, split: Split, cache_dir: str | None = None) -> TextDataset:
    """One split of the texts, as `run_clm.py` loads them, with the Arrow files of `datasets` in `cache_dir` (by
    default the `datasets` cache).

    Without a validation split in the data, the first `validation_split_percentage` percent of the train split are
    the validation split and the rest is the train split.

    Raises:
        ValueError: With `streaming` and no validation split. `run_clm.py` then holds out rows by their index in the
            stream, which each dataloader worker counts from 0 for its own shards, so training and evaluation
            would disagree on which rows are held out.
    """
    files = args.data_files()
    kwargs: dict[str, Any] = {'streaming': args.streaming, 'cache_dir': cache_dir}
    if args.dataset_name is not None:
        load = partial(load_dataset, args.dataset_name, args.dataset_config_name, **kwargs)
        splits = load()
        if 'validation' in splits:
            return splits[split]
    else:
        builder = FILE_BUILDERS[_extension(next(iter(files.values())))]
        if builder == 'text':
            kwargs['keep_linebreaks'] = args.keep_linebreaks
        if 'validation' in files:
            # Each split from its own file only: run_clm.py loads both, and FineWeb's validation file is as large as
            # its training file.
            if builder == 'parquet' and args.streaming:
                return SynchronousParquet(data_files={split: files[split]}).as_streaming_dataset(split=split)
            return load_dataset(builder, data_files={split: files[split]}, split=split, **kwargs)
        load = partial(load_dataset, builder, data_files=files, **kwargs)
    if args.streaming:
        raise ValueError(
            'streaming needs data with a validation split: set validation_file, or stream a dataset_name that has one'
        )
    percent = args.validation_split_percentage
    return load(split=f'train[:{percent}%]' if split == 'validation' else f'train[{percent}%:]')


def resolve_block_size(block_size: int | None, max_position_embeddings: int | None) -> int:
    """`block_size`, or the model's `max_position_embeddings` when it is not set. A model without one (`None`, as
    Bloom and Mamba) has no limit, and `block_size` must be set."""
    if block_size is None:
        if max_position_embeddings is None:
            raise ValueError('the model has no max_position_embeddings to take the block size from: set block_size')
        return max_position_embeddings
    if max_position_embeddings is not None and block_size > max_position_embeddings:
        raise ValueError(
            f'block_size {block_size} exceeds the max_position_embeddings of the model ({max_position_embeddings})'
        )
    return block_size


def group_texts(texts: pa.Table, block_size: int) -> pa.Table:
    """`run_clm.py`'s `group_texts` on Arrow: concatenate the `input_ids` of a batch of texts and cut them into
    blocks of `block_size`, without turning the ids into Python lists.

    The tokens after the last full block of the batch are dropped. Unlike `run_clm.py`'s, the blocks hold no `labels`:
    `staticlm.data_collator.causal_lm_collator` copies them from `input_ids` in each batch.
    """
    ids = texts['input_ids'].combine_chunks().flatten()
    blocks = pa.FixedSizeListArray.from_arrays(ids.slice(0, len(ids) // block_size * block_size), block_size)
    return pa.table({'input_ids': blocks})


def _token_count(rows: Dataset) -> int:
    lengths = pc.list_value_length(rows.with_format('arrow')['input_ids'])
    return int(pc.sum(lengths).as_py() or 0)


def pack_documents(documents: Dataset, block_size: int, strategy: str, map_kwargs: dict[str, Any]) -> Dataset:
    """Pack tokenized documents (`input_ids` alone) into rows of at most `block_size` tokens.

    Each row holds `input_ids` and `seq_lengths`, the lengths of its documents in order. Documents are packed within
    each `datasets.map` batch of 1,000. Logs how many tokens `bfd` cut off and how full the rows are.
    """
    from trl.data_utils import pack_dataset

    rows = pack_dataset(documents, block_size, strategy=strategy, map_kwargs=map_kwargs)
    tokens, kept = _token_count(documents), _token_count(rows)
    logger.info(
        f'packed {len(documents)} documents ({tokens} tokens) into {len(rows)} rows of at most {block_size} tokens '
        f'(strategy={strategy}); cut {tokens - kept} tokens ({100 * (tokens - kept) / max(tokens, 1):.2f}%) off '
        f'documents longer than a row; the rows are {100 * kept / max(len(rows) * block_size, 1):.2f}% full'
    )
    return rows


def tokenize_into_blocks(
    raw: TextDataset, tokenizer: PreTrainedTokenizerBase, block_size: int, args: DataArguments
) -> TextDataset:
    """Tokenize every non-empty text of `raw` and cut the tokens into blocks of `block_size` (`group_texts`).

    Each block holds `input_ids`, declared as a list of exactly `block_size` ids; the collators make the labels. With
    `args.packing`, the texts are packed instead (`pack_documents`): each row holds `input_ids` and `seq_lengths`.
    """
    # A stream may learn its columns only from its first row.
    column_names = list(raw.features or next(iter(raw)))
    text_column_name = 'text' if 'text' in column_names else column_names[0]
    # datasets keys its cache by what the function reads, so it reads this setting alone, not all of `args`.
    add_special_tokens = args.add_special_tokens

    def tokenize_function(examples: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        # An empty or blank line would add a block of special tokens only. The model reads input_ids, so the
        # tokenizer's attention_mask and token_type_ids are not kept.
        texts = [text for text in examples[text_column_name] if text.strip()]
        return dict(
            tokenizer(
                texts,
                add_special_tokens=add_special_tokens,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
        )

    function = tokenize_function
    if args.append_eos_token:
        # A function of its own, so that without the setting the cache key (the map's fingerprint) is unchanged.
        eos = appended_eos_token(tokenizer, add_special_tokens)

        def function(examples: dict[str, list[str]]) -> dict[str, list[list[int]]]:
            return {'input_ids': [row + [eos] for row in tokenize_function(examples)['input_ids']]}

    features = Features({'input_ids': List(Value('int32'), length=block_size)})
    map_kwargs: dict[str, Any] = {}
    if not args.streaming:
        map_kwargs = {'num_proc': args.preprocessing_num_workers, 'load_from_cache_file': not args.overwrite_cache}
    tokenized = raw.map(function, batched=True, remove_columns=column_names, **map_kwargs)
    if args.packing:
        assert isinstance(tokenized, Dataset)  # packing refuses streaming
        return pack_documents(tokenized, block_size, args.packing_strategy, map_kwargs)
    blocks = tokenized.with_format('arrow').map(
        partial(group_texts, block_size=block_size), batched=True, features=features, **map_kwargs
    )
    return blocks.with_format(None)


def first_blocks(blocks: TextDataset, count: int | None) -> TextDataset:
    """The first `count` blocks (all with `None`), as `max_train_samples` and `max_eval_samples` take them."""
    if count is None:
        return blocks
    return blocks.take(count if isinstance(blocks, IterableDataset) else min(count, len(blocks)))


TOKEN_BLOCKS_INFO = 'token_blocks.json'
"""The file of a token block directory that holds its `TokenBlocksInfo`, written after the blocks."""


class TokenBlocksInfo(BaseModel):
    """How the blocks of a token block directory were made, from `text_file` by `tokenize_into_blocks` with these
    settings. `read_token_blocks` checks the vocabulary, `block_size`, `add_special_tokens`, `append_eos_token` and the
    number of blocks against the run that reads them; the rest says where they came from."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    text_file: str = Field(description='The text file, as given.')
    tokenizer: str = Field(description='The static model whose tokenizer cut the text.')
    tokenizer_revision: str | None = Field(description='The revision of the static model, if one was given.')
    vocab_size: int = Field(description='Tokens of the tokenizer, len(tokenizer).')
    vocab_sha256: str = Field(description="SHA-256 of the tokenizer's tokens in the order of their ids.")
    block_size: int = Field(description='Tokens per block.')
    add_special_tokens: bool = Field(description='Whether the special tokens were put around every text.')
    append_eos_token: bool = Field(
        default=False,
        description="Whether the tokenizer's EOS token was put after every text. Written only when true, so that the "
        'file of a directory without it is the one earlier versions wrote and read.',
    )
    keep_linebreaks: bool = Field(description='Whether the line breaks of a .txt file were kept.')
    preprocessing_num_workers: int | None = Field(
        description='Processes that tokenized and grouped the texts; each cuts its own contiguous share of them, so '
        'the dropped remainders depend on it.'
    )
    blocks: int = Field(description='Blocks in the directory.')


def vocabulary_sha256(tokenizer: PreTrainedTokenizerBase) -> str:
    """SHA-256 of the tokenizer's tokens in the order of their ids, which `TokenBlocksInfo.vocab_sha256` records."""
    tokens = sorted(tokenizer.get_vocab().items(), key=lambda item: item[1])
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def token_id_type(vocab_size: int) -> str:
    """The smallest unsigned integer type of Arrow that holds the ids of `vocab_size` tokens."""
    return next(f'uint{bits}' for bits in (8, 16, 32) if vocab_size <= 2**bits)


def save_token_blocks(blocks: Dataset, info: TokenBlocksInfo, output_dir: Path) -> None:
    """Write `blocks` (`input_ids` alone, as `tokenize_into_blocks` cuts them) to `output_dir` with
    `Dataset.save_to_disk`, each id as `token_id_type(info.vocab_size)`, then `info` as `TOKEN_BLOCKS_INFO`.

    The cast to the small type is cached next to the Arrow files of `blocks`; `output_dir` gets the result only.
    """
    features = Features({'input_ids': List(Value(token_id_type(info.vocab_size)), length=info.block_size)})
    blocks.cast(features).save_to_disk(output_dir)
    for name in _data_file_names(output_dir):
        _rewrite_in_large_batches(output_dir / name, keep_old=False)
    incomplete = output_dir / f'{TOKEN_BLOCKS_INFO}.incomplete'
    incomplete.write_text(info.model_dump_json(indent=2, exclude_defaults=True) + '\n')
    incomplete.rename(output_dir / TOKEN_BLOCKS_INFO)


BATCH_ROWS = 100_000
"""Rows per record batch of a token block directory's Arrow files. `save_to_disk` writes batches of 1,000 rows, and
opening a directory reads every batch's header: on a network volume with nothing cached, 2.55 s for a directory of
1,392 batches (1.39M blocks of 512 in three files) and 0.05 s for 15."""


def _data_file_names(directory: Path) -> list[str]:
    return [entry['filename'] for entry in json.loads((directory / 'state.json').read_text())['_data_files']]


def _rewrite_in_large_batches(path: Path, keep_old: bool) -> bool:
    """Write the Arrow data file `path` again in record batches of `BATCH_ROWS` rows, under another name and renamed
    into place; the rows do not change. With `keep_old`, the old file stays as `<name>.uncompacted`, a hard link made
    before the rename: a run on another node that has it mapped keeps reading it (over NFS, a file renamed over is
    gone for every client).

    Returns:
        Whether the file was written again (not when its batches are already as large as they can be).
    """
    with pa.memory_map(str(path)) as source:
        table = pa.ipc.open_stream(source).read_all()
    if len(table.to_batches()) <= max(1, -(-table.num_rows // BATCH_ROWS)):
        return False
    if keep_old:
        old = path.with_name(f'{path.name}.uncompacted')
        if not old.exists():
            os.link(path, old)  # before writing, so that a filesystem without hard links fails at once
        elif not os.path.samefile(path, old):
            raise ValueError(f'{old} exists and is not {path}: delete it once no run reads it, then compact again')
    partial = path.with_name(f'{path.name}.{os.getpid()}.partial')
    try:
        with pa.OSFile(str(partial), 'wb') as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            for start in range(0, table.num_rows, BATCH_ROWS):
                # One batch in memory at a time, not a copy of the whole file.
                writer.write_table(table.slice(start, BATCH_ROWS).combine_chunks())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return True


def compact_token_blocks(directory: str) -> list[str]:
    """Write the Arrow files of a token block directory of an earlier version again in record batches of
    `BATCH_ROWS` rows, so that it opens fast; the rows do not change. A valid `TOKEN_BLOCKS_VERIFIED` is written again
    after each file with the new file's size and time (a run starting meanwhile is not stopped); without one, the
    directory is verified at the end (`verify_token_blocks`).

    Returns:
        The old files kept beside the new ones (`<name>.uncompacted`), to delete once no run reads them.
    """
    root = Path(directory)
    record = _valid_record(directory)
    kept = []
    for name in _data_file_names(root):
        if _rewrite_in_large_batches(root / name, keep_old=True):
            kept.append(str(root / f'{name}.uncompacted'))
            if record is not None:
                stat = (root / name).stat()
                files = record.files | {name: (stat.st_size, stat.st_mtime_ns)}
                record = VerifiedTokenBlocks(largest_id=record.largest_id, files=files)
                _write_record(directory, record)
    if record is None:
        verify_token_blocks(directory)
    return kept


def _token_block_parts(
    directories: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    add_special_tokens: bool,
    append_eos_token: bool,
    join: bool,
) -> list[Dataset]:
    """The blocks of each token block directory, memory-mapped, after the checks of `read_token_blocks` (with `join`,
    of `read_joined_token_blocks`)."""
    expected = {
        'vocab_size': len(tokenizer),
        'vocab_sha256': vocabulary_sha256(tokenizer),
        'add_special_tokens': add_special_tokens,
        'append_eos_token': append_eos_token,
    }
    parts = []
    for directory in directories:
        info_file = Path(directory) / TOKEN_BLOCKS_INFO
        if not info_file.is_file():
            raise FileNotFoundError(
                f'{directory} has no {TOKEN_BLOCKS_INFO}: not a token block directory written to the end'
            )
        info = TokenBlocksInfo.model_validate_json(info_file.read_text())
        if join and block_size % info.block_size:
            raise ValueError(
                f'{directory} holds blocks of {info.block_size} tokens, so cannot be joined into blocks of '
                f'{block_size}: block_size must be a multiple of {info.block_size}'
            )
        wrong = [
            f'{name} {getattr(info, name)!r} where the run has {value!r}'
            for name, value in (expected if join else expected | {'block_size': block_size}).items()
            if getattr(info, name) != value
        ]
        if wrong:
            hint = ''
            if not join and info.block_size != block_size and block_size % info.block_size == 0:
                hint = f'; join_token_blocks true reads {block_size // info.block_size} of its blocks as one'
            raise ValueError(f'{directory} was made for another run: {"; ".join(wrong)}{hint}')
        part = load_from_disk(directory)
        if len(part) != info.blocks:
            raise ValueError(f'{directory} holds {len(part)} blocks, but its {TOKEN_BLOCKS_INFO} says {info.blocks}')
        parts.append(part)
    return parts


TOKEN_BLOCKS_VERIFIED = 'token_blocks_verified.json'
"""The file of a token block directory, written by `verify_token_blocks`, that holds its `VerifiedTokenBlocks`."""


class VerifiedTokenBlocks(BaseModel):
    """The largest id in all the blocks of a token block directory, found by reading every one of them, and the size
    and modification time (ns) of each of its Arrow files then. A reader takes the largest id from here instead of
    reading the blocks again, as long as the files are unchanged."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    largest_id: int = Field(description='The largest token id in the blocks.')
    files: dict[str, tuple[int, int]] = Field(description='Each Arrow file: its size and modification time in ns.')


def _arrow_files(directory: str) -> dict[str, tuple[int, int]]:
    """The size and modification time of each data file `state.json` names (not the cache files `datasets` may add)."""
    stats = {name: (Path(directory) / name).stat() for name in sorted(_data_file_names(Path(directory)))}
    return {name: (stat.st_size, stat.st_mtime_ns) for name, stat in stats.items()}


def _verify_again(directory: str) -> str:
    code = f'from staticlm.data import verify_token_blocks; verify_token_blocks({json.dumps(directory)})'
    return f'read all its blocks again with python -c {shlex.quote(code)}, or write the directory again'


def _largest_id(blocks: Dataset) -> int:
    return int(pc.max(pc.list_flatten(blocks.with_format('arrow')['input_ids'])).as_py() or 0)


def verify_token_blocks(directory: str) -> VerifiedTokenBlocks:
    """Read every block of the token block directory once and write its largest id with the state of its files to
    `TOKEN_BLOCKS_VERIFIED`, so that a run reading it later does not read all its blocks again at start.

    Raises:
        RuntimeError: The files changed while they were read.
    """
    files = _arrow_files(directory)
    record = VerifiedTokenBlocks(largest_id=_largest_id(load_from_disk(directory)), files=files)
    if _arrow_files(directory) != files:
        raise RuntimeError(f'the files of {directory} changed while they were read')
    _write_record(directory, record)
    return record


def _write_record(directory: str, record: VerifiedTokenBlocks) -> None:
    partial = Path(directory) / f'{TOKEN_BLOCKS_VERIFIED}.{os.getpid()}.partial'
    partial.write_text(record.model_dump_json(indent=2) + '\n')
    partial.replace(Path(directory) / TOKEN_BLOCKS_VERIFIED)


def _valid_record(directory: str) -> VerifiedTokenBlocks | None:
    """The directory's `TOKEN_BLOCKS_VERIFIED` if it has one that matches its files, else None."""
    record_file = Path(directory) / TOKEN_BLOCKS_VERIFIED
    if not record_file.is_file():
        return None
    try:
        record = VerifiedTokenBlocks.model_validate_json(record_file.read_text())
    except (ValidationError, UnicodeDecodeError):
        return None
    return record if record.files == _arrow_files(directory) else None


def _check_ids(
    directories: Sequence[str], parts: Sequence[Dataset], rows: Sequence[int], tokenizer: PreTrainedTokenizerBase
) -> None:
    """Raise if the first `rows` blocks of a directory hold an id outside the vocabulary: from its
    `TOKEN_BLOCKS_VERIFIED`, or by reading them where it has none.

    Raises:
        ValueError: An id is outside the vocabulary, a directory's files changed since it was verified, or its
            record cannot be read.
    """
    for directory, part, used in zip(directories, parts, rows, strict=True):
        if not used:
            continue
        record_file = Path(directory) / TOKEN_BLOCKS_VERIFIED
        if record_file.is_file():
            try:
                record = VerifiedTokenBlocks.model_validate_json(record_file.read_text())
            except ValidationError as error:
                raise ValueError(f'{record_file} cannot be read ({error}): {_verify_again(directory)}') from error
            if record.files != _arrow_files(directory):
                # A copy that keeps modification times (cp -a, rsync -a) keeps the record valid; one that does not,
                # or a file written again, ends here.
                raise ValueError(
                    f'the data files of {directory} differ in size or modification time from its '
                    f'{TOKEN_BLOCKS_VERIFIED}: {_verify_again(directory)}'
                )
            largest = record.largest_id
        else:
            selected = first_blocks(part, used)
            assert isinstance(selected, Dataset)
            largest = _largest_id(selected)
        if largest >= len(tokenizer):
            raise ValueError(
                f'the token blocks of {directory} hold id {largest}, outside the vocabulary of {len(tokenizer)} tokens'
            )


def read_token_blocks(
    directories: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    add_special_tokens: bool,
    count: int | None,
    *,
    append_eos_token: bool = False,
) -> Dataset:
    """The first `count` blocks (`first_blocks`) of the token block directories, concatenated in the order given and
    memory-mapped. The ids keep their small type on disk and are Python ints in the rows, as the text's blocks are.

    Raises:
        FileNotFoundError: A directory has no `TOKEN_BLOCKS_INFO`: it was not written by `save_token_blocks`, or
            not to the end.
        ValueError: A directory was made with another vocabulary, block size, `add_special_tokens` or
            `append_eos_token`, or holds another number of blocks than its info says, or a block read holds an id
            outside the vocabulary.
    """
    parts = _token_block_parts(directories, tokenizer, block_size, add_special_tokens, append_eos_token, join=False)
    blocks = first_blocks(concatenate_datasets(parts), count)
    assert isinstance(blocks, Dataset)
    starts = np.cumsum([0, *(len(part) for part in parts)])
    _check_ids(directories, parts, np.clip(len(blocks) - starts[:-1], 0, np.diff(starts)).tolist(), tokenizer)
    return blocks


class JoinedBlocks(TorchDataset[dict[str, list[int]]]):
    """Blocks of `per` consecutive stored blocks each, read from `stored` (the blocks of one or more token block
    directories, concatenated) when asked for, without a copy of the data.

    No block spans two directories: a directory of `n` stored blocks gives the first `n // per` blocks, and its last
    `n % per` stored blocks are not read. Pickled for a dataloader worker, it carries the memory-mapped `stored` and
    one number per directory.
    """

    def __init__(self, stored: Dataset, sizes: Sequence[int], per: int, count: int | None = None) -> None:
        self.stored, self.per = stored, per
        # The row of `stored` that holds each directory's first block, and the joined blocks of each directory and
        # the ones before it.
        self.firsts = np.cumsum([0, *sizes[:-1]])
        ends = np.cumsum(np.asarray(sizes) // per)
        self.ends = ends if count is None else np.minimum(ends, count)

    def __len__(self) -> int:
        return int(self.ends[-1]) if len(self.ends) else 0

    def first_row(self, index: int) -> int:
        """The row of `stored` that holds the first stored block of block `index`."""
        directory = int(np.searchsorted(self.ends, index, side='right'))
        before = int(self.ends[directory - 1]) if directory else 0
        return int(self.firsts[directory]) + (index - before) * self.per

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        if not -len(self) <= index < len(self):
            raise IndexError(f'block {index} of {len(self)}')
        start = self.first_row(index % len(self))
        return {
            'input_ids': [token for block in self.stored[start : start + self.per]['input_ids'] for token in block]
        }

    def __iter__(self) -> Iterator[dict[str, list[int]]]:
        return (self[index] for index in range(len(self)))


def read_joined_token_blocks(
    directories: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    add_special_tokens: bool,
    count: int | None,
    *,
    append_eos_token: bool = False,
) -> JoinedBlocks:
    """The first `count` blocks of `block_size` tokens that joining consecutive blocks of the token block directories
    gives (`JoinedBlocks`), read in the order given.

    Raises:
        FileNotFoundError: As `read_token_blocks`.
        ValueError: As `read_token_blocks`, or the directories hold blocks of a size that `block_size` is not a
            multiple of, or of different sizes.
    """
    parts = _token_block_parts(directories, tokenizer, block_size, add_special_tokens, append_eos_token, join=True)
    sizes = {part.features['input_ids'].length for part in parts}
    if len(sizes) > 1:
        raise ValueError(f'the token block directories hold blocks of different sizes {sorted(sizes)}; join one size')
    stored = concatenate_datasets(parts)
    blocks = JoinedBlocks(stored, [len(part) for part in parts], block_size // sizes.pop(), count)
    # Only the stored blocks that joined blocks read, directory by directory.
    _check_ids(directories, parts, (np.diff(blocks.ends, prepend=0) * blocks.per).tolist(), tokenizer)
    return blocks


def load_blocks(
    args: DataArguments,
    split: Split,
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    count: int | None,
) -> TextDataset | JoinedBlocks:
    """The first `count` blocks of `split`: read from its token block directories (`read_token_blocks`, or with
    `join_token_blocks` `read_joined_token_blocks`) when `args` name any, else tokenized and cut from the text
    (`tokenize_into_blocks`).

    Raises:
        ValueError: `args` name token block directories, but none for `split`.
    """
    directories = args.token_block_dirs()
    if not directories:
        return first_blocks(tokenize_into_blocks(load_raw_dataset(args, split), tokenizer, block_size, args), count)
    if split not in directories:
        raise ValueError(f'the run reads token blocks, so needs {split}_blocks for its {split} blocks')
    read = read_joined_token_blocks if args.join_token_blocks else read_token_blocks
    return read(
        directories[split],
        tokenizer,
        block_size,
        args.add_special_tokens,
        count,
        append_eos_token=args.append_eos_token,
    )
