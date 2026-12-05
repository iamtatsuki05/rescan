"""`staticlm tokenize`: cut a text file into blocks once and store them compactly, for `train_blocks` and
`validation_blocks` of `staticlm train` and `staticlm eval`."""

import logging
from pathlib import Path

from datasets import Dataset
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

from staticlm.cli.arguments import TokenizeArguments
from staticlm.data import (
    DataArguments,
    TokenBlocksInfo,
    load_raw_dataset,
    save_token_blocks,
    token_id_type,
    tokenize_into_blocks,
    verify_token_blocks,
    vocabulary_sha256,
)

logger = logging.getLogger(__name__)


def _local_file(text_file: str, cache_dir: str) -> str:
    """`text_file`, or for an `hf://` path its copy downloaded under `cache_dir`, so that the Hub cache stays as it
    is (`datasets` would download it there). A copy downloaded to the end is reused."""
    if not text_file.startswith('hf://'):
        return text_file
    local = Path(cache_dir) / 'hub' / text_file.removeprefix('hf://')
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        incomplete = local.with_name(f'{local.name}.incomplete')
        HfFileSystem().get_file(text_file, str(incomplete))
        incomplete.rename(local)
    return str(local)


def tokenize(args: TokenizeArguments) -> TokenBlocksInfo:
    """Cut the whole of `args.text_file` into blocks, as `staticlm train` cuts a `validation_file` (or a
    `train_file` next to one) with the same settings, and write them to `args.output_dir` (`save_token_blocks`).

    Every intermediate file, the tokenizer's download included, goes to `args.cache_dir`.

    Returns:
        What `output_dir` holds, as written to its `TOKEN_BLOCKS_INFO`.
    """
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f'{output_dir} is not empty; staticlm tokenize writes a new token block directory')
    tokenizer = AutoTokenizer.from_pretrained(
        args.static_model_name_or_path, revision=args.static_model_revision, cache_dir=Path(args.cache_dir) / 'hub'
    )
    # A validation_file is read whole, as staticlm train reads a train_file when a validation_file is named.
    data_args = DataArguments(
        validation_file=_local_file(args.text_file, args.cache_dir),
        keep_linebreaks=args.keep_linebreaks,
        add_special_tokens=args.add_special_tokens,
        append_eos_token=args.append_eos_token,
        block_size=args.block_size,
        preprocessing_num_workers=args.preprocessing_num_workers,
    )
    raw = load_raw_dataset(data_args, 'validation', cache_dir=args.cache_dir)
    blocks = tokenize_into_blocks(raw, tokenizer, args.block_size, data_args)
    assert isinstance(blocks, Dataset)  # not streamed
    info = TokenBlocksInfo(
        text_file=args.text_file,
        tokenizer=args.static_model_name_or_path,
        tokenizer_revision=args.static_model_revision,
        vocab_size=len(tokenizer),
        vocab_sha256=vocabulary_sha256(tokenizer),
        block_size=args.block_size,
        add_special_tokens=args.add_special_tokens,
        append_eos_token=args.append_eos_token,
        keep_linebreaks=args.keep_linebreaks,
        preprocessing_num_workers=args.preprocessing_num_workers,
        blocks=len(blocks),
    )
    save_token_blocks(blocks, info, output_dir)
    # A run that reads the directory then takes its largest id from the record instead of reading every block.
    verify_token_blocks(str(output_dir))
    logger.info(
        f'wrote {info.blocks} blocks of {info.block_size} tokens as {token_id_type(info.vocab_size)} to {output_dir}'
    )
    return info
