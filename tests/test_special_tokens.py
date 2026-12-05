import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from datasets import Dataset
from transformers import AutoTokenizer

from staticlm.cli.arguments import TokenizeArguments
from staticlm.cli.tokenize import tokenize
from staticlm.data import (
    TOKEN_BLOCKS_INFO,
    DataArguments,
    load_raw_dataset,
    read_token_blocks,
    tokenize_into_blocks,
)
from staticlm.sources import Source, SourceStream, tokenize_rows
from staticlm.special_tokens import TextBoundaryTokens, appended_eos_token, text_boundary_tokens
from tests import tokenizer_families
from tests.text_data import write_text

BOUNDARIES = {
    'bert': (2, 3),
    'gpt2': (None, None),
    'llama': (1, None),
    'llama_eos': (1, 2),
    't5': (None, 2),
    'none': (None, None),
}


@pytest.mark.parametrize('family', tokenizer_families.FAMILIES)
def test_the_start_and_end_are_what_the_template_puts_around_a_text(tmp_path: Path, family: str) -> None:
    tokenizer = tokenizer_families.save(family, tmp_path)

    assert text_boundary_tokens(tokenizer) == TextBoundaryTokens(*BOUNDARIES[family])


def test_a_template_of_two_tokens_on_a_side_is_refused() -> None:
    with pytest.raises(ValueError, match=r'puts \[1, 2\] before and \[\] after a text'):
        text_boundary_tokens(tokenizer_families.two_token_prefix())


@pytest.mark.parametrize(
    ('family', 'add_special_tokens', 'error'),
    [
        ('gpt2', True, None),
        ('llama', True, None),
        ('gpt2', False, None),
        ('t5', False, None),
        ('bert', True, 'which the tokenizer BertTokenizer lacks'),
        ('none', False, 'lacks'),
        ('t5', True, 'already ends every text with id 2'),
        ('llama_eos', True, 'already ends every text with id 2'),
    ],
)
def test_append_eos_token_needs_an_eos_that_no_template_appends(
    tmp_path: Path, family: str, add_special_tokens: bool, error: str | None
) -> None:
    tokenizer = tokenizer_families.save(family, tmp_path)
    if error is None:
        assert appended_eos_token(tokenizer, add_special_tokens) == tokenizer.eos_token_id
    else:
        with pytest.raises(ValueError, match=error):
            appended_eos_token(tokenizer, add_special_tokens)


@pytest.mark.parametrize('family', ['gpt2', 'llama'])
def test_append_eos_token_ends_every_text_with_the_eos(tmp_path: Path, family: str) -> None:
    tokenizer = tokenizer_families.save(family, tmp_path / 'tokenizer')
    text = write_text(tmp_path / 'text.txt', [[5, 6], [7]])
    args = DataArguments(validation_file=str(text), append_eos_token=True)

    ids = tokenize_into_blocks(load_raw_dataset(args, 'validation'), tokenizer, 1, args)['input_ids']

    start = [] if family == 'gpt2' else [tokenizer.bos_token_id]
    eos = tokenizer.eos_token_id
    expected = [*start, *tokenizer_families.word_ids(tokenizer, [0, 1]), eos]
    expected += [*start, *tokenizer_families.word_ids(tokenizer, [2]), eos]
    assert [row[0] for row in ids] == expected


def test_a_unit_of_a_source_appends_the_eos_as_the_text_path_does(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('gpt2', tmp_path / 'tokenizer')
    rows = [' '.join(f'w{i}' for i in range(n % 7 + 1)) for n in range(30)]
    path = tmp_path / 'part.parquet'
    Dataset.from_dict({'text': rows}).to_parquet(path)
    args = DataArguments(append_eos_token=True)

    expected = tokenize_into_blocks(Dataset.from_dict({'text': rows}), tokenizer, 4, args)['input_ids']
    np.testing.assert_array_equal(tokenize_rows(str(path), 0, tokenizer, 4, True, 30, append_eos_token=True), expected)


def test_the_record_of_a_stream_names_append_eos_token_only_when_it_is_set(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('gpt2', tmp_path / 'tokenizer')
    path = tmp_path / 'part.parquet'
    Dataset.from_dict({'text': ['w1 w2']}).to_parquet(path)
    source = [Source('a', (str(path),))]

    assert 'append_eos_token' not in SourceStream(source, tokenizer, 4, True, seed=0).record()
    assert SourceStream(source, tokenizer, 4, True, seed=0, append_eos_token=True).record()['append_eos_token']


def _tokenize(tmp_path: Path, name: str, **fields: Any) -> Path:
    output_dir = tmp_path / name
    tokenize(
        TokenizeArguments(
            text_file=str(write_text(tmp_path / 'text.txt', [[5, 6, 7]] * 20)),
            static_model_name_or_path=str(tmp_path / 'tokenizer'),
            output_dir=str(output_dir),
            cache_dir=str(tmp_path / 'cache' / name),
            block_size=4,
            **fields,
        )
    )
    return output_dir


def test_a_directory_without_append_eos_token_holds_the_file_of_earlier_versions(tmp_path: Path) -> None:
    tokenizer_families.save('bert', tmp_path / 'tokenizer')

    info = json.loads((_tokenize(tmp_path, 'blocks') / TOKEN_BLOCKS_INFO).read_text())

    # The fields, in order, that the versions before append_eos_token write and accept (extra='forbid').
    assert list(info) == [
        'text_file',
        'tokenizer',
        'tokenizer_revision',
        'vocab_size',
        'vocab_sha256',
        'block_size',
        'add_special_tokens',
        'keep_linebreaks',
        'preprocessing_num_workers',
        'blocks',
    ]


def test_a_directory_records_append_eos_token_and_is_read_only_with_it(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('gpt2', tmp_path / 'tokenizer')

    directory = _tokenize(tmp_path, 'blocks', append_eos_token=True)

    assert json.loads((directory / TOKEN_BLOCKS_INFO).read_text())['append_eos_token'] is True
    blocks = read_token_blocks([str(directory)], tokenizer, 4, True, None, append_eos_token=True)
    assert blocks['input_ids'][0] == [*tokenizer_families.word_ids(tokenizer, [0, 1, 2]), tokenizer.eos_token_id]
    with pytest.raises(ValueError, match='append_eos_token True where the run has False'):
        read_token_blocks([str(directory)], tokenizer, 4, True, None)


def test_the_offered_add_eos_token_survives_saving(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('gpt2', tmp_path / 'before')
    tokenizer.add_eos_token = True
    tokenizer.save_pretrained(tmp_path / 'after')

    assert text_boundary_tokens(AutoTokenizer.from_pretrained(tmp_path / 'after')) == (None, tokenizer.eos_token_id)
