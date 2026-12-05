import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from transformers import BertTokenizer

from staticlm import sources
from staticlm.cli.arguments import TokenizeArguments
from staticlm.cli.tokenize import tokenize
from staticlm.data import DataArguments, tokenize_into_blocks
from staticlm.sources import (
    RECORD,
    Source,
    SourceStream,
    blocks_by_source,
    build_sources,
    mixture_pattern,
    parse_source,
    tokenize_rows,
)
from tests.text_data import FIRST_WORD_ID, save_tokenizer, write_text

V = 40
BLOCK = 8
ROWS = 12
"""Texts per row group."""


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertTokenizer:
    return save_tokenizer(tmp_path / 'tokenizer', V)


@pytest.fixture(autouse=True)
def small_units(monkeypatch: pytest.MonkeyPatch) -> None:
    """Units of 10 rows and windows of 3 units, so that a few small files hold many of both."""
    monkeypatch.setattr(sources, 'UNIT_ROWS', 10)
    monkeypatch.setattr(sources, 'WINDOW_UNITS', 3)


def _texts(rng: np.random.Generator, count: int, low: int, high: int) -> list[str]:
    return [
        ' '.join(f'w{i - FIRST_WORD_ID}' for i in rng.integers(low, high, rng.integers(1, 12))) for _ in range(count)
    ]


def _parquet(path: Path, texts: list[str]) -> str:
    pq.write_table(pa.table({'text': texts}), path, row_group_size=ROWS)
    return str(path)


def _files(tmp_path: Path, count: int, seed: int = 0, low: int = FIRST_WORD_ID, high: int = V) -> list[str]:
    rng = np.random.default_rng(seed)
    (tmp_path / f'text{seed}').mkdir()
    # 25 to 64 texts a file, so that files end inside units of 10 rows and inside windows.
    return [
        _parquet(tmp_path / f'text{seed}' / f'{n:03d}.parquet', _texts(rng, int(rng.integers(25, 65)), low, high))
        for n in range(count)
    ]


def _stream(tokenizer: BertTokenizer, source_list: list[Source], **kwargs: Any) -> SourceStream:
    settings: dict[str, Any] = {'seed': 0, 'workers': 1, 'window_units': sources.WINDOW_UNITS} | kwargs
    return SourceStream(source_list, tokenizer, BLOCK, True, **settings)


def _blocks(stream: SourceStream, start: int = 0) -> np.ndarray:
    stream.start_block = start
    rows = [row['input_ids'] for row in stream]
    return np.stack(rows) if rows else np.empty((0, BLOCK), np.int64)


def _in_order(tokenizer: BertTokenizer, files: list[str]) -> np.ndarray:
    """The blocks of the files' units in file order, before any shuffling."""
    parts = []
    for path in files:
        units = -(-pq.ParquetFile(path).metadata.num_rows // sources.UNIT_ROWS)
        parts += [tokenize_rows(path, unit, tokenizer, BLOCK, True, sources.UNIT_ROWS) for unit in range(units)]
    return np.concatenate(parts).astype(np.int64)


def _multiset(blocks: np.ndarray) -> Counter[bytes]:
    return Counter(block.tobytes() for block in blocks)


def test_parse_source() -> None:
    assert parse_source('web=a.parquet, b/*.parquet') == ('web', ['a.parquet', 'b/*.parquet'])
    for bad in ('a.parquet', '=a.parquet', 'web=', 'web=a,,b', 'we b=a'):
        with pytest.raises(ValueError):
            parse_source(bad)


def test_build_sources_expands_globs_in_order(tmp_path: Path) -> None:
    files = _files(tmp_path, 3)
    built = build_sources([f'web={files[2]},{tmp_path}/text0/00[01].parquet'], [2])
    assert built == [Source('web', (files[2], files[0], files[1]), 2)]
    with pytest.raises(FileNotFoundError):
        build_sources([f'web={tmp_path}/none*.parquet'])
    with pytest.raises(ValueError, match='differ'):
        build_sources([f'a={files[0]}', f'a={files[1]}'])


def test_a_unit_is_cut_as_tokenize_into_blocks_cuts_a_batch(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    texts = _texts(np.random.default_rng(1), 25, FIRST_WORD_ID, V)
    texts[3] = '   '
    path = _parquet(tmp_path / 'one.parquet', texts)  # row groups of 12: a unit of 10 rows spans two
    for unit in range(3):
        rows = texts[unit * 10 : (unit + 1) * 10]
        expected = tokenize_into_blocks(Dataset.from_dict({'text': rows}), tokenizer, BLOCK, DataArguments())
        np.testing.assert_array_equal(tokenize_rows(path, unit, tokenizer, BLOCK, True, 10), expected['input_ids'])


def test_a_budget_reads_the_blocks_staticlm_tokenize_stores(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, 'UNIT_ROWS', 1000)  # the batch of datasets.map
    rng = np.random.default_rng(3)
    files = [_parquet(tmp_path / f'{n}.parquet', _texts(rng, 2500, FIRST_WORD_ID, V)) for n in range(2)]
    stored = []
    for n, path in enumerate(files):
        tokenize(
            TokenizeArguments(
                text_file=path,
                static_model_name_or_path=str(tmp_path / 'tokenizer'),
                output_dir=str(tmp_path / f'stored{n}'),
                cache_dir=str(tmp_path / f'cache{n}'),
                block_size=BLOCK,
            )
        )
        stored.append(np.array(load_from_disk(str(tmp_path / f'stored{n}'))['input_ids'], dtype=np.int64))
    stored_order = np.concatenate(stored)
    in_order = _in_order(tokenizer, files)
    np.testing.assert_array_equal(in_order, stored_order)
    # Every document is [CLS] ... [SEP], as in the stored blocks: within a unit, each [CLS] but the first follows
    # a [SEP] (a unit's tokens after its last full block are dropped).
    documents = 0
    for path in files:
        for unit in range(3):
            ids = tokenize_rows(path, unit, tokenizer, BLOCK, True, 1000).ravel()
            starts = np.flatnonzero(ids == tokenizer.cls_token_id)
            assert starts[0] == 0 and (ids[starts[1:] - 1] == tokenizer.sep_token_id).all()
            documents += len(starts)
    assert documents > 4900
    for budget in (1000, len(stored[0]) + 77):
        streamed = _blocks(_stream(tokenizer, [Source('web', tuple(files))], total_blocks=budget))
        assert _multiset(streamed) == _multiset(stored_order[:budget])


def test_mixture_pattern_and_counts() -> None:
    pattern = mixture_pattern([3, 1])
    assert sorted(pattern) == [0, 0, 0, 1] and pattern[0] == 0
    for position in range(30):
        counts = Counter(pattern[i % 4] for i in range(position))
        assert blocks_by_source(pattern, 2, position) == [counts[0], counts[1]]
    with pytest.raises(ValueError):
        mixture_pattern([1, 0])


def test_stream_reads_every_block_once_in_an_order_fixed_by_the_seed(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    files = _files(tmp_path, 6)
    in_order = _in_order(tokenizer, files)
    stream = _stream(tokenizer, [Source('web', tuple(files))], total_blocks=len(in_order))
    first = _blocks(stream)
    assert _multiset(first) == _multiset(in_order) and not np.array_equal(first, in_order)
    np.testing.assert_array_equal(first, _blocks(stream))  # the same order again
    other = _blocks(_stream(tokenizer, [Source('web', tuple(files))], seed=1, total_blocks=len(in_order)))
    assert not np.array_equal(first, other) and _multiset(first) == _multiset(other)


@pytest.mark.parametrize('recorded', [True, False])
def test_stream_resumes_at_any_block(tmp_path: Path, tokenizer: BertTokenizer, recorded: bool) -> None:
    files = _files(tmp_path, 5)
    record = tmp_path / 'record' if recorded else None
    stream = _stream(tokenizer, [Source('web', tuple(files))], total_blocks=150, record_dir=record)
    full = _blocks(stream)
    assert len(full) == 150
    for start in (0, 1, 37, 100, 149, 150):
        np.testing.assert_array_equal(_blocks(stream, start), full[start:])
    # A larger budget reads every block of a smaller one.
    larger = _blocks(_stream(tokenizer, [Source('web', tuple(files))], total_blocks=200))
    assert not _multiset(full) - _multiset(larger)


def test_resume_skips_recorded_windows_without_reading_them(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    files = _files(tmp_path, 6)
    stream = _stream(tokenizer, [Source('web', tuple(files))], total_blocks=200, record_dir=tmp_path / 'record')
    full = _blocks(stream)
    for path in files[:3]:
        Path(path).write_bytes(b'')  # what was read before the resume point need not be readable
    np.testing.assert_array_equal(_blocks(stream, 190), full[190:])


def test_record_lines_cut_short_are_ignored(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    files = _files(tmp_path, 3)
    record = tmp_path / 'record'
    stream = _stream(tokenizer, [Source('web', tuple(files))], total_blocks=40, record_dir=record)
    full = _blocks(stream)
    with (record / 'web.units.tsv').open('a') as out:
        out.write('0\t99\t1')  # a kill in the middle of a line
    np.testing.assert_array_equal(_blocks(stream, 20), full[20:])


def test_a_resume_on_other_sources_is_refused(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    files = _files(tmp_path, 3)
    record = tmp_path / 'record'
    _blocks(_stream(tokenizer, [Source('web', tuple(files))], total_blocks=10, record_dir=record))
    assert json.loads((record / RECORD).read_text())['sources'] == [{'name': 'web', 'files': files, 'weight': 1}]
    with pytest.raises(ValueError, match='records other'):
        _blocks(_stream(tokenizer, [Source('web', tuple(files[:2]))], total_blocks=10, record_dir=record))


def test_exhausted_source(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    files = _files(tmp_path, 2)
    epoch = len(_in_order(tokenizer, files))
    with pytest.raises(ValueError, match='no blocks left'):
        _blocks(_stream(tokenizer, [Source('web', tuple(files))], total_blocks=epoch + 1))
    twice = _blocks(_stream(tokenizer, [Source('web', tuple(files))], total_blocks=2 * epoch, on_exhausted='repeat'))
    first, second = twice[:epoch], twice[epoch:]
    assert not np.array_equal(first, second) and _multiset(first) == _multiset(second)


@pytest.mark.parametrize('recorded', [True, False])
def test_resume_in_a_later_epoch(tmp_path: Path, tokenizer: BertTokenizer, recorded: bool) -> None:
    files = _files(tmp_path, 2)
    epoch = len(_in_order(tokenizer, files))
    stream = _stream(
        tokenizer,
        [Source('web', tuple(files))],
        total_blocks=3 * epoch - 7,
        on_exhausted='repeat',
        record_dir=tmp_path / 'record' if recorded else None,
    )
    full = _blocks(stream)
    assert len(full) == 3 * epoch - 7
    for start in (epoch - 1, epoch, epoch + 5, 2 * epoch + 3):
        np.testing.assert_array_equal(_blocks(stream, start), full[start:])


def test_stopping_early_ends_the_stream_at_once(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    stream = _stream(tokenizer, [Source('web', tuple(_files(tmp_path, 6)))], on_exhausted='repeat')
    iterator = stream.__iter__()
    next(iterator)
    start = time.monotonic()
    iterator.close()  # as the Trainer leaves the loop at max_steps
    assert time.monotonic() - start < 10


def test_stopping_does_not_wait_for_a_download_in_an_outage(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first file holds more than a chunk of blocks, so that the first rows arrive before the second is needed.
    local = _parquet(tmp_path / 'big.parquet', _texts(np.random.default_rng(5), 600, FIRST_WORD_ID, V))
    memory = fsspec.filesystem('memory')
    good, down = 'memory://outage-test/0.parquet', 'memory://outage-test/1.parquet'
    memory.pipe(good, Path(local).read_bytes())
    memory.pipe(down, Path(local).read_bytes())
    original = type(memory).get_file

    def failing(self: Any, path: str, *args: Any, **kwargs: Any) -> Any:
        if path.endswith('1.parquet'):
            raise ConnectionError('host unreachable')
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(type(memory), 'get_file', failing)
    stream = _stream(tokenizer, [Source('web', (good, down))], cache_dir=tmp_path / 'cache')
    iterator = stream.__iter__()
    next(iterator)
    start = time.monotonic()
    iterator.close()
    assert time.monotonic() - start < 10


def _block_dir(tmp_path: Path, low: int, high: int) -> str:
    rng = np.random.default_rng(7)
    text = write_text(tmp_path / 'b.txt', [rng.integers(low, high, rng.integers(1, 12)).tolist() for _ in range(900)])
    output = tmp_path / 'blocks'
    tokenize(
        TokenizeArguments(
            text_file=str(text),
            static_model_name_or_path=str(tmp_path / 'tokenizer'),
            output_dir=str(output),
            cache_dir=str(tmp_path / 'cache'),
            block_size=BLOCK,
        )
    )
    return str(output)


def test_mixture_of_text_and_token_blocks(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, 'UNIT_BLOCKS', 50)
    words = FIRST_WORD_ID + (V - FIRST_WORD_ID) // 2  # the text has the low words, the blocks the high ones
    text = Source('web', tuple(_files(tmp_path, 6, low=FIRST_WORD_ID, high=words)), 3)
    stored = Source('books', (_block_dir(tmp_path, words, V),), 1)
    stream = _stream(tokenizer, [text, stored], total_blocks=300, record_dir=tmp_path / 'record')
    full = _blocks(stream)
    is_text = [bool(((row >= FIRST_WORD_ID) & (row < words)).any()) for row in full]
    assert is_text == [index == 0 for index in mixture_pattern([3, 1])] * 75
    assert stream.blocks_by_source(300) == {'web': 225, 'books': 75}
    np.testing.assert_array_equal(_blocks(stream, 123), full[123:])


def test_remote_files_are_downloaded_with_retries(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    local = _files(tmp_path, 2)
    memory = fsspec.filesystem('memory')
    remote = []
    for path in local:
        url = f'memory://sources-test/{Path(path).name}'
        memory.pipe(url, Path(path).read_bytes())
        remote.append(url)
    failures = {'left': 2}
    original = type(memory).get_file

    def flaky(self: Any, *args: Any, **kwargs: Any) -> Any:
        if failures['left']:
            failures['left'] -= 1
            raise ConnectionError('reset by peer')
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(memory), 'get_file', flaky)
    monkeypatch.setattr(sources.time, 'sleep', lambda seconds: None)
    cache = tmp_path / 'cache'
    with caplog.at_level(logging.WARNING, logger='staticlm.sources'):
        got = _blocks(_stream(tokenizer, [Source('web', tuple(remote))], total_blocks=30, cache_dir=cache))
    np.testing.assert_array_equal(got, _blocks(_stream(tokenizer, [Source('web', tuple(local))], total_blocks=30)))
    assert sum('trying again' in record.message for record in caplog.records) == 2
    assert not list(cache.iterdir())  # the copies are removed at the end


def _parquet_with_ids(path: Path, texts: list[str], prefix: str) -> str:
    ids = [f'{prefix}-{n}' for n in range(len(texts))]
    pq.write_table(pa.table({'text': texts, 'id': ids}), path, row_group_size=ROWS)
    return str(path)


def test_excluded_documents_are_left_out_and_counted(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    rng = np.random.default_rng(9)
    texts = [_texts(rng, 40, FIRST_WORD_ID, V) for _ in range(3)]
    files = tuple(_parquet_with_ids(tmp_path / f'{n}.parquet', texts[n], f'f{n}') for n in range(3))
    excluded = frozenset({'f0-3', 'f1-0', 'f1-17', 'f2-39', 'not-there'})
    record = tmp_path / 'record'
    stream = _stream(tokenizer, [Source('web', files)], record_dir=record, exclude_ids=excluded)
    # The units are cut from the rows that remain: the same blocks as files without those rows, unit by unit.
    expected = []
    for n in range(3):
        for unit in range(4):
            rows = [
                t
                for i, t in enumerate(texts[n][unit * 10 : (unit + 1) * 10])
                if f'f{n}-{unit * 10 + i}' not in excluded
            ]
            path = _parquet(tmp_path / f'u{n}{unit}.parquet', rows)
            expected.append(tokenize_rows(path, 0, tokenizer, BLOCK, True, 10))
    blocks = np.concatenate(expected).astype(np.int64)
    stream.total_blocks = len(blocks)
    got = _blocks(stream)
    assert _multiset(got) == _multiset(blocks)
    assert stream.excluded_documents() == {'web': 4}
    assert json.loads((record / RECORD).read_text())['exclude_ids'] == 5
    np.testing.assert_array_equal(_blocks(stream, 17), got[17:])
    assert stream.excluded_documents() == {'web': 4}  # each found id once, also after a resume
    assert sorted((record / 'web.excluded.txt').read_text().split()) == sorted(excluded - {'not-there'})
    for other in (frozenset(), excluded - {'f0-3'}):
        with pytest.raises(ValueError, match='records other'):
            _blocks(
                _stream(
                    tokenizer, [Source('web', files)], record_dir=record, total_blocks=len(blocks), exclude_ids=other
                )
            )


def test_exclusion_needs_a_string_id_column(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    numbered = tmp_path / 'numbered.parquet'
    texts = _texts(np.random.default_rng(1), 30, FIRST_WORD_ID, V)
    pq.write_table(pa.table({'text': texts, 'id': list(range(30))}), numbered)
    for files in ((_files(tmp_path, 1)[0],), (str(numbered),)):
        stream = _stream(tokenizer, [Source('web', files)], total_blocks=5, exclude_ids=frozenset({'3'}))
        with pytest.raises(ValueError, match='no string column id'):
            _blocks(stream)


def test_reading_remote_files_by_row_groups_gives_the_downloaded_blocks(
    tmp_path: Path, tokenizer: BertTokenizer
) -> None:
    local = _files(tmp_path, 3)
    remote = tuple(f'simplecache::file://{path}' for path in local)  # opened through fsspec in each process
    expected = _blocks(_stream(tokenizer, [Source('web', tuple(local))], total_blocks=60))
    streamed = _stream(tokenizer, [Source('web', remote)], total_blocks=60, download=False, cache_dir=tmp_path / 'c')
    np.testing.assert_array_equal(_blocks(streamed), expected)
    assert not list((tmp_path / 'c').iterdir())  # nothing downloaded


def test_a_tokenizing_process_keeps_the_footers_of_as_many_files_as_it_is_told(
    tmp_path: Path, tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, c = (f'simplecache::file://{path}' for path in _files(tmp_path, 3))
    reads: list[str] = []
    read = sources._read_footer

    def counted(path: str) -> pq.FileMetaData:
        reads.append(path)
        return read(path)

    monkeypatch.setattr(sources, '_read_footer', counted)
    monkeypatch.setattr(sources, '_WORKER', {})
    monkeypatch.setenv('TOKENIZERS_PARALLELISM', 'false')
    sources._start_worker(tokenizer, 8, True, None, (10, 1024), frozenset(), footers=2)
    for path in (a, b, a, c, b, a):
        with sources._parquet(path):
            pass
    assert reads == [a, b, c, b, a]  # the least recently read file's footer goes first


def test_reads_are_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources.time, 'sleep', lambda seconds: None)
    failures = iter([ConnectionError('reset'), TimeoutError('slow')])

    def read() -> int:
        error = next(failures, None)
        if error is not None:
            raise error
        return 7

    assert sources._retried('a unit', read) == 7
    with pytest.raises(sources.SourceDataError, match='bad data'):  # what the data is: not tried again
        sources._retried('a unit', lambda: (_ for _ in ()).throw(sources.SourceDataError('bad data')))


def test_many_sources_resume_each_at_its_block(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    rng = np.random.default_rng(11)
    weights = [int(w) for w in rng.integers(1, 9, 12)]
    source_list = []
    for n, weight in enumerate(weights):
        (tmp_path / f's{n}').mkdir()
        paths = tuple(
            _parquet(tmp_path / f's{n}' / f'{k}.parquet', _texts(rng, 60, FIRST_WORD_ID, V)) for k in range(2)
        )
        source_list.append(Source(f'crawl{n}', paths, weight))
    total = 40 * sum(weights)
    stream = _stream(tokenizer, source_list, total_blocks=total, record_dir=tmp_path / 'record', on_exhausted='repeat')
    full = _blocks(stream)
    for start in (1, 97, total // 2, total - 3):
        np.testing.assert_array_equal(_blocks(stream, start), full[start:])
    assert sum(stream.blocks_by_source(total).values()) == total


def test_the_pattern_on_ties() -> None:
    assert mixture_pattern([2, 2, 1]) == [0, 1, 2, 0, 1]
    assert mixture_pattern([1, 1, 1]) == [0, 1, 2]


def test_a_smaller_window_is_recorded_and_resumes(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    files = tuple(_files(tmp_path, 3))
    record = tmp_path / 'record'
    stream = _stream(tokenizer, [Source('web', files)], total_blocks=80, record_dir=record, window_units=1)
    full = _blocks(stream)
    assert json.loads((record / RECORD).read_text())['window_units'] == 1
    np.testing.assert_array_equal(_blocks(stream, 33), full[33:])
    with pytest.raises(ValueError, match='records other'):
        _blocks(_stream(tokenizer, [Source('web', files)], total_blocks=80, record_dir=record))


def test_exclusion_is_refused_with_token_block_directories(tmp_path: Path, tokenizer: BertTokenizer) -> None:
    directory = _block_dir(tmp_path, FIRST_WORD_ID, V)
    with pytest.raises(ValueError, match='hold no ids'):
        _stream(tokenizer, [Source('books', (directory,))], exclude_ids=frozenset({'x'}))
