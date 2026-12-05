"""Training blocks read from their sources while training: Parquet text tokenized as it is read, and token block
directories, mixed in fixed proportions, in an order that a seed fixes, from any block on.

A source is a named list of files read in the order given: Parquet files (local, or an fsspec URL such as
`hf://datasets/...`) and token block directories written by `staticlm tokenize`. A source is read in units: the
texts of `UNIT_ROWS` consecutive rows of a Parquet file, tokenized and cut as `staticlm.data.tokenize_into_blocks`
cuts each batch of `UNIT_ROWS` texts (special tokens around every non-blank text, the tokens after the last full block
dropped), or `UNIT_BLOCKS` blocks of a directory. So a file read here gives the blocks `staticlm tokenize` writes for
it, in the same order, when none of its texts is blank (a blank text shifts the batches of `tokenize`).

The blocks of a source come in the order of its files; the blocks of every `WINDOW_UNITS` consecutive units are
shuffled together, by a permutation drawn from the seed, the source's position among the sources, the epoch and the
window. With a budget (`total_blocks`), a source gives the first blocks of that order that its share of the budget
covers, and the last window shuffles only those: a budget reads the same blocks as `max_train_samples` of the same
files stored as token blocks (in another order), and a larger budget reads every block of a smaller one. Sources are
mixed block by block in a fixed pattern of `sum(weights)` blocks holding `weight` blocks of each (smooth weighted
round robin), so the blocks each source gave up to any position follow from the position alone.

`SourceStream` yields the blocks from `start_block` on. Units are tokenized ahead in worker processes, remote files are
downloaded ahead into a bounded cache, and a thread assembles the blocks into a bounded queue, so the training loop
only takes rows from memory. The blocks of every unit read are counted in `record_dir`, so that a resumed run skips to
its block without tokenizing what it read before.
"""

import concurrent.futures
import contextlib
import functools
import hashlib
import json
import logging
import math
import multiprocessing
import os
import queue
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import Dataset, load_from_disk
from transformers import PreTrainedTokenizerBase

from staticlm.data import TOKEN_BLOCKS_INFO, TokenBlocksInfo, vocabulary_sha256
from staticlm.special_tokens import appended_eos_token

logger = logging.getLogger(__name__)

UNIT_ROWS = 1000
"""Rows of a Parquet file per unit: the batch of `datasets.map`, within which `tokenize_into_blocks` cuts blocks."""
UNIT_BLOCKS = 1024
"""Blocks of a token block directory per unit."""
WINDOW_UNITS = 16
"""The default number of units whose blocks are shuffled together (`window_units`): about 21,000 blocks of 512 for
FineWeb, where each row group of about 1,000 texts holds one crawl, so a window mixes 16 crawls or so. Each source
reads two windows ahead, so a mixture of many sources, which mixes crawls block by block anyway, takes a smaller one."""
PREFETCH_FILES = 2
"""Remote files downloaded ahead of the one being read; the cache holds at most this many plus that one."""
CHUNK_BLOCKS = 256
QUEUE_CHUNKS = 32
"""Chunks of `CHUNK_BLOCKS` blocks the assembling thread keeps ready."""
RETRY_SECONDS = 3600.0
"""How long a download is tried again before the run fails."""
STALL_SECONDS = 300.0
"""A training loop that waits this long for a block logs a warning, and again each time it has waited as long."""
RECORD = 'data_sources.json'
"""The file of `record_dir` that holds what fixes the order of the blocks (`SourceStream.record`)."""

type OnExhausted = Literal['error', 'repeat']
ON_EXHAUSTED = ('error', 'repeat')


@dataclass(frozen=True)
class Source:
    """A named list of files, read in this order, and its weight in the mixture."""

    name: str
    files: tuple[str, ...]
    weight: int = 1


def parse_source(spec: str) -> tuple[str, list[str]]:
    """`NAME=PATH[,PATH...]` -> the name and the paths (globs not yet expanded).

    Raises:
        ValueError: No name or an empty path, or a name of other characters than letters, digits, `-` and `_`.
    """
    name, sep, paths = spec.partition('=')
    parts = [path.strip() for path in paths.split(',')]
    if not sep or not name or not all(parts):
        raise ValueError(f'a source is NAME=PATH[,PATH...], got {spec!r}')
    if not name.replace('-', '').replace('_', '').isalnum():
        raise ValueError(f'a source name holds letters, digits, - and _ only, got {name!r}')
    return name, parts


def _is_remote(path: str) -> bool:
    return '://' in path and not path.startswith('file://')


def expand(paths: Sequence[str]) -> list[str]:
    """The paths in the order given, each glob (`*`, `?`, `[`) replaced by its matches in sorted order.

    Raises:
        FileNotFoundError: A glob matches nothing.
    """
    files: list[str] = []
    for path in paths:
        if not any(char in path for char in '*?['):
            files.append(path)
            continue
        fs, _ = fsspec.core.url_to_fs(path)
        matches = sorted(fs.glob(path))
        if not matches:
            raise FileNotFoundError(f'{path} matches no file')
        protocol = path.split('://', 1)[0] + '://' if _is_remote(path) else ''
        files.extend(protocol + match for match in matches)
    return files


def build_sources(specs: Sequence[str], weights: Sequence[int] | None = None) -> list[Source]:
    """`Source`s from `NAME=PATH[,PATH...]` specs (`parse_source`), globs expanded, and their weights (1 each when
    None)."""
    if weights is not None and len(weights) != len(specs):
        raise ValueError(f'{len(weights)} weights for {len(specs)} sources')
    built = []
    for index, spec in enumerate(specs):
        name, paths = parse_source(spec)
        built.append(Source(name, tuple(expand(paths)), 1 if weights is None else weights[index]))
    names = [source.name for source in built]
    if len(set(names)) != len(names):
        raise ValueError(f'source names must differ: {names}')
    return built


def mixture_pattern(weights: Sequence[int]) -> list[int]:
    """The source of each block of one period of `sum(weights)` blocks, by smooth weighted round robin: each source as
    often as its weight, spread as evenly as the weights allow."""
    if not weights or any(weight < 1 for weight in weights):
        raise ValueError(f'weights must be positive integers, got {list(weights)}')
    step = np.asarray(weights, dtype=np.int64)
    total, current, pattern = int(step.sum()), np.zeros(len(step), dtype=np.int64), []
    for _ in range(total):
        current += step
        chosen = int(np.argmax(current))  # the first of the largest, the lowest index on a tie
        current[chosen] -= total
        pattern.append(chosen)
    return pattern


def blocks_by_source(pattern: Sequence[int] | np.ndarray, sources: int, position: int) -> list[int]:
    """How many of the first `position` blocks of a mixture with `pattern` each source gave."""
    periods, rest = divmod(position, len(pattern))
    every = np.asarray(pattern)
    counts = periods * np.bincount(every, minlength=sources) + np.bincount(every[:rest], minlength=sources)
    return [int(count) for count in counts]


def _rng(*key: int | str) -> np.random.Generator:
    return np.random.default_rng([int(hashlib.sha256(str(part).encode()).hexdigest()[:8], 16) for part in key])


def id_dtype(vocab_size: int) -> type[np.unsignedinteger[Any]]:
    """The smallest unsigned type that holds the ids of `vocab_size` tokens, 16 bits at least."""
    return np.uint16 if vocab_size <= 2**16 else np.uint32


def tokenize_rows(
    path: str,
    unit: int,
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    add_special_tokens: bool,
    unit_rows: int = UNIT_ROWS,
    exclude: frozenset[str] = frozenset(),
    *,
    append_eos_token: bool = False,
) -> np.ndarray:
    """The blocks of unit `unit` of the local Parquet file `path`: its rows `unit * unit_rows` to `(unit + 1) *
    unit_rows`, every non-blank text of the column `text` (else the first column) tokenized, concatenated, and cut
    into blocks, the tokens after the last full block dropped. Rows whose column `id` is in `exclude` are left out
    first. With `append_eos_token`, the tokenizer's EOS follows every text (`staticlm.special_tokens.appended_eos_token`)."""
    eos = appended_eos_token(tokenizer, add_special_tokens) if append_eos_token else None
    return _tokenized_unit(path, unit, tokenizer, block_size, add_special_tokens, eos, unit_rows, exclude)[0]


def _tokenized_unit(
    path: str,
    unit: int,
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    add_special_tokens: bool,
    eos: int | None,
    unit_rows: int,
    exclude: frozenset[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """`tokenize_rows` and the ids of the rows it left out by `exclude`."""
    first, last = unit * unit_rows, (unit + 1) * unit_rows
    with _parquet(path) as parquet:
        names = parquet.schema_arrow.names
        column = 'text' if 'text' in names else names[0]
        groups: list[int] = []
        start = offset = 0
        for group in range(parquet.metadata.num_row_groups):
            rows = parquet.metadata.row_group(group).num_rows
            if start + rows > first and start < last:
                if not groups:
                    offset = first - start
                groups.append(group)
            start += rows
        if exclude and (
            'id' not in names
            or not pa.types.is_string(parquet.schema_arrow.field('id').type)
            and not pa.types.is_large_string(parquet.schema_arrow.field('id').type)
        ):
            # Ids of another type would match none of the list's strings, and leave everything in without a word.
            raise SourceDataError(f'{path} has no string column id, so documents cannot be excluded by id')
        columns = [column, 'id'] if exclude else [column]
        table = parquet.read_row_groups(groups, columns=columns).slice(offset, last - first)
    texts = table[column].to_pylist()
    dropped: tuple[str, ...] = ()
    if exclude:
        documents = table['id'].to_pylist()
        dropped = tuple(doc for doc in documents if doc in exclude)
        texts = [text for text, doc in zip(texts, documents, strict=True) if doc not in exclude]
    texts = [text for text in texts if text.strip()]
    encoded = tokenizer(
        texts, add_special_tokens=add_special_tokens, return_attention_mask=False, return_token_type_ids=False
    )['input_ids']
    if eos is not None:
        encoded = [[*text, eos] for text in encoded]
    ids = np.fromiter((token for text in encoded for token in text), dtype=id_dtype(len(tokenizer)))
    return ids[: len(ids) // block_size * block_size].reshape(-1, block_size), dropped


class SourceDataError(ValueError):
    """A source's data cannot be read as asked (not a failure of the network, so not tried again)."""


def _retried[T](what: str, read: Callable[[], T], closed: threading.Event | None = None) -> T:
    """`read()`, tried again after a failure, with the pauses and the limit of `Downloads`; each failure is written to
    standard error (a tokenizing process has no logging of the run's)."""
    start, pause, attempt = time.monotonic(), 2.0, 0
    while True:
        attempt += 1
        try:
            return read()
        except SourceDataError:
            raise  # what the data is, not a failure of the network
        except Exception as error:
            waited = time.monotonic() - start
            if waited > RETRY_SECONDS or (closed is not None and closed.is_set()):
                raise OSError(f'could not read {what}: {attempt} attempts over {waited:.0f} s') from error
            print(
                f'reading {what} failed (attempt {attempt}): {error!r}; trying again in {pause:.0f} s',
                file=sys.stderr,
                flush=True,
            )
            if closed is not None:
                closed.wait(pause)
            else:
                time.sleep(pause)
            pause = min(2 * pause, 300.0)


def _ids_sha256(ids: frozenset[str]) -> str:
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


@contextlib.contextmanager
def _parquet(path: str) -> Iterator[pq.ParquetFile]:
    """A local file opened for this read; a remote one (read with download false) through fsspec, which reads only
    the row groups asked for, with its footer from the tokenizing process's cache (`_start_worker`)."""
    if not _is_remote(path):
        with pq.ParquetFile(path) as parquet:
            yield parquet
        return
    footer = _WORKER['footers'](path) if 'footers' in _WORKER else _read_footer(path)
    # No read-ahead buffer: fsspec's default keeps megabytes per open file.
    with fsspec.open(path, 'rb', cache_type='none') as file, pq.ParquetFile(file, metadata=footer) as parquet:
        yield parquet


def _read_footer(path: str) -> pq.FileMetaData:
    with fsspec.open(path, 'rb') as file:
        return pq.read_metadata(file)


def _num_rows(path: str) -> int:
    with fsspec.open(path, 'rb') as file, pq.ParquetFile(file) as parquet:
        return parquet.metadata.num_rows


def _worker_context() -> multiprocessing.context.BaseContext:
    """Fork the tokenizing processes from a server that imported this module once (forkserver), not from the
    training process, whose threads and CUDA state a fork would copy; where there is no forkserver, spawn them."""
    if 'forkserver' not in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context('spawn')
    context = multiprocessing.get_context('forkserver')
    context.set_forkserver_preload([__name__])
    return context


# The settings of a tokenizing process, set by _start_worker.
_WORKER: dict[str, Any] = {}


def _start_worker(
    tokenizer: PreTrainedTokenizerBase,
    block_size: int,
    special: bool,
    eos: int | None,
    units: tuple[int, int],
    exclude: frozenset[str],
    footers: int,
) -> None:
    # One thread a process: the processes are the parallelism.
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    _WORKER.update(
        tokenizer=tokenizer,
        block_size=block_size,
        special=special,
        eos=eos,
        units=units,
        exclude=exclude,
        directories={},
    )
    # Every process reads every source, and a FineWeb footer takes about 10 MB parsed: keep one per source (the file
    # it is reading) and one more (the next file of a source that just moved on), so that memory does not grow as the
    # sources move on to later files. A small source's footer can be pushed out while large ones change files, and is
    # read again: 1.2 to 1.6 reads per file and process in a simulation of 110 weighted sources, a few MB each,
    # against about 2 GB of row groups per FineWeb file.
    _WORKER['footers'] = functools.lru_cache(maxsize=footers)(_read_footer)


def _unit_blocks(path: str, directory: bool, unit: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """The blocks of a unit and the ids its exclusion list left out (none from a token block directory)."""
    unit_rows, unit_blocks = _WORKER['units']
    if not directory:
        tokenizer, block_size, special, eos = (_WORKER[key] for key in ('tokenizer', 'block_size', 'special', 'eos'))
        if not _is_remote(path):
            return _tokenized_unit(path, unit, tokenizer, block_size, special, eos, unit_rows, _WORKER['exclude'])
        return _retried(
            f'unit {unit} of {path}',
            lambda: _tokenized_unit(path, unit, tokenizer, block_size, special, eos, unit_rows, _WORKER['exclude']),
        )
    directories: dict[str, Dataset] = _WORKER['directories']
    if path not in directories:
        directories[path] = load_from_disk(path)
    table = directories[path].data.table.slice(unit * unit_blocks, unit_blocks)
    ids = table['input_ids'].combine_chunks().flatten().to_numpy()
    return ids.astype(id_dtype(len(_WORKER['tokenizer'])), copy=False).reshape(-1, _WORKER['block_size']), ()


def is_block_directory(path: str) -> bool:
    return not _is_remote(path) and (Path(path) / TOKEN_BLOCKS_INFO).is_file()


def check_block_directory(
    path: str, tokenizer: PreTrainedTokenizerBase, block_size: int, special: bool, *, append_eos_token: bool = False
) -> int:
    """The blocks of the token block directory `path`, after the checks of `staticlm.data.read_token_blocks`.

    Raises:
        ValueError: It was made with another vocabulary, block size, `add_special_tokens` or `append_eos_token`.
    """
    info = TokenBlocksInfo.model_validate_json((Path(path) / TOKEN_BLOCKS_INFO).read_text())
    expected = {
        'vocab_size': len(tokenizer),
        'vocab_sha256': vocabulary_sha256(tokenizer),
        'block_size': block_size,
        'add_special_tokens': special,
        'append_eos_token': append_eos_token,
    }
    wrong = [
        f'{key} {getattr(info, key)!r} where the run has {value!r}'
        for key, value in expected.items()
        if getattr(info, key) != value
    ]
    if wrong:
        raise ValueError(f'{path} was made for another run: {"; ".join(wrong)}')
    return info.blocks


class Downloads:
    """Local copies of remote files in `cache_dir`, fetched on threads of their own and removed when released.

    A failed download is tried again after a pause that starts at 2 s and doubles up to 5 minutes, each failure
    logged, for `RETRY_SECONDS`; then `local` raises `OSError`. `close` stops the retries and does not wait for a
    download in progress, which removes its file when it ends.
    """

    def __init__(self, cache_dir: Path, closed: threading.Event) -> None:
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._futures: dict[str, Future[str]] = {}
        self.closed = closed
        self.status = ''

    def _fetch(self, url: str) -> str:
        target = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:16] + '.parquet')
        partial = target.with_suffix('.part')
        start, pause, attempt = time.monotonic(), 2.0, 0
        while True:
            attempt += 1
            try:
                fs, path = fsspec.core.url_to_fs(url)
                size = fs.info(path)['size']
                fs.get_file(path, str(partial))
                if partial.stat().st_size != size:
                    raise OSError(f'got {partial.stat().st_size} bytes of {size}')
                if self.closed.is_set():
                    partial.unlink()
                    raise OSError('closed')
                partial.rename(target)
                return str(target)
            except Exception as error:
                if self.closed.is_set():
                    partial.unlink(missing_ok=True)
                    raise OSError(f'the download of {url} was abandoned') from error
                waited = time.monotonic() - start
                if waited > RETRY_SECONDS:
                    raise OSError(f'could not download {url}: {attempt} attempts over {waited:.0f} s') from error
                self.status = f'the download of {url} failed (attempt {attempt}): {error!r}'
                logger.warning(f'{self.status}; trying again in {pause:.0f} s')
                self.closed.wait(pause)
                pause = min(2 * pause, 300.0)

    def prefetch(self, urls: Sequence[str]) -> None:
        for url in urls:
            if _is_remote(url) and url not in self._futures:
                self._futures[url] = self._pool.submit(self._fetch, url)

    def local(self, url: str) -> str:
        """The local path of `url` (`url` itself when it is local), after its download."""
        if not _is_remote(url):
            return url
        self.prefetch([url])
        future = self._futures[url]
        while True:  # waiting in steps, so that closing does not wait for a download in an outage
            if self.closed.is_set():
                raise OSError(f'stopped while waiting for the download of {url}')
            try:
                return future.result(timeout=1)
            except TimeoutError:
                continue

    def release(self, url: str) -> None:
        future = self._futures.pop(url, None)
        if future is not None and future.done() and not future.cancelled() and future.exception() is None:
            Path(future.result()).unlink(missing_ok=True)

    def close(self) -> None:
        self.closed.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        for url in list(self._futures):
            self.release(url)


class UnitCounts:
    """The blocks of each unit of a source tokenized so far, by (epoch, unit), the units of each file, and the
    listed ids found in the source, in append-only files of `record_dir` (`<name>.units.tsv`, `<name>.files.tsv`,
    `<name>.excluded.txt`) that a resumed run reads back. A line that a kill cut short is ignored."""

    def __init__(self, record_dir: Path | None, name: str) -> None:
        self.units: dict[tuple[int, int], int] = {}
        self.files: dict[int, int] = {}
        self.excluded: set[str] = set()
        """The listed ids found in the units tokenized so far, each once (whatever the epochs and resumes)."""
        self._paths = (
            None
            if record_dir is None
            else tuple(record_dir / f'{name}.{kind}' for kind in ('units.tsv', 'files.tsv', 'excluded.txt'))
        )
        if self._paths is None:
            return
        for line in _complete_lines(self._paths[0]):
            epoch, unit, blocks = map(int, line.split('\t'))
            self.units[epoch, unit] = blocks
        for line in _complete_lines(self._paths[1]):
            file, units = map(int, line.split('\t'))
            self.files[file] = units
        self.excluded.update(_complete_lines(self._paths[2]))

    def add_unit(self, epoch: int, unit: int, blocks: int, excluded: tuple[str, ...] = ()) -> None:
        for document in excluded:
            if document not in self.excluded:
                self.excluded.add(document)
                self._append(2, document)
        known = self.units.get((epoch, unit))
        if known is None:
            self.units[epoch, unit] = blocks
            self._append(0, f'{epoch}\t{unit}\t{blocks}')
        elif known != blocks:
            raise ValueError(f'unit {unit} of epoch {epoch} gave {known} blocks before and {blocks} now')

    def add_file(self, file: int, units: int) -> None:
        if file not in self.files:
            self.files[file] = units
            self._append(1, f'{file}\t{units}')

    def _append(self, which: int, line: str) -> None:
        if self._paths is not None:
            with self._paths[which].open('a') as out:
                out.write(line + '\n')


def _complete_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text().split('\n')[:-1] if line]  # after the last newline: a cut line


@dataclass(frozen=True)
class _Unit:
    number: int
    """The unit's place in its source's order."""
    file: int
    index: int
    """The unit's place in its file."""


class SourceStream(torch.utils.data.IterableDataset[dict[str, np.ndarray]]):
    """The blocks of a mixture of `sources` (module docstring) from block `start_block` on, as rows
    `{'input_ids': int64 array of block_size}`: `total_blocks` in all, endless when None.

    Args:
        record_dir: Where the run's record (`RECORD`) and the unit counts go, and where a resumed run reads them;
            None keeps neither, and a resume then tokenizes the blocks before its start again to skip them.
        workers: Tokenizing processes.
        cache_dir: Where remote files are downloaded (a new directory in the temporary directory when None).
        download: Download each remote Parquet file whole, `PREFETCH_FILES` ahead, into `cache_dir`; False reads only
            the row groups of each unit over the network (fsspec), with no disk, as many sources need.
        on_exhausted: When all the files of a source are read: `error` fails the run; `repeat` reads them again, as
            the next epoch, whose windows are shuffled anew.
        append_eos_token: Put the tokenizer's EOS after every text of the Parquet files
            (`staticlm.special_tokens.appended_eos_token`); token block directories must have been made with the same setting.

    Read it in one process, with `num_workers=0`: it runs processes of its own.
    """

    def __init__(
        self,
        sources: Sequence[Source],
        tokenizer: PreTrainedTokenizerBase,
        block_size: int,
        add_special_tokens: bool,
        seed: int,
        total_blocks: int | None = None,
        record_dir: Path | None = None,
        workers: int = 1,
        cache_dir: Path | None = None,
        on_exhausted: OnExhausted = 'error',
        exclude_ids: frozenset[str] = frozenset(),
        download: bool = True,
        window_units: int = WINDOW_UNITS,
        append_eos_token: bool = False,
    ) -> None:
        super().__init__()
        if not sources:
            raise ValueError('a stream needs at least one source')
        if on_exhausted not in ON_EXHAUSTED:
            raise ValueError(f'on_exhausted must be one of {ON_EXHAUSTED}, got {on_exhausted!r}')
        self.sources = list(sources)
        self.tokenizer, self.block_size, self.add_special_tokens = tokenizer, block_size, add_special_tokens
        self.append_eos_token = append_eos_token
        self.eos = appended_eos_token(tokenizer, add_special_tokens) if append_eos_token else None
        self.seed, self.total_blocks, self.record_dir = seed, total_blocks, record_dir
        self.workers, self.on_exhausted = workers, on_exhausted
        self.cache_dir = cache_dir
        self.exclude_ids = frozenset(exclude_ids)
        self.download = download
        self._counts: dict[str, UnitCounts] = {}
        self.pattern = np.asarray(mixture_pattern([source.weight for source in self.sources]))
        if window_units < 1:
            raise ValueError(f'window_units must be at least 1, got {window_units}')
        self.window_units = window_units
        self.start_block = 0
        self.directories: dict[str, int] = {}
        for source in self.sources:
            for path in source.files:
                if is_block_directory(path):
                    self.directories[path] = check_block_directory(
                        path, tokenizer, block_size, add_special_tokens, append_eos_token=append_eos_token
                    )
                elif not path.endswith('.parquet'):
                    raise ValueError(f'source {source.name}: {path} is neither a .parquet file nor a token block dir')
        if self.exclude_ids and self.directories:
            raise ValueError('exclude_ids leaves out Parquet rows by id, but token block directories hold no ids')
        self.status = 'starting'
        self._downloads: Downloads | None = None

    def record(self) -> dict[str, Any]:
        """What fixes the blocks and their order: the sources, the budget and the settings."""
        record = {
            'sources': [asdict(source) for source in self.sources],
            'seed': self.seed,
            'total_blocks': self.total_blocks,
            'block_size': self.block_size,
            'add_special_tokens': self.add_special_tokens,
            'vocab_sha256': vocabulary_sha256(self.tokenizer),
            'on_exhausted': self.on_exhausted,
            'unit_rows': UNIT_ROWS,
            'unit_blocks': UNIT_BLOCKS,
            'window_units': self.window_units,
            'numpy': np.__version__,
        }
        # Only when given, so that the records of runs without them stay valid.
        if self.exclude_ids:
            record |= {'exclude_ids': len(self.exclude_ids), 'exclude_ids_sha256': _ids_sha256(self.exclude_ids)}
        if self.append_eos_token:
            record['append_eos_token'] = True
        return record

    def excluded_documents(self) -> dict[str, int]:
        """The listed ids each source held in the units tokenized so far, each counted once: the units read ahead
        and the whole last window of a budget included, so at the end of a run an upper bound of the listed documents
        the run would otherwise have read."""
        return {
            source.name: len(self._counts[source.name].excluded)
            for source in self.sources
            if source.name in self._counts
        }

    def write_record(self) -> None:
        """Write `RECORD` into `record_dir`, or check it against the one there.

        Raises:
            ValueError: `record_dir` holds the record of other sources or settings, whose blocks differ.
        """
        if self.record_dir is None:
            return
        self.record_dir.mkdir(parents=True, exist_ok=True)
        path = self.record_dir / RECORD
        record = json.loads(json.dumps(self.record()))
        if path.exists():
            recorded = json.loads(path.read_text())
            changed = sorted(key for key in record.keys() | recorded.keys() if record.get(key) != recorded.get(key))
            if changed:
                raise ValueError(f'{path} records other {changed} than this run has, so its blocks would differ')
            return
        partial = path.with_suffix('.tmp')
        partial.write_text(json.dumps(record, indent=2) + '\n')
        partial.rename(path)

    def blocks_by_source(self, position: int) -> dict[str, int]:
        """How many of the first `position` blocks each source gave."""
        counts = blocks_by_source(self.pattern, len(self.sources), position)
        return {source.name: count for source, count in zip(self.sources, counts, strict=True)}

    def __iter__(self) -> Generator[dict[str, np.ndarray]]:
        if torch.utils.data.get_worker_info() is not None:
            raise ValueError('a SourceStream runs processes of its own: read it with num_workers=0')
        chunks: queue.Queue[np.ndarray | BaseException | None] = queue.Queue(maxsize=QUEUE_CHUNKS)
        stop = threading.Event()
        thread = threading.Thread(target=self._fill, args=(chunks, stop), daemon=True, name='staticlm-sources')
        thread.start()
        try:
            waited = 0.0
            while True:
                try:
                    chunk = chunks.get(timeout=STALL_SECONDS)
                except queue.Empty:
                    waited += STALL_SECONDS
                    downloading = self._downloads.status if self._downloads is not None else ''
                    logger.warning(f'training has waited {waited:.0f} s for data: {self.status}. {downloading}')
                    continue
                waited = 0.0
                if chunk is None:
                    return
                if isinstance(chunk, BaseException):
                    raise chunk
                for row in chunk.astype(np.int64):
                    yield {'input_ids': row}
        finally:
            stop.set()
            thread.join()

    def _fill(self, chunks: 'queue.Queue[np.ndarray | BaseException | None]', stop: threading.Event) -> None:
        def put(item: np.ndarray | BaseException | None) -> None:
            while not stop.is_set():
                try:
                    chunks.put(item, timeout=1)
                    return
                except queue.Full:
                    continue

        cache_dir: Path | None = None
        downloads: Downloads | None = None
        pool: ProcessPoolExecutor | None = None
        try:
            cache_dir = self.cache_dir or Path(tempfile.mkdtemp(prefix='staticlm-sources-'))
            downloads = self._downloads = Downloads(cache_dir, stop)
            pool = ProcessPoolExecutor(
                self.workers,
                mp_context=_worker_context(),
                initializer=_start_worker,
                initargs=(
                    self.tokenizer,
                    self.block_size,
                    self.add_special_tokens,
                    self.eos,
                    (UNIT_ROWS, UNIT_BLOCKS),
                    self.exclude_ids,
                    len(self.sources) + 1,
                ),
            )
            self.write_record()
            starts = blocks_by_source(self.pattern, len(self.sources), self.start_block)
            limits = (
                [None] * len(self.sources)
                if self.total_blocks is None
                else blocks_by_source(self.pattern, len(self.sources), self.total_blocks)
            )
            readers = [
                self._source_blocks(index, starts[index], limits[index], pool, downloads, stop)
                for index in range(len(self.sources))
            ]
            buffers = [np.empty((0, self.block_size), np.uint16) for _ in readers]
            offsets = [0] * len(readers)
            position, chunk, filled = self.start_block, [], 0
            while self.total_blocks is None or position < self.total_blocks:
                index = int(self.pattern[position % len(self.pattern)])
                while offsets[index] == len(buffers[index]):
                    if stop.is_set():
                        return
                    following = next(readers[index], None)
                    if following is None:
                        raise RuntimeError(f'source {self.sources[index].name} ended before its share of the budget')
                    buffers[index], offsets[index] = following, 0
                # One source: as many rows at once as the chunk and the buffer allow; several: one at a time.
                take = 1 if len(self.sources) > 1 else CHUNK_BLOCKS - filled
                if self.total_blocks is not None:
                    take = min(take, self.total_blocks - position)
                rows = buffers[index][offsets[index] : offsets[index] + take]
                chunk.append(rows)
                offsets[index] += len(rows)
                position += len(rows)
                filled += len(rows)
                if filled == CHUNK_BLOCKS:
                    put(np.concatenate(chunk))
                    chunk, filled = [], 0
            if chunk:
                put(np.concatenate(chunk))
            put(None)
        except BaseException as error:  # noqa: BLE001  handed to the training loop, which raises it
            put(error)
        finally:
            if pool is not None:
                # No unit read ahead is needed once the fill ends, and a process may be retrying a read for up to an
                # hour, which the stream's caller must not wait for.
                for process in list(pool._processes.values()):
                    process.terminate()
                pool.shutdown(wait=True, cancel_futures=True)
            if downloads is not None:
                downloads.close()
            if self.cache_dir is None and cache_dir is not None:
                with contextlib.suppress(OSError):  # a download being abandoned still holds its file
                    cache_dir.rmdir()

    def _units(self, index: int, counts: UnitCounts, downloads: Downloads) -> Iterator[_Unit]:
        """The units of source `index` in its order."""
        files = self.sources[index].files
        number = 0
        for file, url in enumerate(files):
            if file not in counts.files:
                if url in self.directories:
                    units = math.ceil(self.directories[url] / UNIT_BLOCKS)
                elif not self.download and _is_remote(url):
                    self.status = f'reading the footer of {url}'
                    units = math.ceil(_retried(url, partial(_num_rows, url), downloads.closed) / UNIT_ROWS)
                else:
                    downloads.prefetch(files[file : file + 1 + PREFETCH_FILES])
                    self.status = f'reading the units of {url}'
                    units = math.ceil(_num_rows(downloads.local(url)) / UNIT_ROWS)
                counts.add_file(file, units)
            for unit in range(counts.files[file]):
                yield _Unit(number, file, unit)
                number += 1

    def _source_blocks(
        self,
        index: int,
        start: int,
        limit: int | None,
        pool: ProcessPoolExecutor,
        downloads: Downloads,
        stop: threading.Event,
    ) -> Iterator[np.ndarray]:
        """The blocks of source `index` from its block `start` on, at most `limit` (when given) over all epochs, a
        window or the rest of one at a time; past the last, `repeat` starts the next epoch, `error` raises. Ends when
        `stop` is set."""
        source = self.sources[index]
        counts = self._counts[source.name] = UnitCounts(self.record_dir, source.name)
        progress = _Progress(skip=start, read=0)
        epoch = 0
        while not stop.is_set():
            windows = _windows_of(self._units(index, counts, downloads), self.window_units)
            before = progress.read
            # Windows whose blocks the counts know are passed over without tokenizing them.
            first = None
            for window in windows:
                known = [counts.units.get((epoch, unit.number)) for unit in window]
                if None in known:
                    first = window
                    break
                size = sum(k for k in known if k is not None)
                if limit is not None:
                    size = min(size, limit - progress.read)
                if size > progress.skip or (limit is not None and progress.read + size >= limit):
                    first = window
                    break
                progress.skip -= size
                progress.read += size
            if first is not None:
                yield from self._read(index, epoch, first, windows, counts, progress, limit, pool, downloads, stop)
            if stop.is_set() or (limit is not None and progress.read >= limit):
                return
            if progress.read == before:
                raise ValueError(f'source {source.name} gave no block in epoch {epoch}')
            if self.on_exhausted == 'error':
                raise ValueError(
                    f'source {source.name} has no blocks left after epoch {epoch}: give it more files or a smaller '
                    "share of the budget, or let it repeat (on_exhausted 'repeat')"
                )
            logger.info(f'source {source.name}: epoch {epoch} read, epoch {epoch + 1} starts')
            epoch += 1

    def _read(
        self,
        index: int,
        epoch: int,
        first: list[_Unit],
        windows: Iterator[list[_Unit]],
        counts: UnitCounts,
        progress: '_Progress',
        limit: int | None,
        pool: ProcessPoolExecutor,
        downloads: Downloads,
        stop: threading.Event,
    ) -> Iterator[np.ndarray]:
        """Tokenize the units of `first` and the windows after it ahead, shuffle each window's blocks (in the last
        window of the budget, the first `limit - progress.read`) and yield them, the first `progress.skip` left
        out, until the epoch's files or the budget end or `stop` is set."""
        source = self.sources[index]
        pending: deque[_Unit] = deque(first)
        boundaries: deque[int] = deque([first[-1].number])  # the last unit of each window queued
        futures: deque[tuple[_Unit, Future[tuple[np.ndarray, tuple[str, ...]]]]] = deque()
        released = 0

        def submit() -> bool:
            if not pending:
                window = next(windows, None)
                if window is None:
                    return False
                pending.extend(window)
                boundaries.append(window[-1].number)
            unit = pending.popleft()
            url = source.files[unit.file]
            directory = url in self.directories
            if directory or (not self.download and _is_remote(url)):
                path = url
            else:
                downloads.prefetch(source.files[unit.file : unit.file + 1 + PREFETCH_FILES])
                path = downloads.local(url)
            futures.append((unit, pool.submit(_unit_blocks, path, directory, unit.index)))
            return True

        def ahead() -> None:
            # Past the budget's last window nothing more is read.
            while len(futures) < 2 * self.window_units and (limit is None or progress.read < limit) and submit():
                pass

        while not stop.is_set():
            ahead()
            if not futures:
                return
            end, parts = boundaries.popleft(), []
            while True:
                unit, future = futures.popleft()
                self.status = f'tokenizing unit {unit.index} of {source.files[unit.file]} (source {source.name})'
                # In steps, so that a stop does not wait for a read the network holds up.
                while not concurrent.futures.wait([future], timeout=1).done:
                    if stop.is_set():
                        return
                blocks, excluded = future.result()
                counts.add_unit(epoch, unit.number, len(blocks), excluded)
                parts.append(blocks)
                while released < unit.file:  # the files before this unit's are read to the end
                    downloads.release(source.files[released])
                    released += 1
                ahead()
                if unit.number == end:
                    break
            blocks = np.concatenate(parts)
            if limit is not None:
                blocks = blocks[: limit - progress.read]
            progress.read += len(blocks)
            # Number the windows by their last unit, which a resume finds the same way.
            blocks = blocks[_rng(self.seed, index, epoch, end).permutation(len(blocks))]
            if progress.skip < len(blocks):
                yield blocks[progress.skip :]
            progress.skip = max(0, progress.skip - len(blocks))
            if limit is not None and progress.read >= limit:
                return


@dataclass
class _Progress:
    """Where a source's reading stands, over all its epochs: `skip`, blocks still to pass over before the first one
    a resumed run yields; `read`, blocks of its order yielded or passed over (what its share of a budget counts)."""

    skip: int
    read: int


def _windows_of(units: Iterator[_Unit], size: int) -> Iterator[list[_Unit]]:
    window: list[_Unit] = []
    for unit in units:
        window.append(unit)
        if len(window) == size:
            yield window
            window = []
    if window:
        yield window
