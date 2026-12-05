"""Arguments of `staticlm train`, `staticlm eval`, `staticlm serve` and `staticlm tokenize`, in the form of
transformers' `run_clm.py`: dataclasses read by `HfArgumentParser`.

`read_arguments` reads an optional flat YAML, JSON or TOML file whose keys are the dataclass fields, then the
command-line flags, which take precedence. `validate_arguments` builds each dataclass with pydantic, which converts
the values to the declared types and reports every problem by the argument's name. `config_schema` gives the JSON
Schema of a config file.
"""

import argparse
import dataclasses
import difflib
import importlib
import json
import logging
import tomllib
import typing
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple, cast

import yaml
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass
from pydantic_core import ErrorDetails, to_jsonable_python
from rich_argparse import ArgumentDefaultsRichHelpFormatter
from transformers import HfArgumentParser
from transformers.hf_argparser import DataClassType
from transformers.training_args import trainer_log_levels

from staticlm.backend.onnx import QuantizedLayers
from staticlm.data import FILE_BUILDERS, DataArguments, Split
from staticlm.generator import GENERATION_BACKENDS
from staticlm.sources import parse_source
from staticlm.training_args import StaticLMTrainingArguments

CONFIG_FILE_LOADERS: dict[str, Callable[[str], Any]] = {
    '.yaml': yaml.safe_load,
    '.yml': yaml.safe_load,
    '.json': json.loads,
    '.toml': tomllib.loads,
}
"""How `read_arguments` reads a config file, by its suffix."""


class _HelpFormatter(ArgumentDefaultsRichHelpFormatter):
    # The help is plain text: as rich markup, the [packing] of 'staticlm[packing]' would be dropped as a style.
    help_markup = False
    text_markup = False

    def _get_help_string(self, action: argparse.Action) -> str | None:
        # A required argument has no default, and the default of a --no_ flag is its store_false's, not the field's.
        if action.required or (action.option_strings and action.option_strings[0].startswith('--no_')):
            return action.help
        return super()._get_help_string(action)


if TYPE_CHECKING:
    LogLevel = str
else:
    LogLevel = Literal[tuple(trainer_log_levels)]
"""The names of `TrainingArguments.log_level`, which `EvalArguments.log_level` takes too."""


@dataclass(config=ConfigDict(extra='forbid'))
class ModelArguments:
    """Which model to train from scratch, and the static table it holds."""

    _argument_group_name: ClassVar[str] = 'model'

    static_model_name_or_path: Annotated[
        str,
        Field(
            description='model2vec model (Hub id such as minishlab/potion-base-8M, or local directory) whose embedding '
            "matrix is the static table and whose tokenizer is saved with the model. The table sets the config's "
            'vocab_size and embedding_size.'
        ),
    ]
    static_model_revision: Annotated[
        str | None,
        Field(
            description='Branch, tag or commit of static_model_name_or_path on the Hub, to pin the table and '
            'tokenizer. Not allowed with a local directory.'
        ),
    ] = None
    output_static_model_name_or_path: Annotated[
        str | None,
        Field(
            description='model2vec model whose embedding matrix is a separate output table, scored against by '
            'output_embedding=static, static_small or static_init in place of the input table (for example '
            'minishlab/potion-base-2M beside minishlab/potion-base-8M). Its tokenizer must give every token the id '
            "that static_model_name_or_path gives it. Sets the config's output_embedding_size. "
            'static_table_random_seed does not apply to it.'
        ),
    ] = None
    output_static_model_revision: Annotated[
        str | None,
        Field(
            description='Branch, tag or commit of output_static_model_name_or_path on the Hub. Not allowed with a '
            'local directory.'
        ),
    ] = None
    config_name: Annotated[
        str | None,
        Field(
            description='Model config JSON file (see examples/config/model/). Its model_type picks the model class.'
        ),
    ] = None
    model_type: Annotated[
        str, Field(description='Model type whose default config is used when config_name is not set.')
    ] = 'static_lm'
    config_overrides: Annotated[
        str | None,
        Field(
            description='Comma-separated key=value pairs applied to the config after it is loaded, for example '
            'input_embedding=static,output_embedding=static.'
        ),
    ] = None
    text_config_overrides: Annotated[
        str | None,
        Field(
            description="Comma-separated key=value pairs applied to a static_lm model's text_config (the "
            'Transformer), for example n_layer=4 for GPT-2. config_overrides cannot reach into text_config.'
        ),
    ] = None
    static_table_random_seed: Annotated[
        int | None,
        Field(description='Replace the static table with Gaussian noise from this seed (control condition).'),
    ] = None
    attn_implementation: Annotated[
        Literal['eager', 'sdpa', 'flash_attention_2'] | None,
        Field(
            description="The Transformer's attention, as transformers names it: sdpa (the default; full blocks go "
            "without a mask, so a GPU runs PyTorch's FlashAttention 2 kernels), eager, or flash_attention_2 (the "
            "flash-attn package: pip install 'staticlm[flash-attn]')."
        ),
    ] = None

    def __post_init__(self) -> None:
        if self.output_static_model_revision is not None and self.output_static_model_name_or_path is None:
            raise ValueError('output_static_model_revision needs output_static_model_name_or_path')


@dataclass
class DataTrainingArguments(DataArguments):
    """The text a model is trained (and evaluated during training) on, as blocks, and whether the blocks are masked."""

    train_file: Annotated[
        str | None,
        Field(
            description=f'Text file to train on, with an extension in {sorted(FILE_BUILDERS)}; local, or an hf:// '
            'path. The column text is read, or the first column if there is none.'
        ),
    ] = None
    max_train_samples: Annotated[
        int | None,
        Field(
            ge=1,
            description='Train only on this many blocks, the first ones of the training data. With packing, the '
            'first rows, which hold the longest texts of the first batches of 1,000 texts.',
        ),
    ] = None
    mlm: Annotated[
        bool,
        Field(
            description='Train a masked language model (AutoModelForMaskedLM, for a bidirectional Transformer such as '
            'bert) on blocks masked by DataCollatorForLanguageModeling, instead of a causal language model.'
        ),
    ] = False
    mlm_probability: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description='Share of tokens to predict when mlm is set; the collator turns 80 percent of them into '
            '[MASK], 10 percent into a random token and leaves 10 percent. Special tokens are never chosen.',
        ),
    ] = 0.15
    train_blocks: Annotated[
        list[str] | None,
        Field(
            min_length=1,
            description='Token block directories written by staticlm tokenize to train on, read in the order given '
            'in place of text; max_train_samples keeps the first blocks. Not combined with the arguments that read '
            'or cut text (dataset_name, train_file, validation_file, streaming, packing and the others of '
            'TEXT_ARGUMENTS). Evaluating during training reads validation_blocks.',
        ),
    ] = None

    train_sources: Annotated[
        list[str] | None,
        Field(
            min_length=1,
            description='Sources to train on, each NAME=PATH[,PATH...]: Parquet files (local, or URLs such as '
            'hf://datasets/...; globs expand in sorted order) and token block directories, read in the order given '
            'and tokenized while training, without storing them (staticlm.sources). The first max_train_samples '
            'blocks of the files are read, shuffled within windows of a few thousand blocks, and a resumed run '
            'continues at its block. Several sources are mixed block by block in the proportions of '
            'train_source_weights. Needs max_train_samples or max_steps and dataloader_num_workers 0; not combined '
            'with dataset_name, train_file, train_blocks, streaming or packing. Evaluating during training reads '
            'validation_file or validation_blocks.',
        ),
    ] = None
    train_source_weights: Annotated[
        list[Annotated[int, Field(ge=1)]] | None,
        Field(description='Blocks of each source of train_sources in every sum(weights) blocks; 1 each by default.'),
    ] = None
    source_exhausted: Annotated[
        Literal['error', 'repeat'],
        Field(
            description='When a source of train_sources has no blocks left: error stops training; repeat reads its '
            'files again in a new order.'
        ),
    ] = 'error'
    source_workers: Annotated[
        int | None,
        Field(ge=1, description='Processes that tokenize train_sources; the usable CPUs less one by default.'),
    ] = None
    source_cache_dir: Annotated[
        str | None,
        Field(
            description='Where remote files of train_sources are downloaded, a few at a time; a new directory under '
            'the temporary directory by default.'
        ),
    ] = None

    source_window_units: Annotated[
        int,
        Field(
            ge=1,
            description='Units (1,000 rows, or 1,024 blocks of a directory) of a source whose blocks are shuffled '
            'together. Each source reads two windows ahead, so a mixture of many sources (which mixes them block by '
            'block) takes a small one: memory and the time to the first block grow with sources x window.',
        ),
    ] = 16
    source_download: Annotated[
        bool,
        Field(
            description='Download each remote Parquet file of train_sources whole, two ahead, into source_cache_dir '
            '(about 2 GB a FineWeb file, per source). false reads only the row groups each unit needs over the '
            'network and keeps nothing on disk, as a mixture of many sources needs.'
        ),
    ] = True
    source_exclude_ids: Annotated[
        str | None,
        Field(
            description='Text file of document ids, one a line: rows of the Parquet files of train_sources whose '
            'column id is listed are left out (for example the documents of a held-out set). The run records the '
            "list's hash, refuses a resume with another list, and logs the documents it left out as "
            'source_excluded/<name>.'
        ),
    ] = None

    TEXT_ARGUMENTS: ClassVar[tuple[str, ...]] = (*DataArguments.TEXT_ARGUMENTS, 'train_file')
    SOURCE_SETTINGS: ClassVar[tuple[str, ...]] = (
        'source_window_units',
        'source_download',
        'source_exclude_ids',
        'train_source_weights',
        'source_exhausted',
        'source_workers',
        'source_cache_dir',
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.train_sources is not None:
            self._check_sources(self.train_sources)
        else:
            given = [name for name in self.SOURCE_SETTINGS if getattr(self, name) != getattr(type(self), name)]
            if given:
                raise ValueError(f'{given} apply only with train_sources')
            if self.dataset_name is None and self.train_file is None and self.train_blocks is None:
                raise ValueError('set dataset_name, train_file, train_blocks or train_sources')
        if not self.mlm and self.mlm_probability != DataTrainingArguments.mlm_probability:
            raise ValueError(f'mlm_probability={self.mlm_probability} applies only with mlm=true')
        if self.mlm and not self.packing_mask_document_starts:
            raise ValueError('packing_mask_document_starts applies only to a causal language model, not with mlm=true')

    def _check_sources(self, specs: list[str]) -> None:
        others = [
            name
            for name in ('dataset_name', 'train_file', 'train_blocks', 'streaming', 'packing')
            if getattr(self, name) != getattr(type(self), name)
        ]
        if others:
            raise ValueError(f'train_sources is not combined with {others}')
        for spec in specs:
            parse_source(spec)
        weights = self.train_source_weights
        if weights is not None and len(weights) != len(specs):
            raise ValueError(f'train_source_weights has {len(weights)} weights for {len(specs)} train_sources')

    def data_files(self) -> dict[str, str]:
        files = super().data_files()
        return files if self.train_file is None else {'train': self.train_file} | files

    def token_block_dirs(self) -> dict[Split, list[str]]:
        directories = super().token_block_dirs()
        if self.train_blocks is not None:
            directories['train'] = self.train_blocks
        return directories


GENERATION_ARGUMENTS = ('prefix_length', 'max_new_tokens', 'temperatures')
"""Arguments that only `evaluator_name_or_path` puts to use."""

if TYPE_CHECKING:
    BackendName = str
else:
    BackendName = Literal[tuple(GENERATION_BACKENDS)]
"""The names of `staticlm.generator.GENERATION_BACKENDS`, which `EvalArguments.backend` takes."""

BACKEND_SETTINGS: dict[str, tuple[str, ...]] = {
    'torch': (),
    'onnx': ('num_threads', 'quantize', 'file_name', 'provider', 'export'),
}
"""Backend name -> the `BackendArguments` fields passed to its `from_pretrained`. A backend not listed takes none."""

NOT_FOR_BACKENDS = ('evaluator_name_or_path', 'packing')
"""Arguments of `staticlm eval` that change what is measured and do not apply when `backend` is set."""


@dataclass(config=ConfigDict(extra='forbid'), kw_only=True)
class BackendArguments:
    """The `StaticLMGenerator` backend that runs the model, and its settings, which `staticlm eval` and
    `staticlm serve` share. The fields of `BACKEND_SETTINGS[backend]` are passed to the backend's `from_pretrained`;
    setting another one is an error."""

    backend: Annotated[BackendName | None, Field(description='The StaticLMGenerator backend that runs the model.')] = (
        None
    )
    num_threads: Annotated[
        int | None,
        Field(
            ge=0,
            description="backend onnx: ONNX Runtime's intra_op_num_threads. Unset, the smaller of 4 and the CPUs this "
            "process may use; 0, ONNX Runtime's default.",
        ),
    ] = None
    quantize: Annotated[
        QuantizedLayers | None,
        Field(
            description='backend onnx: run the int8 graph onnx/model_qint8_<quantize>.onnx, of the output layer '
            '(output) or of every linear layer (linear), quantized in memory when the file is missing.'
        ),
    ] = None
    file_name: Annotated[
        str | None,
        Field(
            description='backend onnx: the ONNX file, looked up under the model directory and then under onnx/. '
            'Unset, onnx/model.onnx, exported in memory when it is missing.'
        ),
    ] = None
    provider: Annotated[
        str | None,
        Field(description='backend onnx: the ONNX Runtime execution provider. Unset, CPUExecutionProvider.'),
    ] = None
    export: Annotated[
        bool,
        Field(
            description='backend onnx: export the model from its PyTorch weights in memory even if the ONNX file '
            'exists, and with quantize, quantize that export.'
        ),
    ] = False

    def __post_init__(self) -> None:
        settings = dict.fromkeys(name for names in BACKEND_SETTINGS.values() for name in names)
        # A backend registered in GENERATION_BACKENDS after staticlm takes no setting from the command line.
        taken = BACKEND_SETTINGS.get(self.backend, ()) if self.backend is not None else ()
        stray = [name for name in settings if self._is_set(name) and name not in taken]
        if stray and self.backend is None:
            raise ValueError(f'{stray} are backend settings, which need backend')
        if stray:
            raise ValueError(
                f'{stray} are not settings of backend {self.backend}, which takes {list(taken) or "none"}'
            )

    def _is_set(self, name: str) -> bool:
        return bool(getattr(self, name) != BackendArguments.__dataclass_fields__[name].default)

    def backend_settings(self) -> dict[str, Any]:
        """The settings of `backend` that are set, as keyword arguments of its `from_pretrained`."""
        assert self.backend is not None
        return {name: getattr(self, name) for name in BACKEND_SETTINGS.get(self.backend, ()) if self._is_set(name)}


@dataclass(config=ConfigDict(extra='forbid'))
class EvalArguments(BackendArguments):
    """Which model to score, and the generation settings. `DataArguments` say on which blocks.

    With `evaluator_name_or_path` set, each block's first `prefix_length` tokens are also a prompt: the model appends
    `max_new_tokens` tokens and the evaluator, a separately trained `static_lm` model, scores them, as in the
    preliminary experiment's `flow.py`. The model samples at each of `temperatures`.

    With `backend` set, the blocks are scored as `staticlm.generator.StaticLMGenerator` runs the model: through that
    backend, on the CPU, one token at a time with its cache. The fields of `BACKEND_SETTINGS[backend]` are passed to
    the backend's `from_pretrained`.
    """

    _argument_group_name: ClassVar[str] = 'eval'

    model_name_or_path: Annotated[str, Field(description='Directory written by save_pretrained, or a Hub id.')]
    output_file: Annotated[str, Field(description='Where to write the JSON result.')]
    # These three take the defaults of the TrainingArguments fields of the same names.
    per_device_eval_batch_size: Annotated[int, Field(ge=1, description='Blocks per forward pass.')] = 8
    bf16: Annotated[
        bool, Field(description='Run under bfloat16 autocast on CUDA. Ignored on CPU and with backend.')
    ] = False
    bootstrap_samples: Annotated[int, Field(ge=1, description='Resamples for the confidence intervals.')] = 1000
    seed: Annotated[int, Field(description='Seed for the noise, the sampling and the bootstrap.')] = 42
    evaluator_name_or_path: Annotated[
        str | None,
        Field(description='A saved static_lm model that scores generated tokens. Unset, nothing is generated.'),
    ] = None
    prefix_length: Annotated[int, Field(ge=1, description='Prompt tokens per block.')] = 256
    max_new_tokens: Annotated[int, Field(ge=2, description='Tokens to generate.')] = 64
    # The values name metrics (sample_t1.0), so an integer from a YAML file becomes a float.
    temperatures: Annotated[
        list[Annotated[float, Field(gt=0)]], Field(description='Sampling temperatures for static_lm.')
    ] = dataclasses.field(default_factory=lambda: [1.0, 0.7])
    log_level: Annotated[
        LogLevel,
        Field(
            description="Level of StaticLM's and transformers' log messages, as TrainingArguments.log_level: passive "
            'logs at info.'
        ),
    ] = 'passive'
    backend: Annotated[
        BackendName | None,
        Field(
            description='Score the blocks as StaticLMGenerator runs the model: through this backend, on the CPU, one '
            'token at a time with its cache, adding decode_step_ms, the time of one decode step of a batch (mean and '
            "interval over the batches), to ce. Unset, ce comes from the model's full forward."
        ),
    ] = dataclasses.field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # Each value names its own metrics; a repeat would add the same blocks twice to one metric.
        if len(set(self.temperatures)) != len(self.temperatures):
            raise ValueError(f'temperatures must be distinct, got {self.temperatures}')
        if self.backend is not None and self.evaluator_name_or_path is not None:
            raise ValueError('evaluator_name_or_path does not apply with backend, which generates nothing')
        super().__post_init__()


def import_function(reference: str, name: str) -> Callable[..., Any]:
    """The function that `reference`, `module:function`, names, imported. `name` is the field, for the messages.

    Raises:
        ValueError: `reference` is not of that form, its module does not import, or it names no callable.
    """
    module_name, colon, attribute = reference.partition(':')
    if not (colon and module_name and attribute):
        raise ValueError(f'{name} must be module:function, such as my_processors.text:restore_case; got {reference!r}')
    # Every failure is a ValueError, which pydantic reports as an error of the arguments, naming the field.
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name is not None and (module_name == error.name or module_name.startswith(error.name + '.')):
            raise ValueError(
                f'{name}: no module named {error.name!r}; put the directory that holds it on PYTHONPATH'
            ) from error
        raise ValueError(f'{name}: importing {module_name} failed: {type(error).__name__}: {error}') from error
    except Exception as error:  # the user's module may raise anything while it is imported
        raise ValueError(f'{name}: importing {module_name} failed: {type(error).__name__}: {error}') from error
    missing = object()
    function = getattr(module, attribute, missing)
    if callable(function):
        return cast(Callable[..., Any], function)
    found = 'nothing' if function is missing else type(function).__name__
    raise ValueError(f'{name}: {module_name} has {found} named {attribute!r}, not a function')


@dataclass(config=ConfigDict(extra='forbid'))
class ServeArguments(BackendArguments):
    """Which model `staticlm serve` serves, where, and how many requests it runs and holds at once."""

    _argument_group_name: ClassVar[str] = 'serve'

    model_name_or_path: Annotated[
        str, Field(description='The causal language model: a directory written by save_pretrained, or a Hub id.')
    ]
    host: Annotated[
        str,
        Field(
            description='The address to listen on. The server has no authentication: before you listen on any '
            'other address than 127.0.0.1, put a reverse proxy that authenticates in front of it. On a loopback '
            'address, a request whose Host header names another host is refused.'
        ),
    ] = '127.0.0.1'
    port: Annotated[int, Field(ge=0, le=65535, description='The port to listen on.')] = 8000
    max_running_requests: Annotated[
        int,
        Field(
            ge=1,
            description='Requests generated at once, each on its own thread with its own cache over the one loaded '
            'model. More wait in arrival order. With many clients on the onnx backend, set num_threads 1 and this '
            'to the number of cores. Not with continuous_batching, which decodes on one thread.',
        ),
    ] = 1
    continuous_batching: Annotated[
        bool,
        Field(
            description='backend onnx: decode the rows of all running requests as one batch, one token per step; a '
            'request that arrives joins the batch at the next step and leaves it when it ends. Without it, each '
            "request runs alone on its own thread (max_running_requests). With quantize, a row's scores also depend "
            'on the other rows of the step, since ONNX Runtime scales the activations of the whole batch.'
        ),
    ] = False
    max_batch_size: Annotated[
        int,
        Field(
            ge=1,
            description='continuous_batching: rows decoded at once over all requests (prompts times n); a request '
            'whose rows do not fit waits in arrival order. At least max_client_batch_size.',
        ),
    ] = 32
    max_batch_wait_ms: Annotated[
        float,
        Field(
            ge=0,
            description='continuous_batching: when nothing is running, how long the first request to arrive waits '
            'for others to start with it, in milliseconds. A request that arrives while others run joins them at the '
            'next step without waiting.',
        ),
    ] = 0.0
    max_concurrent_requests: Annotated[
        int,
        Field(
            ge=1,
            description='Requests the server holds at once, running or waiting; it answers 503 to one more. At least '
            'max_running_requests.',
        ),
    ] = 512
    payload_limit: Annotated[
        int,
        Field(
            ge=1,
            description='The largest request body in bytes; a larger one is answered 413 before it is read whole, '
            'which bounds the tokenization time and memory one request can cost.',
        ),
    ] = 2_000_000
    max_client_batch_size: Annotated[
        int,
        Field(ge=1, description='Completions one request may ask for: its prompts times n. More is answered 400.'),
    ] = 32
    preprocess: Annotated[
        str | None,
        Field(
            description='A function of your own, as module:function, called on each prompt before it is tokenized; '
            'it takes the prompt and returns the text to tokenize. The module is imported when the server starts, '
            'so it must be on PYTHONPATH. Unset, the prompt is tokenized as given.'
        ),
    ] = None
    postprocess: Annotated[
        str | None,
        Field(
            description='A function of your own, as module:function, called on each completion after decoding, as '
            "function(prompt, completion) with the request's prompt; it returns the completion's text. Imported as "
            'preprocess is. Unset, the decoded text is returned.'
        ),
    ] = None
    add_start_token: Annotated[
        bool | None,
        Field(
            description='Put the token the tokenizer puts before a text ([CLS] for potion) before every prompt. '
            "Unset, the model's config decides (text_start_token_id in config.json, which staticlm train records); a "
            'model without that record is refused at start: pass true if it was trained with add_special_tokens '
            'true, false if with false.'
        ),
    ] = None
    backend: Annotated[
        BackendName,
        Field(
            description='The StaticLMGenerator backend that runs the model: torch, or onnx, faster on a CPU '
            "(pip install 'staticlm[onnx]')."
        ),
    ] = dataclasses.field(default='torch', kw_only=True)

    def text_processors(self) -> dict[str, Callable[..., str]]:
        """`preprocess` and `postprocess` that are set, imported, as keyword arguments of `StaticLMTextGenerator`."""
        return {
            name: import_function(reference, name)
            for name in ('preprocess', 'postprocess')
            if (reference := getattr(self, name)) is not None
        }

    def __post_init__(self) -> None:
        self.text_processors()
        batching_only = [
            name
            for name in ('max_batch_size', 'max_batch_wait_ms')
            if getattr(self, name) != ServeArguments.__dataclass_fields__[name].default
        ]
        if batching_only and not self.continuous_batching:
            raise ValueError(f'continuous_batching is off, and {batching_only} apply only with it')
        if self.continuous_batching:
            problems = []
            if self.backend != 'onnx':
                problems.append(f'needs backend onnx, got {self.backend}')
            if self.max_running_requests != 1:
                problems.append('max_running_requests is for the engine without it; leave it at 1')
            if self.max_batch_size < self.max_client_batch_size:
                problems.append(
                    f'max_batch_size ({self.max_batch_size}) must be at least max_client_batch_size '
                    f'({self.max_client_batch_size}), or a large request would never fit'
                )
            if problems:
                raise ValueError('continuous_batching: ' + '; '.join(problems))
        if self.max_concurrent_requests < self.max_running_requests:
            raise ValueError(
                f'max_concurrent_requests ({self.max_concurrent_requests}) must be at least max_running_requests '
                f'({self.max_running_requests})'
            )
        super().__post_init__()


@dataclass(config=ConfigDict(extra='forbid'))
class TokenizeArguments:
    """The text file `staticlm tokenize` cuts into blocks, as `staticlm train` cuts a `train_file` or a
    `validation_file`, and where it writes them and its intermediate files."""

    _argument_group_name: ClassVar[str] = 'tokenize'

    text_file: Annotated[
        str,
        Field(
            description=f'Text file to cut, whole, with an extension in {sorted(FILE_BUILDERS)}; local, or an hf:// '
            'path, which is downloaded into cache_dir. The column text is read, or the first column if there is none.'
        ),
    ]
    static_model_name_or_path: Annotated[
        str, Field(description='The static model whose tokenizer cuts the text, as in staticlm train.')
    ]
    output_dir: Annotated[
        str,
        Field(
            description='The token block directory to write, which train_blocks and validation_blocks read. It must '
            'not exist or be empty; it gets the blocks and token_blocks.json only.'
        ),
    ]
    cache_dir: Annotated[
        str,
        Field(
            description='Where the Arrow files and the caches of datasets go, about 15 bytes per token, and the '
            'downloads of the tokenizer and of an hf:// file; put it on a local disk. Neither the datasets cache '
            'nor the Hub cache is written.'
        ),
    ]
    block_size: Annotated[
        int, Field(ge=1, description='Tokens per block: the block_size of the runs that will read the blocks.')
    ]
    static_model_revision: Annotated[str | None, Field(description='Revision of static_model_name_or_path.')] = None
    add_special_tokens: Annotated[
        bool, Field(description='Put the special tokens of the tokenizer around every text, as in staticlm train.')
    ] = True
    append_eos_token: Annotated[
        bool,
        Field(
            description="Put the tokenizer's EOS token after every text, as in staticlm train; recorded in "
            'token_blocks.json.'
        ),
    ] = False
    keep_linebreaks: Annotated[bool, Field(description='Keep the line breaks of a .txt file (one text per line).')] = (
        True
    )
    preprocessing_num_workers: Annotated[
        int | None,
        Field(
            ge=1,
            description='Processes that tokenize and group the texts, as in staticlm train; each cuts its own share '
            'of the texts, so the blocks equal those of a run with the same setting.',
        ),
    ] = None


class ParsedArguments(NamedTuple):
    """What `parse_arguments` returns: the three dataclasses."""

    model_args: ModelArguments
    data_args: DataTrainingArguments
    training_args: StaticLMTrainingArguments


TRAIN_GROUPS: dict[str, type[Any]] = {
    'model': ModelArguments,
    'data': DataTrainingArguments,
    'training': StaticLMTrainingArguments,
}
"""The argument groups of `staticlm train`. An error of a check across a group's arguments names the group by its
key."""
EVAL_GROUPS: dict[str, type[Any]] = {'eval': EvalArguments, 'data': DataArguments}
"""The groups of `staticlm eval`."""
SERVE_GROUPS: dict[str, type[Any]] = {'serve': ServeArguments}
"""The group of `staticlm serve`."""
TOKENIZE_GROUPS: dict[str, type[Any]] = {'tokenize': TokenizeArguments}
"""The group of `staticlm tokenize`."""


class ArgumentsError(ValueError):
    """Every problem found in the given arguments, one per line, each named by its argument, or by its group in
    parentheses for a check across the group's arguments."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__('invalid arguments\n' + '\n'.join(f'  {problem}' for problem in problems))
        self.problems = problems


def argument_parser(
    dataclass_types: Iterable[type[Any]], prog: str | None = None, usage: str = '%(prog)s [CONFIG] [--flag value ...]'
) -> HfArgumentParser:
    """`HfArgumentParser` over the groups, with the `description` of each pydantic field as its help, the defaults
    and the usage `usage`, formatted by rich-argparse. A group whose class sets
    `_argument_group_name` gets its own heading.

    Build the parser of argument groups with this function. `HfArgumentParser` reads a field's help from
    `metadata['help']` only, and rewrites `dataclasses.Field.type` in place (`dict | str | None` to `str`,
    `Annotated[...]` to the bare type), also on the fields that `TrainingArguments` and a pydantic dataclass share
    with their subclasses; this function sets the types back once the parser is built. A subclass defined after a
    plain `HfArgumentParser` has run would inherit the rewritten types and lose their constraints.
    """
    types = list(dataclass_types)
    try:
        parser = HfArgumentParser(
            [DataClassType(cls) for cls in types],
            prog=prog,
            # Unset, argparse lists all the flags of the groups in the usage line.
            usage=usage,
            formatter_class=_HelpFormatter,
        )
    finally:
        for cls in types:
            _declare_types(cls)
    descriptions = {
        name: info.description
        for cls in types
        for name, info in getattr(cls, '__pydantic_fields__', {}).items()
        if info.description
    }
    for action in parser._actions:
        if action.dest in descriptions:
            action.help = descriptions[action.dest]
    return parser


def _declare_types(cls: type[Any]) -> None:
    """Set every `dataclasses.Field.type` of `cls` back to its annotation, which no `HfArgumentParser` rewrites, so
    that a `TypeAdapter` validates the declared types whichever parsers were built before."""
    hints = typing.get_type_hints(cls, include_extras=True)
    for f in dataclasses.fields(cls):
        f.type = hints[f.name]


def _field_names(cls: type[Any]) -> set[str]:
    return {f.name for f in dataclasses.fields(cls) if f.init}


def read_arguments(parser: HfArgumentParser, argv: list[str]) -> dict[str, Any]:
    """Read `[CONFIG] [--flag value ...]` into one mapping from argument name to value, for
    `validate_arguments`.

    `CONFIG` is a flat YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`) mapping from argument name to
    value, read by its suffix. Flags override its values. A file that cannot be read or parsed or holds no mapping,
    and a key that is no field of the parser's dataclasses, are an `ArgumentsError`; argparse exits on an unknown or
    malformed flag.

    Returns:
        The arguments as given, without the defaults.
    """
    suffix = Path(argv[0]).suffix if argv else ''
    config_file = argv[0] if suffix in CONFIG_FILE_LOADERS else None
    given: dict[str, Any] = {}
    if config_file is not None:
        try:
            given = CONFIG_FILE_LOADERS[suffix](Path(config_file).read_text(encoding='utf-8'))
        except OSError as error:
            raise ArgumentsError([f'{config_file}: cannot read it: {error}']) from error
        except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as error:
            raise ArgumentsError([f'{config_file}: cannot parse it: {error}']) from error
        if not isinstance(given, dict):
            raise ArgumentsError([f'{config_file}: must hold a mapping of argument names to values'])
        known = set().union(*(_field_names(cls) for cls in parser.dataclass_types))
        unknown = sorted(given.keys() - known)
        if unknown:
            raise ArgumentsError([_unknown(key, known) for key in unknown])
        argv = argv[1:]
    if not {'-h', '--help'} & set(argv):
        # The flags must come out of argparse alone, so that the file's values only yield to flags actually given.
        for action in parser._actions:
            action.default, action.required = argparse.SUPPRESS, False
    return given | vars(parser.parse_args(argv))


def _unknown(key: str, known: set[str]) -> str:
    # A high cutoff, so that an argument of the other command gets no unrelated suggestion.
    near = difflib.get_close_matches(key, known, n=1, cutoff=0.8)
    return f'{key}: unknown argument' + (f'; did you mean {near[0]}?' if near else '')


def validate_arguments(groups: Mapping[str, type[Any]], given: Mapping[str, Any]) -> list[Any]:
    """Build each group's dataclass from the given values of its fields, with pydantic in its lax mode (a YAML
    `'1e-3'` is the float 0.001, `'false'` the bool `False`), and run its `__post_init__`. A bool given for an int or
    a float, which the lax mode would read as 1 or 0, is an error.

    Raises:
        ArgumentsError: Every problem of every group. A group's `__post_init__` runs only once its fields are valid.
        AssertionError: An assertion in a `__post_init__` failed, a bug rather than a wrong argument.
    """
    built, problems = [], []
    for group, cls in groups.items():
        names = _field_names(cls)
        values = {name: value for name, value in given.items() if name in names}
        _declare_types(cls)
        hints = typing.get_type_hints(cls)
        booleans = [
            f'{name}: a bool is not a number (got {value!r})'
            for name, value in values.items()
            if _bool_for_number(hints[name], value)
        ]
        if booleans:
            problems += booleans
            continue
        try:
            built.append(TypeAdapter(cls).validate_python(values))
        except ValidationError as error:
            details = error.errors(include_url=False)
            for detail in details:
                if detail['type'] == 'assertion_error':
                    raise detail['ctx']['error'] from error
            problems += [_problem(group, detail) for detail in details]
    if problems:
        raise ArgumentsError(problems)
    return built


def _bool_for_number(hint: Any, value: Any) -> bool:
    """Whether `value` holds a bool where `hint`, an int, a float, a list of either or their `| None` forms, wants a
    number."""
    args = [arg for arg in typing.get_args(hint) if arg is not type(None)]
    if typing.get_origin(hint) in (typing.Union, UnionType) and len(args) == 1:
        hint = args[0]
    if typing.get_origin(hint) is list:
        return isinstance(value, list) and any(_bool_for_number(typing.get_args(hint)[0], item) for item in value)
    return hint in (int, float) and isinstance(value, bool)


def _problem(group: str, details: ErrorDetails) -> str:
    where = '.'.join(str(part) for part in details['loc']) or f'({group})'
    raised = details.get('ctx', {}).get('error')  # what a __post_init__ raised
    if raised is not None:
        return f'{where}: {raised}'
    if details['type'] == 'missing':
        return f'{where}: {details["msg"]}'
    return f'{where}: {details["msg"]} (got {details["input"]!r})'


def parse_arguments(
    argv: list[str], groups: Mapping[str, type[Any]] = TRAIN_GROUPS, prog: str | None = None
) -> ParsedArguments:
    """Parse `[CONFIG] [--flag value ...]` into the three argument dataclasses of `staticlm train`, as
    `read_arguments` reads them and `validate_arguments` builds them. `groups` can replace a group by a subclass;
    `prog` names the command in the help."""
    given = read_arguments(argument_parser(groups.values(), prog), argv)
    if 'global_batch_size' in given and 'per_device_train_batch_size' in given:
        raise ArgumentsError(['(training): set global_batch_size or per_device_train_batch_size, not both'])
    model_args, data_args, training_args = validate_arguments(groups, given)
    return ParsedArguments(model_args, data_args, training_args)


def parse_eval_arguments(
    argv: list[str],
    groups: Mapping[str, type[Any]] = EVAL_GROUPS,
    generation_arguments: Iterable[str] = GENERATION_ARGUMENTS,
    prog: str | None = None,
) -> tuple[EvalArguments, DataArguments]:
    """Parse `[CONFIG] [--flag value ...]` into `EvalArguments` and `DataArguments`, as `parse_arguments` does
    for `staticlm train`.

    Setting one of `generation_arguments` without `evaluator_name_or_path` is an error, since nothing would be
    generated, and so is setting one of `NOT_FOR_BACKENDS` with `backend`, or data without
    `DataArguments.dataset_name`, `DataArguments.validation_file` or `DataArguments.validation_blocks`.
    """
    given = read_arguments(argument_parser(groups.values(), prog), argv)
    problems = []
    unused = [name for name in generation_arguments if name in given]
    if unused and given.get('evaluator_name_or_path') is None:
        problems.append(f'(eval): {unused} only apply to generation, which needs evaluator_name_or_path')
    not_for_backend = [name for name in NOT_FOR_BACKENDS if name in given]
    if not_for_backend and given.get('backend') is not None:
        problems.append(f'(eval): {not_for_backend} do not apply with backend, which scores the blocks alone')
    if all(given.get(name) is None for name in ('dataset_name', 'validation_file', 'validation_blocks')):
        problems.append('(data): set dataset_name, validation_file or validation_blocks')
    if problems:
        raise ArgumentsError(problems)
    args, data_args = validate_arguments(groups, given)
    return args, data_args


def parse_serve_arguments(
    argv: list[str], groups: Mapping[str, type[Any]] = SERVE_GROUPS, prog: str | None = None
) -> ServeArguments:
    """Parse `[MODEL | CONFIG] [--flag value ...]` into `ServeArguments`, as `parse_arguments` does for
    `staticlm train`. A first argument that is neither a flag nor a config file, by its suffix, is the model."""
    if argv and not argv[0].startswith('-') and Path(argv[0]).suffix not in CONFIG_FILE_LOADERS:
        argv = ['--model_name_or_path', *argv]
    parser = argument_parser(groups.values(), prog, usage='%(prog)s [MODEL | CONFIG] [--flag value ...]')
    (args,) = validate_arguments(groups, read_arguments(parser, argv))
    return args


def parse_tokenize_arguments(
    argv: list[str], groups: Mapping[str, type[Any]] = TOKENIZE_GROUPS, prog: str | None = None
) -> TokenizeArguments:
    """Parse `[CONFIG] [--flag value ...]` into `TokenizeArguments`, as `parse_arguments` does for `staticlm train`."""
    (args,) = validate_arguments(groups, read_arguments(argument_parser(groups.values(), prog), argv))
    return args


def eval_log_level(args: EvalArguments) -> int:
    """The `logging` level of `args.log_level`: info for passive, as `TrainingArguments` has on the main process."""
    level = trainer_log_levels[args.log_level]
    return logging.INFO if level == -1 else level


def config_schema(groups: Mapping[str, type[Any]], title: str) -> dict[str, Any]:
    """The JSON Schema of a config file of `groups`: one flat mapping of their fields, no other key, each field with
    its type, default and description (a `TrainingArguments` field's help).

    No field is required, since flags can give the ones a file leaves out. The schema checks the types strictly: a
    value that `validate_arguments` converts, such as the YAML string `'1e-3'` for a float, fails it.
    """
    properties: dict[str, Any] = {}
    definitions: dict[str, Any] = {}
    for cls in groups.values():
        _declare_types(cls)
        schema = TypeAdapter(cls).json_schema()
        helps: dict[str, str] = {f.name: f.metadata['help'] for f in dataclasses.fields(cls) if 'help' in f.metadata}
        for f in dataclasses.fields(cls):
            if f.name in schema['properties'] and f.default_factory is not dataclasses.MISSING:
                # pydantic leaves out a default that a factory makes.
                schema['properties'][f.name].setdefault('default', to_jsonable_python(f.default_factory()))
        for name, field_schema in schema['properties'].items():
            if 'description' not in field_schema and name in helps:
                # argparse formats the help with %, so a literal % is written %%.
                field_schema['description'] = helps[name].replace('%%', '%')
            properties[name] = field_schema
        definitions |= schema.get('$defs', {})
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        'title': title,
        'type': 'object',
        'properties': properties,
        'additionalProperties': False,
        '$defs': definitions,
    }
