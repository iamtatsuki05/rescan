"""The code in the docs runs, and the Japanese pages carry the code of the English ones.

Each English page's Python blocks run in order as one script, as a reader runs them, in a new process in a temporary
directory, offline, on a tiny local model2vec model in place of the Hub model they name. The paths a page reads as the
output of an earlier training run (`outputs/lm_baseline`, ...) hold untrained models of the same kind, written by
`STAND_INS`; `REWRITES` replaces the downloads of a block with local files. Every `staticlm train` and
`staticlm eval` line of a shell block goes through the command's own argument parsing, config file included, without
training, and so does every `staticlm serve` line, without serving; `staticlm schema` lines print their schema. A block or line that cannot run here is listed in `SKIPPED`,
with the reason, and shows in the report as a skip.

The checks fail closed: a fence whose info string is not in `INFO_STRINGS`, a shell line that names staticlm but is
neither a command checked here nor in `OTHER_LINES`, and a page outside api/ without its Japanese twin are failures,
so that code in a new form cannot pass unrun.
"""

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from staticlm.cli import main
from staticlm.cli.arguments import (
    parse_arguments,
    parse_eval_arguments,
    parse_serve_arguments,
    parse_tokenize_arguments,
)
from tests.text_configs import SMALL_GPT2
from tests.text_data import save_tokenizer

DOCS = Path(__file__).resolve().parents[1] / 'docs'
REPOSITORY = DOCS.parent
PAGES = sorted(path.relative_to(DOCS / 'en').as_posix() for path in (DOCS / 'en').rglob('*.md'))
HUB_MODEL = 'minishlab/potion-base-8M'
# A fence of backticks or tildes, which may be indented, as in a list item; its code is indented as much.
FENCE = re.compile(r'^([ \t]*)(`{3,}|~{3,})([^\n]*)\n(.*?)^\1\2[ \t]*$', re.MULTILINE | re.DOTALL)
CODE = ('python', 'bash', 'yaml', 'json', 'toml')
"""The languages of code blocks; a block without one holds a diagram or a sketch in words, which the Japanese
pages translate."""
INFO_STRINGS = {*CODE, '', '{toctree}', '{eval-rst}'}
"""Every info string a fence of the docs may have. Another one (`py`, `sh`, `{code-block} python`, ...) is a
failure until this test runs or compares such blocks."""
OTHER_LINES = re.compile(r'(pip install|git clone|cd|export [A-Z_]+=\S*)(\s|$)')
"""Shell lines that name staticlm without running its command: installing, cloning, setting a variable."""

SKIPPED = {
    ('quickstart.md', 'staticlm train path/to/train.yaml'): 'a placeholder for the reader’s own config file',
    ('guides/configuration.md', 'staticlm train [CONFIG] [--flag value ...]'): 'the syntax of the command',
    ('guides/distributed.md', 'staticlm train path/to/tensor_parallel.yaml'): (
        'a placeholder for the reader’s own config, with a llama or lfm2 model and parallelism_config'
    ),
    ('guides/distributed.md', '--deepspeed examples/config/train/ds_config/ds_zero1.json'): (
        'needs DeepSpeed (Linux with CUDA), without which the flag is an error by design'
    ),
    ('guides/training.md', 'build_trainer(parse_arguments('): 'downloads WikiText-103 and trains for 1,000 steps',
    ('guides/extending.md', "INPUT_EMBEDDINGS['mine']"): 'MyInput stands for a module of the reader',
    ('guides/extending.md', "OUTPUT_EMBEDDINGS['scaled']"): 'ScaledOutput stands for a module of the reader',
    ('guides/extending.md', "GENERATION_BACKENDS['openvino']"): 'OpenVINOBackend stands for a class of the reader',
    ('guides/serving.md', '--postprocess staticlm.truecasing:restore_case'): 'needs the truecase extra',
    ('guides/generation.md', 'from staticlm.truecasing import restore_case'): 'needs the truecase extra',
    ('guides/serving.md', '--preprocess my_processors:as_question'): (
        'imports my_processors, a module of the reader that the page shows but does not write'
    ),
}
"""(page, a text that occurs in exactly one of its blocks or command lines) to why it does not run here."""

NEEDS = {'guides/generation.md': ('onnx', 'onnxruntime', 'onnxscript')}
"""Packages a page's Python blocks need beyond the dev group, by page: without them the page skips."""


def fences(page: Path) -> list[tuple[str, str]]:
    """Every fenced block of `page`, as (info string, code), in order."""
    return [(m[3].strip(), textwrap.dedent(m[4])) for m in FENCE.finditer(page.read_text())]


def blocks(page: Path) -> list[tuple[str, str]]:
    """The fenced code blocks of `page` in one of the languages `CODE`, as (language, code), in order."""
    return [(info, code) for info, code in fences(page) if info in CODE]


def shell_lines(code: str) -> list[str]:
    """The lines of a shell block with their continuations joined."""
    return code.replace('\\\n', ' ').splitlines()


def skip_reason(page: str, code: str) -> str | None:
    return next((reason for (where, text), reason in SKIPPED.items() if where == page and text in code), None)


def without_comments(language: str, code: str) -> str:
    """The code a reader runs: the Japanese pages translate the comments."""
    if language == 'python':
        return ast.dump(ast.parse(code))
    lines = (re.sub(r'(^|\s)#.*$', '', line).rstrip() for line in code.splitlines())
    return '\n'.join(line for line in lines if line)


def command_lines(code: str) -> list[list[str]]:
    """The `staticlm ...` commands of a shell block, as argv after `staticlm`, also when a launcher runs them."""
    commands = []
    for line in shell_lines(code):
        words = shlex.split(line, comments=True)
        if words and (words[0] == 'staticlm' or words[0] in ('torchrun', 'accelerate')) and 'staticlm' in words:
            commands.append(words[words.index('staticlm') + 1 :])
    return commands


def unchecked_lines(code: str) -> list[str]:
    """The lines of a shell block that name staticlm but are neither a command `command_lines` returns nor one of
    `OTHER_LINES`, such as `uv run staticlm ...` or `python -m staticlm ...`."""
    lines = []
    for line in shell_lines(code):
        words = shlex.split(line, comments=True)
        named = any('staticlm' in word for word in words)
        checked = words[:1] == ['staticlm'] or (words[:1] in (['torchrun'], ['accelerate']) and 'staticlm' in words)
        if named and not checked and not OTHER_LINES.match(' '.join(words)):
            lines.append(line)
    return lines


def tiny_static_model(directory: Path) -> None:
    """A model2vec model of 40 random rows of width 8 with a word-level tokenizer, the stand-in for HUB_MODEL."""
    directory.mkdir(parents=True)
    rows = np.random.default_rng(0).standard_normal((40, 8)).astype(np.float32)
    save_file({'embeddings': rows}, directory / 'model.safetensors')
    save_tokenizer(directory, 40)


def causal_model(static_model: Path, directory: Path) -> None:
    from transformers import AutoTokenizer

    from staticlm import StaticLMForCausalLM

    model = StaticLMForCausalLM.from_model2vec(str(static_model), text_config=SMALL_GPT2)
    tokenizer = AutoTokenizer.from_pretrained(static_model)
    # As staticlm train records it for texts that began with [CLS], as the pages' trained models did.
    model.config.text_start_token_id = tokenizer.cls_token_id
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def masked_model(static_model: Path, directory: Path) -> None:
    from transformers import AutoTokenizer

    from staticlm import StaticLMForMaskedLM

    bert = {
        'model_type': 'bert',
        'hidden_size': 32,
        'num_hidden_layers': 1,
        'num_attention_heads': 4,
        'intermediate_size': 64,
        'vocab_size': 1,
        'hidden_dropout_prob': 0.0,
        'attention_probs_dropout_prob': 0.0,
    }
    StaticLMForMaskedLM.from_model2vec(str(static_model), text_config=bert).save_pretrained(directory)
    AutoTokenizer.from_pretrained(static_model).save_pretrained(directory)


def exported_causal_model(static_model: Path, directory: Path) -> None:
    from staticlm import export_onnx_model

    causal_model(static_model, directory)
    export_onnx_model(str(directory))  # the page loads the onnx backend before it shows the export


def validation_text(static_model: Path, path: Path) -> None:
    """Text for the evaluation from Python: 300 lines of 12 words, 3,600 tokens, 7 blocks of 512."""
    del static_model
    path.write_text(''.join(' '.join(f'w{(i * 7 + j) % 30}' for j in range(12)) + '\n' for i in range(300)))


STAND_INS: dict[str, dict[str, Callable[[Path, Path], None]]] = {
    'quickstart.md': {'outputs/lm_baseline': causal_model},
    'guides/training.md': {
        'outputs/lm_baseline': causal_model,
        'outputs/mlm_static': masked_model,
        'valid.txt': validation_text,
    },
    'guides/generation.md': {'path/to/model': exported_causal_model, 'held_out.txt': validation_text},
}
"""Per page, the paths it reads as the output of a training run or as data, and what writes them."""

REWRITES = {
    'guides/training.md': {
        "dataset_name='Salesforce/wikitext', dataset_config_name='wikitext-103-raw-v1'": "validation_file='valid.txt'",
        "dataset_name='Salesforce/wikitext',\n    dataset_config_name='wikitext-103-raw-v1',": (
            "validation_file='valid.txt',"
        ),
    },
    'conceptual/architecture.md': {
        'config = StaticLMConfig.from_dict(static.config': (
            'from staticlm import StaticLMConfig, StaticLMForCausalLM\n'
            f"static = StaticLMForCausalLM.from_model2vec({HUB_MODEL!r}, input_embedding='static')\n"
            'config = StaticLMConfig.from_dict(static.config'
        ),
    },
}
"""Per page, text of its Python blocks to replace before they run: WikiText-103 by a local file, and the trained
model a fragment names by one built from the table. Each text must occur in the page."""


@pytest.mark.parametrize('page', PAGES)
def test_the_japanese_page_has_the_code_of_the_english_one(page: str) -> None:
    if page.startswith('api/'):
        pytest.skip('the Japanese site links to the English API pages')
    assert (DOCS / 'ja' / page).exists(), f'docs/en/{page} has no Japanese page'
    english, japanese = blocks(DOCS / 'en' / page), blocks(DOCS / 'ja' / page)

    assert [(language, without_comments(language, code)) for language, code in japanese] == [
        (language, without_comments(language, code)) for language, code in english
    ]


@pytest.mark.parametrize('page', PAGES)
def test_the_python_blocks_run(page: str, tmp_path: Path) -> None:
    python = [code for language, code in blocks(DOCS / 'en' / page) if language == 'python']
    runnable = [code for code in python if skip_reason(page, code) is None]
    if not runnable:
        pytest.skip('every Python block is in SKIPPED' if python else 'no Python block')
    for module in NEEDS.get(page, ()):
        pytest.importorskip(module, reason=f'{page} needs {module}: uv sync --extra onnx')
    static_model = tmp_path / 'static_model'
    tiny_static_model(static_model)
    for path, write in STAND_INS.get(page, {}).items():
        write(static_model, tmp_path / path)

    # One script of the page's blocks, run in a new process: the blocks share their names, as on the page, and what
    # they register or import stays out of the test process.
    script = '\n'.join(runnable)
    for text, replacement in REWRITES.get(page, {}).items():
        assert text in script, f'{page}: {text!r} of REWRITES is not in its blocks'
        script = script.replace(text, replacement)
    (tmp_path / 'page.py').write_text(script.replace(repr(HUB_MODEL), repr(str(static_model))))
    env = os.environ | {'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
    command = [sys.executable, str(tmp_path / 'page.py')]
    run = subprocess.run(command, check=False, cwd=tmp_path, env=env, capture_output=True, text=True)

    assert run.returncode == 0, f'{page}:\n{run.stderr[-3000:]}'


COMMANDS = [
    (page, argv)
    for page in PAGES
    for language, code in blocks(DOCS / 'en' / page)
    if language == 'bash'
    for argv in command_lines(code)
]


@pytest.mark.parametrize(('page', 'argv'), COMMANDS, ids=[f'{page}: {" ".join(argv)}' for page, argv in COMMANDS])
def test_the_staticlm_command_lines_parse(
    page: str, argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reason = skip_reason(page, ' '.join(['staticlm', *argv]))
    if reason is not None:
        pytest.skip(reason)
    monkeypatch.chdir(REPOSITORY)  # the commands name examples/config/... from the repository root
    command, args = argv[0], argv[1 : argv.index('>') if '>' in argv else None]
    if command == 'train':
        # The shipped configs train in bf16 on a GPU, which TrainingArguments refuses on a machine without one, such
        # as CI's; these flags come after the page's, as tests/test_configs.py passes them.
        parse_arguments([*args, '--bf16', 'false', '--use_cpu', 'true'])
    elif command == 'eval':
        parse_eval_arguments(args)
    elif command == 'serve':
        parse_serve_arguments(args)  # parsed, not started
    elif command == 'tokenize':
        parse_tokenize_arguments(args)  # parsed, not run
    else:
        main([command, *args])
        assert json.loads(capsys.readouterr().out)['type'] == 'object'


@pytest.mark.parametrize(('page', 'text'), list(SKIPPED), ids=[f'{page}: {text}' for page, text in SKIPPED])
def test_skipped(page: str, text: str) -> None:
    """Report each skipped block or line with its reason, after checking that it still names exactly one: a skip
    that matches nothing, or two blocks, would hide a block that changed."""
    found = [code for _, code in blocks(DOCS / 'en' / page) if text in code.replace('\\\n', ' ')]
    assert len(found) == 1, f'{text!r} is in {len(found)} blocks of {page}'
    pytest.skip(SKIPPED[page, text])


ALL_PAGES = sorted((DOCS / 'en').rglob('*.md')) + sorted((DOCS / 'ja').rglob('*.md'))


def test_every_fence_is_one_this_test_reads() -> None:
    unknown = [
        f'{page.relative_to(DOCS)}: {info!r}'
        for page in ALL_PAGES
        for info, _ in fences(page)
        if info not in INFO_STRINGS
    ]
    assert not unknown, f'fences this test neither runs nor compares: {unknown}'


def test_every_shell_line_that_names_staticlm_is_checked() -> None:
    unchecked = [
        f'docs/en/{page}: {line}'
        for page in PAGES
        for language, code in blocks(DOCS / 'en' / page)
        if language == 'bash'
        for line in unchecked_lines(code)
    ]
    assert not unchecked, f'shell lines that name staticlm and are not checked: {unchecked}'
