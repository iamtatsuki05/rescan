"""`StaticLMTextGenerator`: text in, text out, with processing of the user's own before tokenizing and after
decoding."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from transformers import AutoTokenizer, BertTokenizer, PreTrainedTokenizerBase

from staticlm import StaticLMGenerator, StaticLMTextGenerator
from staticlm.special_tokens import text_boundary_tokens
from tests import text_processors, tokenizer_families
from tests.backend.models import V, save_model
from tests.text_data import save_tokenizer

PROMPTS = ['w1 w2 w3', 'w4 w5', 'w6 w7 w8', 'w10']
BACKENDS = ['torch', 'onnx']


def _needs(backend: str) -> None:
    if backend == 'onnx':
        pytest.importorskip('onnxruntime')
        pytest.importorskip('onnxscript')


@pytest.fixture
def model(tmp_path: Path) -> Path:
    save_model(tmp_path)
    save_tokenizer(tmp_path, V)
    return tmp_path


def _guide(path: Path, prompt: str, max_new_tokens: int, backend: str = 'torch', **settings: Any) -> tuple[Any, str]:
    """The new tokens and the text that the generation guide's tokenizer and `generate` calls give for `prompt`: what
    `staticlm serve` returned as a choice's text before `StaticLMTextGenerator`."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    generator = StaticLMGenerator.from_pretrained(str(path), backend=backend)
    ids = np.array([[tokenizer.cls_token_id, *tokenizer(prompt, add_special_tokens=False)['input_ids']]])
    new = generator.generate(ids, max_new_tokens=max_new_tokens, **settings)[0, ids.shape[1] :].tolist()
    ends = set(generator.end_ids(settings.get('eos_token_id')).tolist())
    if any(token in ends for token in new):
        new = new[: next(i for i, token in enumerate(new) if token in ends)]
    before, whole = tokenizer.batch_decode([ids[0].tolist(), ids[0].tolist() + new], skip_special_tokens=True)
    assert whole.startswith(before)
    return new, whole[len(before) :]


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize(
    'settings', [{}, {'do_sample': True, 'temperature': 0.8, 'top_k': 5, 'seed': 3}], ids=['greedy', 'sampled']
)
def test_without_processors_the_text_is_that_of_the_guide(model: Path, backend: str, settings: dict[str, Any]) -> None:
    _needs(backend)
    text_generator = StaticLMTextGenerator.from_pretrained(str(model), backend=backend)

    texts = [text_generator(prompt, max_new_tokens=12, **settings)[0] for prompt in PROMPTS]

    assert texts == [_guide(model, prompt, 12, backend, **settings)[1] for prompt in PROMPTS]
    tokenizer = AutoTokenizer.from_pretrained(model)
    assert text_generator.encode(PROMPTS) == [
        [2, *ids] for ids in tokenizer(PROMPTS, add_special_tokens=False)['input_ids']
    ]


def test_a_list_of_prompts_gives_one_completion_each_in_order(model: Path) -> None:
    text_generator = StaticLMTextGenerator.from_pretrained(str(model))

    assert text_generator(PROMPTS, max_new_tokens=6) == [text_generator(p, max_new_tokens=6)[0] for p in PROMPTS]


def test_the_text_stops_before_the_end_token(tmp_path: Path) -> None:
    save_model(tmp_path)
    save_tokenizer(tmp_path, V)
    free, _ = _guide(tmp_path, PROMPTS[0], 20)
    eos = free[3]
    text_generator = StaticLMTextGenerator.from_pretrained(str(tmp_path))

    text = text_generator(PROMPTS[0], max_new_tokens=20, eos_token_id=eos)[0]

    assert text == _guide(tmp_path, PROMPTS[0], 20, eos_token_id=eos)[1]
    assert len(text.split()) == free.index(eos)


def test_word_pieces_join_the_prompt_as_in_the_decoded_whole(tmp_path: Path) -> None:
    save_model(tmp_path)
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'the', 'history', 'of'] + [f'##p{i}' for i in range(V - 8)]
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(tmp_path)
    text_generator = StaticLMTextGenerator.from_pretrained(str(tmp_path))

    text = text_generator('the history of', max_new_tokens=8)[0]

    assert text == _guide(tmp_path, 'the history of', 8)[1]
    assert '##' not in text


@pytest.mark.parametrize('backend', BACKENDS)
def test_preprocess_runs_before_the_tokenizer_and_postprocess_after_decoding(model: Path, backend: str) -> None:
    _needs(backend)
    calls: list[tuple[str, ...]] = []

    def preprocess(prompt: str) -> str:
        calls.append(('preprocess', prompt))
        return text_processors.add_a_word(prompt)

    def postprocess(prompt: str, completion: str) -> str:
        calls.append(('postprocess', prompt, completion))
        return text_processors.tag(prompt, completion)

    text_generator = StaticLMTextGenerator.from_pretrained(
        str(model), backend=backend, preprocess=preprocess, postprocess=postprocess
    )

    texts = text_generator(PROMPTS[:2], max_new_tokens=6)

    # The model continues the preprocessed prompt; postprocess gets the prompt as given and that continuation.
    plain = [_guide(model, text_processors.add_a_word(prompt), 6, backend)[1] for prompt in PROMPTS[:2]]
    assert texts == [f'[{prompt}]{text.upper()}' for prompt, text in zip(PROMPTS[:2], plain)]
    assert calls == [
        ('preprocess', PROMPTS[0]),
        ('preprocess', PROMPTS[1]),
        ('postprocess', PROMPTS[0], plain[0]),
        ('postprocess', PROMPTS[1], plain[1]),
    ]


@pytest.mark.parametrize(
    ('hook', 'match'),
    [
        ('preprocess', 'preprocess a_number returned int; it must return the text as a str'),
        ('postprocess', r'postprocess .*<lambda> returned NoneType; it must return the text as a str'),
    ],
)
def test_a_processor_that_returns_no_text_is_a_type_error_that_names_it(model: Path, hook: str, match: str) -> None:
    processors: dict[str, Any] = {
        hook: text_processors.a_number if hook == 'preprocess' else lambda prompt, completion: None
    }
    text_generator = StaticLMTextGenerator.from_pretrained(str(model), **processors)

    with pytest.raises(TypeError, match=match):
        text_generator(PROMPTS[0], max_new_tokens=2)


def _text_generator(tokenizer: PreTrainedTokenizerBase, add_start_token: bool | None, **record: Any) -> Any:
    generator = SimpleNamespace(config=SimpleNamespace(**record))
    return StaticLMTextGenerator(cast(StaticLMGenerator, generator), tokenizer, add_start_token=add_start_token)


@pytest.mark.parametrize('family', tokenizer_families.FAMILIES)
def test_with_add_start_token_a_prompt_begins_as_a_training_text_begins(tmp_path: Path, family: str) -> None:
    tokenizer = tokenizer_families.save(family, tmp_path)
    if text_boundary_tokens(tokenizer).start is None:
        with pytest.raises(ValueError, match='puts no token before a text'):
            _text_generator(tokenizer, True)
        return

    trained = tokenizer('w1 w2')['input_ids']
    end = text_boundary_tokens(tokenizer).end

    # The ids of a training text, less the end token: [CLS] or a BOS first.
    assert _text_generator(tokenizer, True).encode(['w1 w2']) == [trained if end is None else trained[:-1]]


@pytest.mark.parametrize(
    ('record', 'add_start_token', 'start'),
    [({'text_start_token_id': 2}, None, [2]), ({'text_start_token_id': None}, None, []), ({}, False, [])]
    + [({'text_start_token_id': 2}, False, []), ({'text_start_token_id': None}, True, [2])],
)
def test_the_recorded_start_decides_unless_add_start_token_is_given(
    tmp_path: Path, record: dict[str, Any], add_start_token: bool | None, start: list[int]
) -> None:
    tokenizer = tokenizer_families.save('bert', tmp_path)

    assert _text_generator(tokenizer, add_start_token, **record).encode(['w1']) == [[*start, 6]]


def test_a_model_without_the_record_is_refused_and_told_what_to_pass(tmp_path: Path) -> None:
    tokenizer = tokenizer_families.save('bert', tmp_path)

    with pytest.raises(ValueError, match='config records no text_start_token_id.*pass add_start_token true'):
        _text_generator(tokenizer, None)
