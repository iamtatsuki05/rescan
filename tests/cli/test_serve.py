"""`staticlm serve`'s API, run in process without a socket. They need the serve extra; the arguments' tests are in
test_serve_arguments.py."""

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip('fastapi', reason='needs the serve extra: uv sync --extra serve')

import httpx
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from staticlm import export_onnx_model
from staticlm.cli import main
from staticlm.cli.arguments import ServeArguments
from staticlm.cli.serve import MIN_TEMPERATURE, UNSUPPORTED_FIELDS, build_app
from staticlm.generator import StaticLMGenerator
from tests.backend.models import MAX_POSITIONS, V, save_model
from tests.text_data import save_tokenizer

PROMPT_FORM = 'must be a non-empty string or a non-empty list of them; token ids are not supported'
PROMPTS = ['w1 w2 w3', 'w4 w5', 'w6 w7 w8 w9', 'w10']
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


def _app(path: Path, backend: str = 'torch', generator: StaticLMGenerator | None = None, **fields: Any) -> Any:
    args = ServeArguments(model_name_or_path=str(path), backend=backend, **fields)
    generator = generator or StaticLMGenerator.from_pretrained(str(path), backend=backend)
    return build_app(generator, AutoTokenizer.from_pretrained(path), args)


def _client(app: Any) -> TestClient:
    """A client whose requests name localhost, which a server on 127.0.0.1 answers."""
    return TestClient(app, base_url='http://localhost')


def _expected(path: Path, prompt: str, max_new_tokens: int, backend: str = 'torch', **settings: Any) -> str:
    """What `StaticLMGenerator.generate` adds to the text of `prompt`, tokenized as the generation guide does:
    [CLS], as every training text begins, then the prompt's tokens."""
    tokenizer = AutoTokenizer.from_pretrained(path)
    ids = np.array([[tokenizer.cls_token_id, *tokenizer(prompt, add_special_tokens=False)['input_ids']]])
    generator = StaticLMGenerator.from_pretrained(str(path), backend=backend)
    out = generator.generate(ids, max_new_tokens=max_new_tokens, **settings)
    before, whole = tokenizer.batch_decode([ids[0].tolist(), out[0].tolist()], skip_special_tokens=True)
    assert whole.startswith(before)
    return whole[len(before) :]


def test_health_and_models(model: Path) -> None:
    client = _client(_app(model))

    assert client.get('/health').json() == {'status': 'ok'}
    models = client.get('/v1/models').json()
    assert models['object'] == 'list'
    assert [(m['id'], m['object']) for m in models['data']] == [(str(model), 'model')]


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize(
    ('request_settings', 'generate_settings'),
    [
        ({}, {}),
        ({'temperature': 0}, {'do_sample': False}),
        ({'temperature': 0.8, 'top_k': 5, 'seed': 3}, {'do_sample': True, 'temperature': 0.8, 'top_k': 5, 'seed': 3}),
        ({'top_p': 0.9, 'seed': 4}, {'do_sample': True, 'top_p': 0.9, 'seed': 4}),
    ],
    ids=['default', 'greedy', 'temperature and top_k', 'top_p'],
)
def test_a_completion_has_the_tokens_of_generate(
    model: Path, backend: str, request_settings: dict[str, Any], generate_settings: dict[str, Any]
) -> None:
    _needs(backend)
    client = _client(_app(model, backend))

    response = client.post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 12, **request_settings})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body['object'] == 'text_completion'
    assert body['model'] == str(model)
    assert body['choices'] == [
        {
            'index': 0,
            'text': _expected(model, PROMPTS[0], 12, backend, **generate_settings),
            'finish_reason': 'length',
            'logprobs': None,
        }
    ]
    # The prompt's 3 tokens and the [CLS] before them.
    assert body['usage'] == {'prompt_tokens': 4, 'completion_tokens': 12, 'total_tokens': 16}


def test_a_completion_stops_at_the_end_token(tmp_path: Path) -> None:
    save_model(tmp_path / 'free')
    save_tokenizer(tmp_path / 'free', V)
    free = _client(_app(tmp_path / 'free')).post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 20})
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / 'free')
    words = free.json()['choices'][0]['text'].split()
    eos = tokenizer.convert_tokens_to_ids(words[3])
    first = words.index(words[3])
    save_model(tmp_path / 'eos', eos_token_id=eos)
    save_tokenizer(tmp_path / 'eos', V)

    body = _client(_app(tmp_path / 'eos')).post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 20})

    assert body.json()['choices'][0]['text'] == ' ' + ' '.join(words[:first])
    assert body.json()['choices'][0]['finish_reason'] == 'stop'
    assert body.json()['usage']['completion_tokens'] == first + 1  # the end token counts


def test_the_text_joins_the_prompt_into_the_decoded_whole(tmp_path: Path) -> None:
    """A WordPiece continuation decoded alone would lose the space before it, and the ## of a word piece."""
    from transformers import BertTokenizer

    save_model(tmp_path)
    vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'the', 'history', 'of'] + [f'##p{i}' for i in range(V - 8)]
    BertTokenizer(vocab={token: i for i, token in enumerate(vocab)}).save_pretrained(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    client = _client(_app(tmp_path))

    text = client.post('/v1/completions', json={'prompt': 'the history of', 'max_tokens': 8}).json()['choices'][0][
        'text'
    ]

    ids = [tokenizer.cls_token_id, *tokenizer('the history of', add_special_tokens=False)['input_ids']]
    out = StaticLMGenerator.from_pretrained(str(tmp_path)).generate([ids], max_new_tokens=8)
    assert 'the history of' + text == tokenizer.decode(out[0].tolist(), skip_special_tokens=True)
    assert '##' not in text


def test_a_list_of_prompts_and_n_give_a_choice_each_in_order(model: Path) -> None:
    client = _client(_app(model))

    body = client.post('/v1/completions', json={'prompt': PROMPTS, 'max_tokens': 6, 'n': 2}).json()

    expected = [_expected(model, prompt, 6) for prompt in PROMPTS for _ in range(2)]
    assert [choice['text'] for choice in body['choices']] == expected
    assert [choice['index'] for choice in body['choices']] == list(range(8))
    # Each prompt's tokens and its [CLS] count once, as OpenAI counts them; each choice's new tokens count.
    assert body['usage'] == {'prompt_tokens': 14, 'completion_tokens': 48, 'total_tokens': 62}


def test_n_samples_differ_and_a_seed_repeats_them(model: Path) -> None:
    client = _client(_app(model))
    request = {'prompt': PROMPTS[0], 'max_tokens': 12, 'n': 4, 'temperature': 1.5, 'top_k': 0, 'seed': 7}

    first = [choice['text'] for choice in client.post('/v1/completions', json=request).json()['choices']]
    again = [choice['text'] for choice in client.post('/v1/completions', json=request).json()['choices']]

    assert len(set(first)) > 1
    assert again == first


@pytest.mark.parametrize('name', sorted(UNSUPPORTED_FIELDS))
def test_an_unsupported_field_is_refused_by_name_unless_it_changes_nothing(model: Path, name: str) -> None:
    client = _client(_app(model))
    changed = {'stop': ['.'], 'logit_bias': {'5': 1}, 'logprobs': 1, 'user': 'u', 'suffix': 'x', 'stream_options': {}}

    refused = client.post('/v1/completions', json={'prompt': 'w1', name: changed.get(name, 2)})
    accepted = client.post('/v1/completions', json={'prompt': 'w1', name: UNSUPPORTED_FIELDS[name]})

    assert refused.status_code == 400
    assert refused.json()['error']['message'] == f'body: {name}: not supported by staticlm serve'
    assert accepted.status_code == 200, accepted.text


@pytest.mark.parametrize(
    ('body', 'message'),
    [
        ({'prompt': 'w1', 'unknown': 1}, 'unknown: Extra inputs are not permitted'),
        ({'max_tokens': 4}, 'prompt: Field required'),
        ({'prompt': ''}, f'prompt: {PROMPT_FORM}'),
        ({'prompt': []}, f'prompt: {PROMPT_FORM}'),
        ({'prompt': ['w1', '']}, f'prompt: {PROMPT_FORM}'),
        ({'prompt': [1, 2]}, f'prompt: {PROMPT_FORM}'),
        ({'prompt': 'w1', 'max_tokens': 0}, 'max_tokens: Input should be greater than or equal to 1'),
        ({'prompt': 'w1', 'temperature': 2.5}, 'temperature: Input should be less than or equal to 2'),
        ({'prompt': 'w1', 'top_p': 0}, 'top_p: Input should be greater than 0'),
        (
            {'prompt': 'w1', 'temperature': MIN_TEMPERATURE / 2},
            f'temperature: must be 0 (greedy) or at least {MIN_TEMPERATURE}',
        ),
        ({'prompt': 'w1', 'temperature': 1e-310}, f'temperature: must be 0 (greedy) or at least {MIN_TEMPERATURE}'),
        ({'prompt': 'w1', 'top_k': -1}, 'top_k: Input should be greater than or equal to 0'),
        ({'prompt': 'w1', 'seed': -1}, 'seed: Input should be greater than or equal to 0'),
        ({'prompt': 'w1', 'n': 0}, 'n: Input should be greater than or equal to 1'),
        ({'prompt': '   '}, 'prompt 0 has no tokens'),
        (
            {'prompt': ['w1'] * 5, 'n': 2},
            '5 prompts times n=2 ask for 10 completions, more than max_client_batch_size=8',
        ),
    ],
)
def test_an_invalid_request_is_a_400_that_says_why(model: Path, body: dict[str, Any], message: str) -> None:
    response = _client(_app(model, max_client_batch_size=8)).post('/v1/completions', json=body)

    assert response.status_code == 400
    assert message in response.json()['error']['message']
    assert response.json()['error']['type'] == 'invalid_request_error'


def test_a_prompt_and_max_tokens_must_fit_the_positions(model: Path) -> None:
    client = _client(_app(model))
    # The prompt's 3 tokens after [CLS].
    fits = client.post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': MAX_POSITIONS - 3})
    too_long = client.post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': MAX_POSITIONS - 2})

    assert fits.status_code == 200
    assert too_long.status_code == 400
    assert too_long.json()['error']['message'] == (
        f'prompt 0 has 4 tokens; with max_tokens={MAX_POSITIONS - 2} they need {MAX_POSITIONS + 1} positions, but '
        f'the model has {MAX_POSITIONS}'
    )


def test_another_model_is_a_404(model: Path) -> None:
    response = _client(_app(model)).post('/v1/completions', json={'prompt': 'w1', 'model': 'other'})

    assert response.status_code == 404
    assert 'other' in response.json()['error']['message']


@pytest.mark.parametrize('backend', BACKENDS)
def test_prompts_of_one_length_in_one_request_get_the_tokens_of_single_requests(model: Path, backend: str) -> None:
    _needs(backend)
    prompts = ['w1 w2 w3', 'w4 w5 w6', 'w7 w8 w9', 'w10 w11 w12']  # one batch of 4 rows of 3 tokens
    client = _client(_app(model, backend))

    together = client.post('/v1/completions', json={'prompt': prompts, 'max_tokens': 24}).json()['choices']
    alone = [
        client.post('/v1/completions', json={'prompt': p, 'max_tokens': 24}).json()['choices'][0] for p in prompts
    ]

    assert [choice['text'] for choice in together] == [choice['text'] for choice in alone]


def test_a_body_past_payload_limit_is_a_413_before_it_is_read(model: Path) -> None:
    client = _client(_app(model, payload_limit=200))
    body = b'{"prompt": "' + b'w1 ' * 100 + b'"}'

    declared = client.post('/v1/completions', content=body, headers={'Content-Type': 'application/json'})
    # A generator is sent with Transfer-Encoding: chunked and no Content-Length, so the bytes read are counted.
    chunked = client.post(
        '/v1/completions',
        content=(body[i : i + 50] for i in range(0, len(body), 50)),
        headers={'Content-Type': 'application/json'},
    )
    small = client.post('/v1/completions', json={'prompt': 'w1 w2', 'max_tokens': 2})

    for response in (declared, chunked):
        assert response.status_code == 413, response.text
        assert response.json()['error']['message'] == 'the request body is larger than payload_limit=200 bytes'
    assert small.status_code == 200


def test_a_declared_body_past_payload_limit_is_refused_unread(model: Path) -> None:
    app = _app(model, payload_limit=200)
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        raise AssertionError('the body was read')

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    headers = [(b'host', b'localhost'), (b'content-type', b'application/json'), (b'content-length', b'201')]
    scope: dict[str, Any] = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1', 'method': 'POST'}
    scope |= {'scheme': 'http', 'path': '/v1/completions', 'raw_path': b'/v1/completions', 'query_string': b''}
    scope |= {'root_path': '', 'headers': headers, 'client': ('127.0.0.1', 1), 'server': ('127.0.0.1', 8000)}

    asyncio.run(app(scope, receive, send))

    assert sent[0]['status'] == 413


def test_a_body_of_exactly_payload_limit_bytes_is_answered(model: Path) -> None:
    body = b'{"prompt": "w1 w2", "max_tokens": 2}'
    json = {'Content-Type': 'application/json'}

    exact = _client(_app(model, payload_limit=len(body))).post('/v1/completions', content=body, headers=json)
    one_less = _client(_app(model, payload_limit=len(body) - 1)).post('/v1/completions', content=body, headers=json)

    assert (exact.status_code, one_less.status_code) == (200, 413)


@pytest.mark.parametrize(
    ('content_type', 'status'),
    [('application/json', 200), ('application/json; charset=utf-8', 200), ('text/plain', 415), (None, 415)],
)
def test_a_post_that_is_not_declared_as_json_is_a_415(model: Path, content_type: str | None, status: int) -> None:
    headers = {} if content_type is None else {'Content-Type': content_type}

    response = _client(_app(model)).post('/v1/completions', content=b'{"prompt": "w1 w2"}', headers=headers)

    assert response.status_code == status
    if status == 415:
        assert response.json()['error']['message'] == 'the request body must be application/json'


@pytest.mark.parametrize(
    ('host', 'name', 'answered'),
    [
        ('127.0.0.1', 'localhost:8000', True),
        ('127.0.0.1', '127.0.0.1:8000', True),
        ('127.0.0.1', '[::1]:8000', True),
        ('127.0.0.1', 'localhost', True),
        ('127.0.0.1', 'LOCALHOST:8000', True),
        ('127.0.0.1', '[::1%attacker.example]', False),
        ('127.1', 'attacker.example', False),
        ('LOCALHOST', 'attacker.example', False),
        ('127.0.0.2', '127.0.0.2:8000', True),
        ('127.0.0.1', '[::1]', True),
        ('127.0.0.1', '192.0.2.1:8000', False),
        ('127.0.0.1', 'attacker.example:8000', False),
        ('127.0.0.1', 'localhost.attacker.example', False),
        ('::1', 'attacker.example', False),
        ('0.0.0.0', 'attacker.example:8000', True),
    ],
)
def test_on_a_loopback_address_only_loopback_host_names_are_answered(
    model: Path, host: str, name: str, answered: bool
) -> None:
    response = TestClient(_app(model, host=host)).get('/health', headers={'Host': name})

    assert response.status_code == (200 if answered else 400)
    if not answered:
        assert 'not a loopback host name' in response.json()['error']['message']


async def _post_all(app: Any, bodies: list[dict[str, Any]]) -> list[httpx.Response]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as client:
        return await asyncio.gather(*(client.post('/v1/completions', json=body) for body in bodies))


@pytest.mark.parametrize('backend', BACKENDS)
def test_concurrent_requests_get_the_answers_of_single_ones(model: Path, backend: str) -> None:
    _needs(backend)
    bodies = [
        {'prompt': PROMPTS[i % 4], 'max_tokens': 20, **({'temperature': 0.9, 'seed': i} if i % 2 else {})}
        for i in range(16)
    ]
    single = _client(_app(model, backend))
    expected = [single.post('/v1/completions', json=body).json()['choices'] for body in bodies]

    responses = asyncio.run(_post_all(_app(model, backend, max_running_requests=4), bodies))

    assert [response.json()['choices'] for response in responses] == expected


@pytest.mark.parametrize('scores', ['last', 'chosen'])
@pytest.mark.parametrize('max_batch_size', [32, 4], ids=['all fit', 'rows wait'])
def test_continuous_batching_gives_the_answers_of_single_requests(
    model: Path, max_batch_size: int, scores: str
) -> None:
    _needs('onnx')
    if scores == 'chosen':
        export_onnx_model(str(model), scores='chosen')
    # Prompts of several lengths in one request, n above 1, sampled and greedy, short and long max_tokens: the
    # requests' rows join and leave the batch at different steps.
    bodies = [
        {
            'prompt': [PROMPTS[i % 4], PROMPTS[(i + 1) % 4]] if i % 3 == 0 else PROMPTS[i % 4],
            'max_tokens': 3 + 7 * (i % 4),
            'n': 2 if i % 5 == 0 else 1,
            **({'temperature': 0.9, 'seed': i} if i % 2 else {}),
        }
        for i in range(16)
    ]
    single = _client(_app(model, 'onnx'))
    expected = [single.post('/v1/completions', json=body).json() for body in bodies]
    fields: dict[str, Any] = {
        'continuous_batching': True,
        'max_batch_size': max_batch_size,
        'max_client_batch_size': 4,
    }

    responses = asyncio.run(_post_all(_app(model, 'onnx', **fields), bodies))

    assert [r.json()['choices'] for r in responses] == [e['choices'] for e in expected]
    assert [r.json()['usage'] for r in responses] == [e['usage'] for e in expected]


@pytest.mark.parametrize('broken', ['step', 'add'], ids=['a step', 'joining the batch'])
def test_a_failure_fails_its_requests_and_the_next_ones_are_served(
    model: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    _needs('onnx')
    from staticlm.backend.onnx import DecodeBatch

    original = getattr(DecodeBatch, broken)
    calls = 0

    def fail_once(self: DecodeBatch, *args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise MemoryError(f'a broken {broken}')
        return original(self, *args)

    monkeypatch.setattr(DecodeBatch, broken, fail_once)
    app = _app(model, 'onnx', continuous_batching=True)
    client = TestClient(app, base_url='http://localhost', raise_server_exceptions=False)

    failed = client.post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 4})
    served = client.post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 4})

    assert failed.status_code == 500
    assert served.json()['choices'][0]['text'] == _expected(model, PROMPTS[0], 4, 'onnx')


@pytest.mark.parametrize(
    ('fields', 'match'),
    [
        ({'backend': 'torch'}, 'needs backend onnx'),
        ({'max_running_requests': 2}, 'leave it at 1'),
        ({'max_batch_size': 8}, r'max_batch_size \(8\) must be at least max_client_batch_size \(32\)'),
        ({'continuous_batching': False, 'max_batch_wait_ms': 5.0}, r"\['max_batch_wait_ms'\] apply only with it"),
    ],
)
def test_continuous_batching_refuses_settings_it_cannot_honour(fields: dict[str, Any], match: str) -> None:
    settings: dict[str, Any] = {'backend': 'onnx', 'continuous_batching': True} | fields
    with pytest.raises(ValueError, match=match):
        ServeArguments(model_name_or_path='m', **settings)


class _Gate:
    """A backend whose `logits` wait for `opened`, shared by the copies of the engine's threads."""

    def __init__(self, backend: Any) -> None:
        self.backend, self.opened, self.entered = backend, threading.Event(), threading.Event()

    def __copy__(self) -> '_Gate':
        gate = _Gate(type(self.backend)(self.backend.model))
        gate.opened, gate.entered = self.opened, self.entered
        return gate

    def logits(self, input_ids: np.ndarray, position_ids: np.ndarray) -> np.ndarray:
        self.entered.set()
        assert self.opened.wait(timeout=30)
        return self.backend.logits(input_ids, position_ids)

    def reset(self) -> None:
        self.backend.reset()


def test_requests_past_max_concurrent_requests_are_a_503(model: Path) -> None:
    loaded = StaticLMGenerator.from_pretrained(str(model))
    gate = _Gate(loaded.backend)
    generator = StaticLMGenerator(gate, loaded.generation_config, loaded.max_positions, loaded.config)  # type: ignore[arg-type]
    app = _app(model, generator=generator, max_running_requests=1, max_concurrent_requests=2)

    async def run() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url='http://localhost') as client:
            running = asyncio.create_task(client.post('/v1/completions', json={'prompt': 'w1'}))
            await asyncio.to_thread(gate.entered.wait, 30)
            waiting = asyncio.create_task(client.post('/v1/completions', json={'prompt': 'w2'}))
            await asyncio.sleep(0.2)  # lets the second request reach the engine and wait there
            refused = await client.post('/v1/completions', json={'prompt': 'w3'})
            gate.opened.set()
            return [await running, await waiting, refused]

    running, waiting, refused = asyncio.run(run())

    assert (running.status_code, waiting.status_code, refused.status_code) == (200, 200, 503)
    assert refused.json()['error']['type'] == 'server_overloaded'


def test_the_command_serves_the_model_with_its_backend_settings(
    model: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import uvicorn

    served: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, 'run', lambda app, **kwargs: served.update(app=app, **kwargs))

    main(['serve', str(model), '--port', '8001', '--max_running_requests', '2'])

    assert (served['host'], served['port']) == ('127.0.0.1', 8001)
    response = _client(served['app']).post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 5})
    assert response.json()['choices'][0]['text'] == _expected(model, PROMPTS[0], 5)


PROCESSORS: dict[str, Any] = {
    'preprocess': 'tests.text_processors:add_a_word',
    'postprocess': 'tests.text_processors:tag',
}


@pytest.mark.parametrize(
    ('backend', 'fields'),
    [('torch', {}), ('onnx', {}), ('onnx', {'continuous_batching': True})],
    ids=['torch', 'onnx', 'onnx with continuous batching'],
)
def test_text_processors_run_around_the_tokenizer_as_in_python(
    model: Path, backend: str, fields: dict[str, Any]
) -> None:
    _needs(backend)
    from staticlm import StaticLMTextGenerator
    from tests import text_processors

    client = _client(_app(model, backend, **PROCESSORS, **fields))

    body = client.post('/v1/completions', json={'prompt': PROMPTS[:2], 'max_tokens': 6, 'n': 2}).json()

    python = StaticLMTextGenerator.from_pretrained(
        str(model), backend=backend, preprocess=text_processors.add_a_word, postprocess=text_processors.tag
    )
    expected = [text for text in python(PROMPTS[:2], max_new_tokens=6) for _ in range(2)]
    assert [choice['text'] for choice in body['choices']] == expected
    assert [choice['text'][: len(PROMPTS[0]) + 2] for choice in body['choices'][:2]] == [f'[{PROMPTS[0]}]'] * 2
    # The preprocessed prompts are what the model read: one more word each, after [CLS].
    assert body['usage']['prompt_tokens'] == len(PROMPTS[0].split()) + len(PROMPTS[1].split()) + 2 * 2


def test_a_text_processor_that_returns_no_text_is_a_500(model: Path) -> None:
    app = _app(model, preprocess='tests.text_processors:a_number')
    client = TestClient(app, base_url='http://localhost', raise_server_exceptions=False)

    assert client.post('/v1/completions', json={'prompt': PROMPTS[0], 'max_tokens': 2}).status_code == 500


def _without_record(model: Path) -> None:
    config = json.loads((model / 'config.json').read_text())
    del config['text_start_token_id']
    (model / 'config.json').write_text(json.dumps(config))


def test_a_model_without_the_start_record_needs_add_start_token(model: Path) -> None:
    _without_record(model)

    with pytest.raises(ValueError, match='pass add_start_token true if the model was trained with add_special_tokens'):
        _app(model)

    body = {'prompt': PROMPTS[0], 'max_tokens': 2}
    with_cls = _client(_app(model, add_start_token=True)).post('/v1/completions', json=body).json()
    without = _client(_app(model, add_start_token=False)).post('/v1/completions', json=body).json()
    assert (with_cls['usage']['prompt_tokens'], without['usage']['prompt_tokens']) == (4, 3)
    assert with_cls['choices'][0]['text'] == _expected(model, PROMPTS[0], 2)
