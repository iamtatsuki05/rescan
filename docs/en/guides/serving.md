# Serving over HTTP

`staticlm serve` loads one causal language model with `StaticLMGenerator` and answers OpenAI's completions API over HTTP, as `transformers serve` does for transformers models. It needs FastAPI and Uvicorn:

```bash
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'
```

Start it on a trained model, here on the `onnx` backend with the int8 output layer (see [Fast generation on a CPU](generation.md)), and ask for a completion:

```bash
staticlm serve outputs/lm_static --backend onnx --quantize output --port 8000
curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt": "The history of", "max_tokens": 64}'
```

```json
{
  "id": "cmpl-...",
  "object": "text_completion",
  "created": 1796269260,
  "model": "outputs/lm_static",
  "choices": [{"index": 0, "text": "the world, and the history of ...", "finish_reason": "length", "logprobs": null}],
  "usage": {"prompt_tokens": 3, "completion_tokens": 64, "total_tokens": 67}
}
```

The OpenAI Python client works with `base_url='http://localhost:8000/v1'` and any `api_key`. `staticlm serve --help` lists the arguments, which a config file can also give, as for `staticlm train` (`staticlm schema serve` prints its JSON Schema). The backend arguments are those of `staticlm eval --backend`.

## The API

- `POST /v1/completions` continues a prompt. FastAPI documents the request and the response at `/docs`.
- `GET /v1/models` lists the one model, by the `model_name_or_path` it was started with. A request's `model`, when set, must be that id (else 404).
- `GET /health` answers `{"status": "ok"}`.

There is no chat endpoint, since these are base language models without a chat template, and no streaming: a completion of a few hundred tokens takes a fraction of a second.

A request takes these fields of OpenAI's completions API, and `top_k`:

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | A string, or a list of strings, each tokenized without special tokens, as in [Fast generation on a CPU](generation.md). Token ids are not accepted. |
| `max_tokens` | 16 | The most tokens to add. The prompt's tokens plus `max_tokens`, less 1, must fit the model's `max_position_embeddings`, else 400 with the numbers. |
| `temperature` | unset | 0 is greedy; 0.01 to 2 samples. A value between 0 and 0.01 is a 400, rather than taken for greedy. |
| `top_p`, `top_k` | unset | As in `StaticLMGenerator.generate`. Given without `temperature`, they sample at the checkpoint's temperature, 1 unless its generation config sets one. |
| `seed` | unset | The seed of the sampling: the same request with the same seed gives the same text. |
| `n` | 1 | Completions per prompt. |

With `temperature`, `top_p` and `top_k` all unset, the checkpoint's generation config decides, as in `generate`: greedy unless it sets `do_sample`. That differs from OpenAI's API, which samples at temperature 1 by default.

Each choice's `text` is what its new tokens add to the decoded prompt, without special tokens and so without the end token: the prompt's decoded text followed by `text` is the decoded whole, with the space and the joined word pieces of a WordPiece tokenizer in place. `finish_reason` is `stop` when the end token (`generation_config.eos_token_id`) came, and `length` at `max_tokens`. The model reads each prompt after the token every training text began with (`[CLS]` for potion trained with special tokens), as the model's `config.json` records it; a model without the record needs `--add_start_token true` or `false` (see [the generation guide](generation.md#text-in-text-out-and-your-own-text-processing)). `usage` counts each prompt's tokens once, that token included, and the new tokens of every choice, the end token included. For a list of prompts or `n` above 1, `choices[i * n + j]` is the `j`-th completion of the `i`-th prompt; rows of the same token length go through `generate` as one batch.

A field that the server does not implement is refused with 400, naming it, rather than ignored: `stream`, `logprobs`, `stop`, `echo`, `suffix`, `best_of`, `logit_bias`, `presence_penalty`, `frequency_penalty`, `stream_options` and `user`, and any field OpenAI does not have. Sent at its no-op value (`null`, `false`, `0`, `1` for `best_of`, `{}` for `logit_bias`), such a field is accepted, since some clients send every field. Errors have OpenAI's shape, `{"error": {"message": ..., "type": ...}}`.

## Process the text

`--preprocess` and `--postprocess` name functions of your own that the server calls around the tokenizer, as `StaticLMTextGenerator` does in Python (see [Fast generation on a CPU](generation.md#text-in-text-out-and-your-own-text-processing)): `preprocess(prompt)` on each prompt of a request before it is tokenized, and `postprocess(prompt, completion)` on each choice's text after decoding, with the request's prompt. Write them in a module:

```python
# my_processors.py
import re


def as_question(prompt: str) -> str:
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]
```

and name each as `module:function`, on the command line or in the config file:

```bash
export PYTHONPATH=.
staticlm serve outputs/lm_static --preprocess my_processors:as_question --postprocess my_processors:sentence_case
```

The server imports them when it reads its arguments, before loading the model. A value that is not `module:function` (the function is a name of the module itself, not an attribute of a class in it), a module that is not found (put its directory on `PYTHONPATH`; the server does not look in the working directory on its own) or that fails while it is imported, or a name that is not a function stops it with an error that names the argument. The server calls the functions from several threads at once, also with the default `max_running_requests`, so they must be safe to call that way. Importing a module runs its code in the server's process with the server's rights, so name only code you trust, as you would for any program you start; a request cannot name or change them. `usage.prompt_tokens` counts the tokens of the preprocessed prompts and the token before each. A function that raises, or returns something other than a `str`, fails the request with 500, and the server's log shows why. Unset, as by default, the server tokenizes and returns text as described above.

The library ships one postprocess, `staticlm.truecasing:restore_case`, which restores capital letters (see [Restore capital letters](generation.md#restore-capital-letters) for what it costs and what it restores). The server imports it when it reads its arguments, which loads its model (about 0.9 s and 520 MB) before the model is loaded and before the first request; without the `truecase` extra the start stops with an error that names `postprocess` and says what to install:

```bash
staticlm serve outputs/lm_static --postprocess staticlm.truecasing:restore_case
```

## Concurrent requests

One loaded model serves every request. Without `continuous_batching` (below), the server runs at most `max_running_requests` requests at once (default 1), each on its own thread with its own cache over the shared weights. Further requests wait in arrival order. Past `max_concurrent_requests` requests held at once, running and waiting (default 512, text-embeddings-inference's name and default), the server answers 503. A request may ask for at most `max_client_batch_size` completions, its prompts times `n` (default 32), else 400.

The thread count of the `onnx` backend is its `num_threads`, by default the smaller of 4 and the CPUs the process may use. Two settings make sense:

- One user at a time: keep the defaults. Each request uses every thread, for the lowest latency.
- Many users: `--num_threads 1 --max_running_requests <cores>`, one thread per running request. Each request is slower, but the CPU does more in total.

Measured on an Intel Xeon Gold 6226R (4 cores, 8 logical CPUs) with `StaticLMGenerator` alone, a trained model with 4 GPT-2 layers of width 256 and the int8 output layer, greedy, 256 new tokens per generation, tokens per second over all generations:

| | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| One generation at a time, 4 threads | 857 | | | | |
| One generation at a time, 1 thread | 543 | | | | |
| Generations at once, each on its own thread with its own cache, over one session of 1 thread | | 938 | 1,533 | 2,232 | 2,314 |

At 8 generations, running them side by side on one session of 1 thread gave 2.6 times the tokens per second of one generation at a time on 4 threads. The server itself, on an Apple M1 Max (8 performance and 2 efficiency cores) with the same kind of model, `--backend onnx --quantize output`, greedy, 64 new tokens per request, 32 requests per client one after another, gave requests and tokens per second over all clients:

| Clients | Defaults (4 threads, 1 running request) | `--num_threads 1 --max_running_requests 8` |
|---|---|---|
| 1 | 2.9 requests/s, 188 tokens/s | 7.6 requests/s, 485 tokens/s |
| 4 | 3.8 requests/s, 245 tokens/s | 17.6 requests/s, 1,126 tokens/s |
| 16 | 4.2 requests/s, 268 tokens/s | 26.5 requests/s, 1,698 tokens/s |

Other work kept the machine's load average between 150 and 270 during these runs, so 4 threads contended with it and were slower than 1 even for one client; on an idle machine the defaults give the lowest latency for one client, as on the Xeon above. The server answered `/health` 8.3 and 12.7 seconds after the command started, with `onnx/model_qint8_output.onnx` saved in the model's directory.

ONNX Runtime runs one session from several threads at once, and each thread keeps its own keys and values, so concurrent requests get the tokens a single request gets. The `torch` backend works the same way, its forward running in inference mode on the shared module; its threads are PyTorch's (`torch.set_num_threads`, `OMP_NUM_THREADS`), not `num_threads`, so with more than one running request set them to 1.

### Continuous batching

With `--backend onnx --continuous_batching`, one thread decodes the rows of every running request as one batch, one token per step, in place of a thread per request. A request's prompts are scored on their own between two steps, on the same thread, so a long prompt delays the next step of the running rows; its rows then join the batch and leave it when they end, so a short request does not wait for a long one. At most `max_batch_size` rows (default 32, at least `max_client_batch_size`) run at once; a request whose rows do not fit waits in arrival order. When nothing runs, the first request waits up to `max_batch_wait_ms` (default 0) for others to start with it. `max_running_requests` does not apply and must stay 1; the `torch` backend is refused, and so are `max_batch_size` and `max_batch_wait_ms` without `--continuous_batching`. The cache buffers shrink when long requests leave, so one long prompt does not widen every later step.

Each row attends only to its own history, at its own positions, so with the float graph a request's scores differ from those it gets alone only by rounding, and its tokens are the same unless two candidates' scores are that close: a test sends requests of several prompt lengths, `n` and sampling settings with seeds at once and compares every choice with the engine without batching, with all rows fitting and with rows waiting. With `--quantize`, ONNX Runtime scales the activations of the whole batch, so a request's scores, and rarely its tokens, also depend on the requests decoded beside it.

Measured on an Apple M1 Max (10 CPUs) with the server's engines driven directly (no HTTP), a model with the shapes of an `lfm2` body of 4 layers of width 256, the `static_small` input and a learned output over 29,528 tokens (random weights: a step's time depends on the shapes), the float graph, prompts of 16 tokens, 32 new tokens each, greedy, 96 requests per run (12, one after another, for the first row) arriving as a Poisson process, `max_batch_size` 32; two rounds, each engine in turn (other work kept the load average between 7 and 100):

| Arrivals per second | Defaults (4 threads, 1 running request) | `--num_threads 1 --max_running_requests 4` | `--continuous_batching` (4 threads) |
|---|---|---|---|
| one at a time | 796 / 1,061 tokens/s, 40 / 30 ms | 684 / 706, 46 / 45 ms | 978 / 1,050, 32 / 30 ms |
| 8 | 229 / 258, 33 / 32 ms | 229 / 258, 48 / 46 ms | 228 / 257, 35 / 34 ms |
| 32 | 955 / 1,045, 85 / 137 ms | 958 / 1,065, 55 / 54 ms | 961 / 1,065, 37 / 38 ms |
| 128 | 1,036 / 947, 1,030 / 1,161 ms | 1,982 / 1,851, 350 / 408 ms | 3,591 / 3,164, 102 / 155 ms |
| 512 | 1,025 / 1,076, 1,359 / 1,314 ms | 1,900 / 1,996, 704 / 665 ms | 4,522 / 4,603, 322 / 345 ms |

Each cell is new tokens per second over the run and the median request latency, the two rounds' values. At 8 and 32 arrivals per second every engine kept up with the arrivals; at 32 batching had the lowest median latency. Under load batching gave 4.3 times the tokens per second of the defaults and 2.3 times those of one thread per request at 512 arrivals per second, with 0.24 to 0.52 times their median latency. A lone request was not slower with batching (`max_batch_wait_ms` 0). With `--quantize output` (same conditions), at 512 arrivals per second batching gave 4,738 / 5,847 tokens/s against 1,257 / 1,583 (defaults) and 2,739 / 3,081 (one thread per request), and a lone request took 20 ms against 21 ms.

## Deployment

The server has no authentication or TLS, and listens on `127.0.0.1` by default. To serve other machines, put a reverse proxy in front of it that adds both (nginx, Caddy, a cloud load balancer), and listen with `--host` on an address only the proxy reaches. On a loopback address the server answers only requests whose `Host` header is `localhost` or a loopback address such as `127.0.0.1` or `[::1]` (with any port), so that a web page cannot reach it through DNS rebinding; on any other address it checks no `Host`, since you exposed it on purpose. That includes `0.0.0.0`, also in a container whose port is published only on the host's loopback: there a web page on the same machine can reach the server through DNS rebinding, so have the proxy check `Host`. A `POST` whose `Content-Type` is not `application/json` is answered 415: a web page can post such a body to another site without asking, and a JSON one only after a preflight request, which the server does not answer.

An unauthenticated client can still make the server work. A request body of more than `payload_limit` bytes (default 2,000,000, text-embeddings-inference's name and default) is answered 413 before it is parsed, by its `Content-Length` or, without one, as soon as more arrives; this bounds the tokenization time and memory one request can cost. At the default, one request of that size can still cost seconds and hundreds of megabytes before it is refused as too long for the model; lower `payload_limit` to what your prompts need. Every request costs CPU in proportion to its prompts times `n` times `max_tokens`, which `max_client_batch_size` and the positions of the model bound; `max_concurrent_requests` bounds the requests held in memory. A request runs to its end even when its client has gone.
