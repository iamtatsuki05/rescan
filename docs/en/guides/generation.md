# Fast generation on a CPU

`StaticLMGenerator` generates text with a saved `StaticLMForCausalLM` on a backend you pick by name. The `onnx` backend runs the model exported to ONNX in ONNX Runtime, which makes a decode step faster on a CPU than PyTorch and, for a float32 checkpoint, gives the same greedy tokens.

```python
import numpy as np
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator
from staticlm.special_tokens import prompt_start_ids

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
# As the training texts began: the start token the model records ([CLS] for potion trained with special tokens,
# none without), then the prompt, without the [SEP] the tokenizer would put after it.
start = prompt_start_ids(generator.config, tokenizer, add_start_token=None)
ids = np.array([[*start, *tokenizer('The weather is', add_special_tokens=False)['input_ids']]])
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` returns a numpy array of the prompt and the new tokens, as `StaticLMForCausalLM.generate` returns a tensor.

[examples/generate_onnx.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_onnx.py) exports a saved model and generates from one prompt on both backends, with their times and whether their tokens are equal.

## Text in, text out, and your own text processing

`StaticLMTextGenerator` takes text and returns text: it holds the generator and the tokenizer, and runs two functions of yours around them, if you give them. `preprocess(prompt)` is called on each prompt and returns the text to tokenize. `postprocess(prompt, completion)` is called on each completion, with the prompt as you gave it, and returns the text to hand back. `staticlm serve` runs its requests through the same class (see [Serving over HTTP](serving.md#process-the-text)).

The models' tokenizer is an uncased WordPiece one: it lower-cases what the model reads, so the model writes in lower case. The example below puts each prompt into a template with `preprocess` and restores the capital at the start of each sentence with `postprocess`:

```python
import re

from staticlm import StaticLMTextGenerator


def as_question(prompt: str) -> str:
    """Put the prompt into the template the model reads."""
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    """Capitalize the first letter of each sentence of the completion, including one that starts right after the
    prompt."""
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]


text_generator = StaticLMTextGenerator.from_pretrained(
    'path/to/model', backend='onnx', preprocess=as_question, postprocess=sentence_case
)
print(text_generator(['What is the capital of France?'], max_new_tokens=32))
```

In order, a prompt goes through `preprocess`, then the tokenizer without special tokens (its normalizer lower-cases it), and gets in front the token every training text began with (`[CLS]` for potion trained with `add_special_tokens: true`, the BOS of a Llama tokenizer, nothing for a model trained with `add_special_tokens: false`; never the end token); the model continues it; the new tokens up to the end token are decoded as what they add to the decoded prompt, with `skip_special_tokens=True`, so that WordPiece's spaces and joined word pieces are in place; and that text goes through `postprocess`. The call returns one completion per prompt, without the prompt. Without `preprocess` and `postprocess`, the text is exactly what the tokenizer and `generate` calls at the top of this page give, decoded that way. Each function takes and returns one `str`; one that returns another type raises `TypeError`, which names it. The call takes the arguments of `generate` (`do_sample`, `temperature`, `top_k`, `top_p`, `eos_token_id`, `seed`); prompts of one token length are generated as one batch, as on the server.

Which token that is, `staticlm train` records in the model's `config.json` as `text_start_token_id` (`null` where the texts began with no special token), and `StaticLMTextGenerator` and `staticlm serve` follow it. `add_start_token=True` or `False` (`--add_start_token true` or `false` on the server) overrides the record. A model without the record, trained before it existed or by another trainer (`python -m staticlm_research.train` writes none), is refused until you pass one: `True` if it was trained with `add_special_tokens: true`, as this project's FineWeb models were, `False` if with `false`. Calls that pass ids (`StaticLMGenerator.generate`, `model.generate`) take them as given.

What the functions are not:

- Not the tokenizer's own processing, which the model was trained with: its normalizer and decoder stay as they are, and text that `preprocess` capitalizes is still lower-cased by the tokenizer.
- Not stop strings: a `postprocess` that cuts the text does not stop generation; the cut tokens are still generated.
- Not saved with the model: give them each time you load it.
- Not part of `staticlm eval`: it scores token ids and never turns generated tokens into text, so a text function would have nothing to act on (decoding, processing and tokenizing again would lower-case the text again and change the number of scored tokens). Evaluation applies `postprocess` in one place, the research package's generation scoring, where an outside model reads the generated text: `python -m staticlm_research.gen_eval score ... --postprocess module:function`, which also takes `staticlm.truecasing:restore_case` (see `research/README.md`; with the rule-based `sentence_case`, human references scored worse there, and `restore_case` has not been measured with that judge). A score computed with a function is not comparable with one computed without it.

### Restore capital letters

There are two ways to put the capital letters back, and they differ in cost. Rules like `sentence_case` above (with one more for `i` → `I`) need nothing and cost nothing. `staticlm.truecasing.restore_case` also restores the capitals of names and acronyms, with the statistical truecaser of the [truecase](https://pypi.org/project/truecase/) package (`pip install 'staticlm[truecase]'`, tested with truecase 0.0.14 and nltk 3.10.4). **It holds about 520 MB of memory and takes about 0.9 s to load**, more than most models of this library: the model loads when `staticlm.truecasing` is imported, and the process keeps it.

```python
from staticlm.truecasing import restore_case

text_generator = StaticLMTextGenerator.from_pretrained('path/to/model', backend='onnx', postprocess=restore_case)
```

Measured on 300 documents of the FineWeb validation file (file 007, about 120,000 words), each passed through the models' tokenizer (potion-base-8M's) and back, which is what the model's output looks like: lower case, accents stripped, WordPiece's spacing. A word counts as right when its case equals the original's. Time per 1,000 words on one thread of an Apple M1 Max.

| Processor | All words | Sentence starts (6,665) | Names and other capitalized words (11,725) | Acronyms (1,293) | "I" (982) | Lower-case words left lower (99,404) | ms per 1,000 words |
|---|---|---|---|---|---|---|---|
| none | 82.9% | 9.2% | 0% | 0% | 0% | 100% | 0 |
| rules: sentence starts and `i` → `I` | 88.0% | 88.3% | 0% | 0% | 100% | 99.98% | 1.5 |
| `restore_case` | 90.9% | 89.6% | 34.0% | 27.1% | 100% | 98.9% | 16.8 |

`restore_case` takes 16.8 ms per 1,000 words; a word is about 1.2 to 1.4 tokens, so against a decode step of 1 ms per token it adds about 1.2 to 1.7% to generation. It capitalizes the first word of each sentence, and the first word of the completion only when the prompt ends a sentence (with `.`, `!` or `?`) or is blank; otherwise the prompt's last word is the context of the completion's first words. Only the case of letters changes. The server calls it from several threads at once; that is safe, since a call only reads the model (`TrueCaser.get_true_case_from_tokens` looks up counts and writes nothing), which a test checks with concurrent calls.

What it cannot do:

- Words it has not seen in its training text come out lower case, also if they had capitals in the text it got, as do names that are also common words in the context it sees.
- Accents the tokenizer removed stay removed (`zurich`, not `Zürich`).
- A full stop that does not end a sentence, as in an abbreviation (`e. g.`), starts a new one; between two numbers (`2. 0`) it does not.
- It sees the prompt as given, before any `preprocess`.
- It is for English. Text in another language gets English casing statistics, or none.
- Line breaks and headings are gone from the text it gets, so the start of a heading or list item without a full stop is not a sentence start.

Where the model comes from: the truecase package ships it, `truecase/data/english.dist`, and pip installs it with the package; StaticLM does not redistribute it, and nothing is downloaded at run time. The package's metadata gives the MIT licence for the code, while the `LICENSE` file in its wheel is the Apache License 2.0 template, its copyright line not filled in; both permit use. The package says "A model trained on NLTK English corpus comes with the package by default", and its `Trainer.py` builds it from `nltk.corpus.brown`, `reuters`, `semcor`, `conll2000` and `state_union`. Those corpora have terms of their own, which NLTK's data index states: Brown, "May be used for non-commercial purposes."; Reuters-21578, "Reuters Ltd. and Carnegie Group, Inc. have agreed to allow the free distribution of this data *for research purposes only*."; SemCor, permission "for any purpose" provided the Princeton copyright notice is kept; State of the Union, "public domain"; CoNLL 2000, no licence stated. Check them before you use the model outside research.

## Choose a backend

| `backend` | Runs the model in | Install | Use it for |
|---|---|---|---|
| `torch` (default) | PyTorch, through `StaticLMForCausalLM.from_pretrained` and its forward with a cache | nothing extra | the same greedy tokens as `generate`, on any device PyTorch supports |
| `onnx` | ONNX Runtime, from `onnx/model.onnx` | `pip install 'staticlm[onnx]'` | faster generation on a CPU |

Decode step in ms on an x86 CPU (AMD EPYC 7313P, 4 physical cores), with trained weights (one pass over FineWeb; a `static_small` input and 4 GPT-2 layers of width 256), batch 1, greedy, a prompt of 16 tokens, 256 new tokens, the prompt's step excluded, median of 7 runs, onnxruntime 1.32.0 and torch 2.15.0. The machine's load average was 5.4 to 6.3 during the runs, which bears on the results with more threads. Every variant gave the tokens of `generate`.

| Output layer | `generate`, 1 thread | `torch`, 1 thread | `onnx`, 1 thread | `onnx`, 2 threads | `onnx`, 4 threads |
|---|---|---|---|---|---|
| `learned` | 4.00 | 3.78 | 1.71 | 1.11 | 0.81 |
| `small_only`, 128 learned columns | 2.77 | 2.58 | 0.99 | 0.84 | 0.70 |
| `small_only`, 64 learned columns | 1.96 | 1.83 | 0.66 | 0.55 | 0.68 |
| `static`, rows of potion-base-2M scaled to length 1 | 2.02 | 1.89 | 0.66 | 0.52 | 0.66 |

`onnx` was 2.3 to 3.1 times as fast as `generate` on 1 thread, and 3.6 to 4.9 times at its best thread count. More threads did not make PyTorch faster. Measure your own model on your own machine before you rely on a number. The `onnx` times on this page, and the int8 counts of the same tokens, were measured with the graph of format 1, which copied the whole cache at every step (see [Export to ONNX](#export-to-onnx)). Format 2 quantizes the activations of a prompt's last position alone where format 1 quantized all of its positions together, so the int8 tokens after a prompt can differ from those counts.

Both backends pick tokens the same way: the backend scores the next token, and `StaticLMGenerator` picks it with numpy. The greedy tokens of `torch` equal those of `StaticLMForCausalLM.generate` except where two scores are within float rounding: `torch` runs the output layer on the last position alone, `generate` on every position. Those of `onnx` equal them for a float32 checkpoint: the export is in float32, while `torch` keeps the dtype the checkpoint was saved in, so a bfloat16 checkpoint can give other tokens.

`do_sample`, `temperature`, `top_k` and `top_p` that you leave out come from the checkpoint's generation config, else from transformers' defaults, as in `generate`: greedy unless sampling, and `top_k=50` when sampling. To sample, the generator divides the scores by `temperature`, keeps the `top_k` highest (0 keeps all) and the fewest tokens whose probabilities sum to at least `top_p`, and draws with `numpy.random.default_rng(seed)`. A token tied with the last one kept is kept too, where transformers keeps the tied tokens its sort puts first. A row that `top_k` cuts to `top_k` tokens is computed over those tokens in float64; a row that keeps the whole vocabulary (`top_k=0` or at least the vocabulary size, or a tie at the `top_k`-th score) is computed over it in float32, as transformers samples, since float64 over a whole vocabulary takes as long as a decode step. The same seed gives the same tokens on the same backend. Across backends the scores differ by about 1e-6, so a draw near a tie can pick another token; the samples also differ from those `generate` draws with torch.

A row ends at the checkpoint's `eos_token_id`, or the `eos_token_id` you pass. A row that ends is filled with the pad token, as `generate` fills it, until every row has ended.

The generator does not support:

- a padded batch: the rows must have the same length. An `attention_mask` with a 0 raises `ValueError`.
- a prompt and new tokens that need more positions than the Transformer's `max_position_embeddings`: raises `ValueError` before generating.
- the other settings of the generation config that change what `generate` returns: `repetition_penalty`, `no_repeat_ngram_size`, `bad_words_ids`, `sequence_bias`, `min_length`, `min_new_tokens`, `forced_bos_token_id`, `forced_eos_token_id`, `suppress_tokens`, `begin_suppress_tokens`, `exponential_decay_length_penalty`, `remove_invalid_values`, `guidance_scale`, `watermarking_config`, `min_p`, `top_h`, `typical_p`, `epsilon_cutoff`, `eta_cutoff`, beam search and the other decoding modes, `num_return_sequences`, `max_time` and `stop_strings` (the full list is `UNSUPPORTED_GENERATION_SETTINGS`). `from_pretrained` raises `ValueError` for a checkpoint whose `generation_config.json` sets one of them: remove it from the file, or use `StaticLMForCausalLM.generate`.
- masked language models.

## Export to ONNX

`export_onnx_model` exports a saved model and writes two files into its directory:

```python
from staticlm import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: one step of the model, written out from the modules of a GPT-2, Llama or LFM2 Transformer. It takes the new tokens and their positions, each attention layer's cache of keys and values, and two attention biases, and returns the next-token scores of the last position and the keys and values of the new tokens alone. Each short convolution of an LFM2 takes what it convolved at the last `conv_L_cache - 1` positions (its gated input `B * x`; `past.<layer>.conv`, `(batch, width, conv_L_cache - 1)`) and returns the same for the last positions after the new tokens (`new.<layer>.conv`), which the backend passes to the next step in its place. The backend keeps the cache in buffers that it grows 64 positions at a time, writes the new keys and values into them after each step, and passes them back as they are, so a step reads the cache where it lies rather than copying all of it. The keys are read through a product with the transposed keys, which ONNX Runtime turns into one product that reads them in place at its default optimization level; `session_options` with `graph_optimization_level` below `ORT_ENABLE_EXTENDED` leave a transpose, a copy of the keys at every step. The batch size, the input length and the buffer length are dynamic, so the same graph takes the whole prompt in one run and then one token per run. It is exported in float32 with the dynamo exporter (`torch.onnx.export(..., dynamo=True)`) at opset 20, which ONNX Runtime 1.20 and later run. `export_onnx_model` raises `ValueError` for a model whose step it does not write: another Transformer than GPT-2, Llama or LFM2, an LFM2 without an attention layer (transformers cannot run it with a cache, against which the export is checked), a GPT-2 with cross-attention, a Transformer that attends in both directions (`is_causal: false`) or within a window (`sliding_window`, or `layer_types` other than `full_attention`, and `conv` for an LFM2), or a rotary embedding of `rope_type` `'dynamic'`, whose frequencies change with the input's length. Run such a model with the `torch` backend. Before it writes the file, the export also runs the graph on a prompt of 4 tokens and then 3 tokens one at a time, and compares its scores with the model's own forward: a difference above 1e-3 times the largest score (at least 1) raises `ValueError`, so that a setting of the Transformer that the step does not read fails the export instead of giving other scores. Exports that score as the model differed by 2e-6 times the largest score or less. The check took 0.07 s of a 4.5 s export of the 4-layer model below on an Apple M1 Max.
- `onnx/export_config.json`: the format of the graph's inputs and outputs (2), the opset, the versions of torch, onnx, onnxscript and onnxruntime, the names of the inputs and outputs, and the SHA-256 of the `model.safetensors` it was exported from.

The attention biases hold 0 where a position may attend and minus infinity where it may not, per row: one over the cache buffers, `(batch, buffer length)`, and one among the new tokens, `(batch, new tokens, new tokens)`. So the rows of a batch may hold histories of different lengths. `OnnxBackend.logits(input_ids, position_ids, attention_mask)` takes an `attention_mask` of the new tokens, 1 for a token and 0 for padding: a padded position takes a place in every row's cache, but no later position of its row attends to it. A model with short convolutions (LFM2) refuses a padded position with `ValueError`, since a convolution reads every position of its row: score such rows one at a time. `StaticLMGenerator` passes none, as its rows all have the same length.

To decode more than one token per call (verifying drafts, or denoising a block of masked positions), export with `export_onnx_model('path/to/model', scores='chosen')`. That graph takes one more input after `new_bias`, `score_positions` `(batch, K)`, the indices of the new tokens to score, and returns `(batch, K, V)` scores; each LFM2 short convolution returns every input it convolved, `(batch, width, conv_L_cache - 1 + new tokens)`, so that the backend can keep its state after any new token. `OnnxBackend.score(input_ids, position_ids, positions=..., new_bias=..., commit=...)` runs it: `positions` picks the scored tokens, `new_bias` is a `(batch, new tokens, new tokens)` bias of your own (causal by default; every new token attends to every kept one), and `commit` keeps the first `commit` new tokens in the cache and leaves the cache as it was for the rest (`commit=0` changes nothing); the kept tokens must not attend to the others, which `score` refuses with `ValueError`. The chosen graph is written to `onnx/model.onnx` in place of the default one. On the default graph (`scores='last'`) `score` scores the last token only, and keeps all or none of the new tokens of a model with short convolutions; it raises `ValueError` otherwise. `logits`, `StaticLMGenerator` and `staticlm serve` (with or without `--continuous_batching`) run either graph, and `export_dynamic_quantized_onnx_model` quantizes either. The default graph is unchanged: its nodes and weights are those `export_onnx_model` wrote before `scores` existed.

Against format 1, on an AMD EPYC 7313P with 4 CPUs (the two alternating, 3 rounds, medians), with the trained 4-layer GPT-2 of the tables on this page: a decode step at a context of 448 to 510 tokens took 13 to 24% less time, and at 1 to 64 tokens the change, -8% to +6%, was within the run-to-run range. Generating 256 tokens from a prompt of 16 took, per new token, 0.879 → 0.803 ms on 1 thread and 0.656 → 0.531 ms on 4 with the int8 output layer, and 1.761 → 1.642 ms and 1.101 → 0.987 ms in float32. With 6 layers: 1.283 → 1.173 ms and 1.043 → 0.870 ms (int8), 2.104 → 2.065 ms and 1.461 → 1.313 ms (float32). Both formats gave the same greedy tokens, in float32 and in int8.

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` exports a Hugging Face Hub model and uploads `onnx/` to its repository, as a pull request with `create_pr`.

`StaticLMGenerator.from_pretrained(..., backend='onnx')` looks for the ONNX file under the model's root and then under `onnx/`, as sentence-transformers does. When there is no `model.onnx`, it exports the model in memory, logs a warning, and asks you to save the export with `export_onnx_model`, so that the next load does not export again. Any other `file_name` that is not found, such as a quantized file, raises `FileNotFoundError` instead of exporting the float model in its place. A model of 2 GiB of weights or more cannot be exported: ONNX would need external data, which the export does not write.

An ONNX file is refused with `ValueError`, which says to export again or to pass `model_kwargs={'export': True}`, when:

- it has no `export_config.json` beside it, or the config names another graph format or opset. A file exported before the format was recorded has none, and is refused: its graph took the whole cache and returned it with the new keys and values at every step.
- the model's `model.safetensors` is not the file it was exported from, as when you train on and save into the same directory. In a local directory the file's SHA-256 is compared. On the Hub, the hash the Hub records for the file is compared, without downloading it. When the Hub cannot be reached (offline, or a machine without internet), nothing is compared: the files of one cached revision come from one commit.
- its inputs and outputs are not those `export_onnx_model` writes.

On a machine without internet, set `HF_HUB_OFFLINE=1`. Without it, huggingface_hub retries its first request to the Hub before it reads the cache: a load of a cached model waited about 23 seconds in one measurement.

The `onnx` extra installs onnxruntime, onnx and onnxscript. On 2026-12-02, onnxruntime had no wheel for Python 3.15; use Python 3.12 to 3.14 for this backend.

## Quantize to int8

`model_kwargs={'quantize': 'output'}` runs the model with the output layer's weights in int8, and `'linear'` with every linear layer's, using ONNX Runtime's dynamic quantization (`onnxruntime.quantization.quantize_dynamic`: signed int8 weights, one scale per matrix, activations quantized at run time). The backend runs `onnx/model_qint8_<quantize>.onnx`, which `export_dynamic_quantized_onnx_model` writes into the model's directory, exporting `onnx/model.onnx` first if the directory has none:

```python
from staticlm import StaticLMGenerator, export_dynamic_quantized_onnx_model

export_dynamic_quantized_onnx_model('path/to/model')  # writes onnx/model_qint8_output.onnx
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'quantize': 'output'})
```

When the file is missing, the backend quantizes the model the same way in a temporary directory, exporting it first if `onnx/model.onnx` is missing too, and logs a warning that gives the `export_dynamic_quantized_onnx_model` call that saves the file. Neither file is written into the model's directory or the Hub cache. With `export=True` it exports and quantizes afresh even when the files exist. `quantize` with a `file_name` other than `model.onnx` raises `ValueError`; use `file_name` alone for an ONNX file of your own, such as one quantized another way.

`layers` of `export_dynamic_quantized_onnx_model`, and `quantize`, pick the matrices:

- `'output'` (the default): only the output layer's matrices, whose products become the scores with no layer after them (one matrix, two for `static_small`). Writes `onnx/model_qint8_output.onnx`.
- `'linear'`: every linear layer: the input projection, the Transformer's layers and the output layer. Writes `onnx/model_qint8_linear.onnx`.

The embedding tables stay float32 in both: in the same measurement, quantizing only the tables left the step as it was (1.70 ms against 1.73 for `learned` on 1 thread). `push_to_hub=True` and `create_pr=True` upload the file as `export_onnx_model` does, with `onnx/model.onnx` and `onnx/export_config.json` when the repository has none.

A quantized model does not give the greedy tokens of PyTorch, even when its loss barely moves. Measured on one x86 CPU (AMD EPYC 7313P, the process pinned to 4 cores, load average 8 to 12), onnxruntime 1.32.0 and the recipe above, with trained weights (one pass over FineWeb; a `static_small` input and 4 GPT-2 layers of width 256). Dev cross-entropy on 100 blocks of 512 tokens (51,100 scored tokens), scored 20 blocks per batch, as the change from the PyTorch forward on the same tokens. Same tokens: how many of 200 prompts (16 tokens, 64 new tokens) gave exactly the greedy tokens of `generate`. Step: the decode step in ms, a prompt of 16 tokens and 256 steps, median of 5 interleaved runs, with `num_threads` set to 1 and to 4 (4 is also the default there: the process could use 4 CPUs).

| Output layer | File | MB | Dev cross-entropy change | Same tokens of 200 | Step, 1 thread | Step, 4 threads |
|---|---|---|---|---|---|---|
| `learned` | `model.onnx` | 82.2 | 0.0000 | 200 | 1.73 | 0.88 |
| | `layers='output'` | 59.4 | +0.0043 | 64 | 0.71 | 0.45 |
| | `layers='linear'` | 49.8 | +0.0238 | 26 | 0.46 | 0.40 |
| `small_only`, 128 learned columns | `model.onnx` | 67.2 | 0.0000 | 200 | 1.00 | 0.57 |
| | `layers='output'` | 55.8 | +0.0095 | 49 | 0.61 | 0.43 |
| | `layers='linear'` | 46.0 | +0.0361 | 19 | 0.42 | 0.39 |
| `small_only`, 64 learned columns | `model.onnx` | 59.6 | 0.0000 | 200 | 0.72 | 0.46 |
| | `layers='output'` | 53.8 | +0.0055 | 62 | 0.58 | 0.43 |
| | `layers='linear'` | 44.1 | +0.0261 | 21 | 0.41 | 0.39 |
| `static`, rows of potion-base-2M scaled to length 1 | `model.onnx` | 59.6 | 0.0000 | 200 | 0.71 | 0.46 |
| | `layers='output'` | 53.8 | +0.0005 | 172 | 0.56 | 0.42 |
| | `layers='linear'` | 44.1 | +0.0156 | 80 | 0.40 | 0.39 |

In this table, all seed-0 runs, `'output'` raised the loss by 0.0005 to 0.0095 and made the step 1.2 to 2.4 times as fast on 1 thread. That range is not a bound. Six more runs, trained the same way with another seed or another depth and measured the same way (the process pinned to the cores of one L3 group), gave:

- `learned` output: `'output'` raised the loss by 0.004 to 0.006 on all five models measured (4 layers with seeds 0, 1 and 2; 6 and 8 layers), with the step at 1 thread going from 1.68–1.72 to 0.73–0.75 ms with 4 layers, 2.13 to 1.26 ms with 6 and 2.58 to 1.78 ms with 8.
- `small_only` with 64 learned columns: `'output'` raised the loss by 0.0055 with seed 0 but by 0.058 and 0.045 with seeds 1 and 2, with the step going from 0.69–0.74 to 0.59 ms.
- `'linear'` raised the loss by 0.016 to 0.16 over these models, for a step of 0.40 to 0.85 ms. In the 6-layer model, nearly all of its +0.16 came from two matrices of one attention block: quantizing one matrix at a time (scored on 40 blocks) cost +0.041 and +0.071 for those two and +0.005 or less for every other, and every linear layer but those two cost +0.017. The 4- and 8-layer models had no such matrix.

So measure your own model's loss before you use a quantized file, with the snippet below: always for `'linear'`, whose cost depends on the model, and for `'output'` too, which stays the default but cost +0.045 and +0.058 on two of the models above.

The loss of a quantized graph also depends on how many texts are scored together: ONNX Runtime's dynamic quantization takes one scale for the activations of a whole input, the batch included, so a row's scores depend on the rows beside it. Every loss above was scored 20 blocks per batch. Scored one block at a time, as the generation of one text runs the model, the same ten models gave (`staticlm eval --backend onnx --quantize ... --per_device_eval_batch_size 1` against 20, the same 100 blocks, AMD EPYC 7313P, `num_threads` 4; the float graph scored as PyTorch at both batch sizes):

| Model | `'output'`, batch 1 | `'output'`, batch 20 | `'linear'`, batch 1 | `'linear'`, batch 20 |
|---|---|---|---|---|
| `learned`, 4 layers, seed 0 | +0.0028 | +0.0043 | +0.0773 | +0.0238 |
| `learned`, 4 layers, seed 1 | +0.0050 | +0.0061 | +0.0356 | +0.0391 |
| `learned`, 4 layers, seed 2 | +0.0042 | +0.0046 | +0.0141 | +0.0164 |
| `learned`, 6 layers | +0.0029 | +0.0042 | +0.1657 | +0.1607 |
| `learned`, 8 layers | +0.0051 | +0.0058 | +0.0156 | +0.0179 |
| `small_only`, 128 learned columns | +0.0084 | +0.0095 | +0.0333 | +0.0361 |
| `small_only`, 64 learned columns, seed 0 | +0.0052 | +0.0055 | +0.0206 | +0.0261 |
| `small_only`, 64 learned columns, seed 1 | +0.0548 | +0.0579 | +0.0849 | +0.0929 |
| `small_only`, 64 learned columns, seed 2 | +0.0436 | +0.0451 | +0.0611 | +0.0633 |
| `static`, rows of potion-base-2M scaled to length 1 | +0.0006 | +0.0005 | +0.0140 | +0.0156 |

For `'output'` the two batch sizes differ by 0.0031 at most, and the `learned` output loses 0.003 to 0.005 at batch 1. For `'linear'` they differ by 0.008 at most on nine of the models, but on one a block at a time lost three times as much (+0.077 against +0.024), so score it at the batch size you will run. The large losses are the model's and not the batch's: `small_only` with 64 learned columns at seeds 1 and 2 and `'linear'` on the 6-layer model lose as much one block at a time. The snippet below scores one block at a time.

These numbers come from x86 CPUs and one quantization recipe. On an older x86 (Intel Xeon E5-2620 v4, the whole node, the process pinned to 4 cores), the two seed-0 models tried gave the same losses and greedy counts as above, with the step at 1 thread going from 4.40 to 2.07 ms (`learned`) and from 2.08 to 1.43 ms (64 learned columns). On an Apple M1 Max (Arm), with the same trained weights and metric but threads not pinned and other load on the machine (so read the step times as ratios within the run), `'output'` raised the loss by 0.0043 (`learned`) and 0.0055 (`small_only`, 64 learned columns) and took the step at 1 thread from 1.44 to 0.89 ms and from 0.83 to 0.74 ms; `'linear'` raised it by 0.021 and 0.023, for steps of 0.65 and 0.47 ms. Per-channel quantization (one scale per column) raised the loss of one of these models by 0.76, so it is not offered.

Score held-out text with the float file and with the quantized ones, and compare.

```python
import numpy as np

from staticlm import StaticLMGenerator


def cross_entropy(path: str, quantize: str | None, blocks: list[np.ndarray]) -> float:
    """Mean next-token cross-entropy over `blocks`, each a (1, T) int64 array of token ids."""
    backend = StaticLMGenerator.from_pretrained(path, backend='onnx', model_kwargs={'quantize': quantize}).backend
    total, count = 0.0, 0
    for block in blocks:
        backend.reset()
        for t in range(block.shape[1] - 1):
            logits = backend.logits(block[:, t : t + 1], np.array([[t]]))[0].astype(np.float64)
            total += np.logaddexp.reduce(logits) - logits[block[0, t + 1]]
            count += 1
    return total / count


from pathlib import Path

from transformers import AutoTokenizer

from staticlm import export_dynamic_quantized_onnx_model

# Held-out text the model was not trained on: 100 blocks of 512 tokens or more give a stable comparison.
tokenizer = AutoTokenizer.from_pretrained('path/to/model')
ids = tokenizer(Path('held_out.txt').read_text(), add_special_tokens=False, return_tensors='np')['input_ids']
blocks = [ids[:, i : i + 512] for i in range(0, ids.shape[1] - 511, 512)]
export_dynamic_quantized_onnx_model('path/to/model', layers='linear')
for quantize in (None, 'output', 'linear'):
    print(quantize, cross_entropy('path/to/model', quantize, blocks))
```

A quantized file is checked like `onnx/model.onnx`: it shares the `export_config.json` beside it, and it also records in its metadata the SHA-256 of the weights it was quantized from. It is refused with `ValueError` when that differs from what `export_config.json` records, as after training on and exporting `onnx/model.onnx` again: quantize again then. It also records the format of the graph it was quantized from, and is refused when that is not the current one, as for an int8 file of format 1 left beside a float graph exported again.

## Options of the onnx backend

Pass them as `model_kwargs`, under the names sentence-transformers uses where it has one:

| Key | Default | Meaning |
|---|---|---|
| `file_name` | `model.onnx` | The ONNX file, under the root or `onnx/`; a path such as `onnx/other.onnx` also works. |
| `quantize` | `None` | `'output'` or `'linear'`: run `onnx/model_qint8_<quantize>.onnx`, quantizing in memory when it is missing. Not with another `file_name`. See [Quantize to int8](#quantize-to-int8). |
| `provider` | `CPUExecutionProvider` | The ONNX Runtime execution provider. |
| `provider_options` | `None` | A dict of the options of `provider`, passed to ONNX Runtime with it. |
| `session_options` | `None` | An `onnxruntime.SessionOptions`, used as given for every ONNX Runtime setting. Not with `num_threads`: the default thread count then does not apply. |
| `export` | `False` | Export from the PyTorch weights even if the ONNX file exists. Not with another `file_name`, which it would not run. |
| `num_threads` | the smaller of 4 and the CPUs the process may use | ONNX Runtime's `intra_op_num_threads`; `0` takes ONNX Runtime's default. See [Thread count](#thread-count). |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

For the `torch` backend, `model_kwargs` are the keyword arguments of `StaticLMForCausalLM.from_pretrained`, such as `dtype`.

## Thread count

By default the `onnx` backend runs ONNX Runtime on the smaller of 4 and the number of CPUs the process may use: those of its CPU affinity where the platform has one (Linux), else all of the machine's. ONNX Runtime's own default, which `num_threads=0` asks for, starts a thread per physical core of the machine and pins each to a core. When the process may use only some of the CPUs, as in a Slurm job, a container with a CPU set or under `taskset`, that default is slow, and ONNX Runtime prints `pthread_setaffinity_np failed` for each thread it could not pin. A thread count set explicitly pins nothing. With `session_options`, the backend sets no thread count: set `intra_op_num_threads` on the options, or the session takes ONNX Runtime's own default with the slowdown above.

Decode step in ms with trained weights in float32, batch 1, a prompt of 16 tokens, 256 new tokens, median of 5 runs, onnxruntime 1.32.0, no pinning by the caller. The AMD row gives the range of two runs.

| Machine | Output layer | ONNX Runtime's default | 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|---|
| AMD EPYC 7313P, 16 of 32 logical CPUs usable | `learned` | 4.53 to 7.65 | 1.72 to 1.74 | 0.79 to 0.90 | 0.78 to 0.84 |
| same | `small_only`, 64 learned columns | 1.12 to 1.31 | 0.76 to 0.77 | 0.56 to 0.70 | 0.75 to 0.78 |
| Intel Xeon E5-2620 v4, all 16 logical CPUs | `learned` | 2.08 | 4.42 | 2.21 | 2.07 |
| same | `small_only`, 64 learned columns | 1.57 | 2.01 | 1.28 | 1.24 |
| Apple M1 Max, all 10 logical CPUs | `learned` | 0.96 | 1.41 | 1.02 | 1.09 |
| same | `small_only`, 64 learned columns | 0.69 | 0.78 | 0.72 | 0.67 |

Against the fastest setting of each run, ONNX Runtime's default took 1.6 to 9.7 times as long under the restricted CPU set and 1.0 to 1.3 times on the whole machine. 4 threads took 1.0 to 1.2 times everywhere, and 1 thread up to 2.2 times. More threads do not always help at batch 1: each decode step is a few small matrix-vector products, and threads add their own overhead. The fastest count depends on the machine and the model: in the measurement at the top of this page, 2 threads were fastest for `small_only` with 64 learned columns and for `static` over potion-base-2M. Measure yours, with `num_threads` of 1, 2, 4 and 8 and with `0`.

## Measure a backend from the command line

`staticlm eval --backend` scores held-out blocks the way the generator runs the model, and times its decode step:

```bash
staticlm eval --model_name_or_path outputs/causal_lm --output_file eval.json --validation_file dev.parquet \
    --backend onnx --num_threads 4 --quantize output --per_device_eval_batch_size 1 --max_eval_samples 100
```

The model is loaded with `StaticLMGenerator.from_pretrained(..., backend=...)`, and each block is fed to the backend one token at a time with its cache, on the CPU, as `generate` feeds it but with the block's own next token in place of a generated one. The inputs and the cache stay numpy arrays on the host, so the result's `device` is `cpu`; with a `--provider` other than `CPUExecutionProvider`, each step also copies them to that device and back, and `decode_step_ms` includes the copies. The `onnx` settings are flags of the same names: `num_threads`, `quantize`, `file_name`, `provider` and `export`. `session_options` and `provider_options` are objects, so they are set from Python only. `torch` takes no setting: its thread count is a setting of the whole process (`torch.set_num_threads`), which a command line flag would change for the caller of `evaluate` too, so set `OMP_NUM_THREADS` in the environment instead. A setting is an error without `--backend` or with the other backend, unless it is given at its default value, such as `--export false`. `packing` and `evaluator_name_or_path` change what is measured and are refused with `--backend`; `bf16` is ignored, as on a CPU. The result records `backend`, the settings given (`backend_settings`), and what the numbers depend on: `backend_batch_size` and `backend_num_threads`, the thread count the backend ran with (`torch.get_num_threads()` for `torch`; the session's `intra_op_num_threads` for `onnx`, whose default differs by machine, and 0 for ONNX Runtime's own default). It holds two metrics:

- `ce`: the mean cross-entropy of each block's next tokens, the first token not scored, defined as without `--backend`. With `--backend torch` and a float32 model it is the `ce` of the full forward up to float rounding.
- `decode_step_ms`: the time of one step of a batch, the mean wall time of one call of the backend over the steps of the batch's blocks but the first, whose context is 2 to `block_size - 1` tokens. The first step, on an empty cache, is left out. The steps are teacher-forced over the whole block, so the context runs to 511 tokens for blocks of 512; the step times in the tables above come from a prompt of 16 tokens and 256 new tokens, and do not compare with it. Each batch gives one value, so its mean and interval are over the batches, not the blocks; a last batch smaller than the others is left out, unless it is the only one. With `--per_device_eval_batch_size 1`, it is the time for one text.

The loss an int8 graph adds is the difference of two runs on the same blocks: `ce` with `--quantize output` minus `ce` with `--backend onnx` alone. It depends on the batch size, because ONNX Runtime's dynamic quantization takes one scale for the activations of the whole batch. On the `learned` model of the table above, on an Apple M1 Max, over 100 blocks of 512 tokens (`--add_special_tokens false`, as measured there), `--backend onnx` gave 4.2028, the `ce` of the full forward, and `--quantize output` gave 4.2056 (+0.0028) with `--per_device_eval_batch_size 1` and 4.2070 (+0.0043) with 20, the batch size of the Apple M1 Max measurement above, which it reproduces. Batch 1 is what the generation of one text sees. The step time depends on the load of the machine; compare runs made one after another, and read them as ratios.

## Add a backend

See [extending.md](extending.md#add-a-generation-backend).
