# Configuration

`staticlm train` takes its arguments the way transformers' example script `run_clm.py` does: three dataclasses read by `HfArgumentParser`, with the names of `TrainingArguments` and `run_clm.py`. `staticlm eval` reads its own the same way, into two dataclasses, one of which is the data arguments shared with `staticlm train`.

## Training (`staticlm train`)

```bash
staticlm train [CONFIG] [--flag value ...]
```

`CONFIG` is an optional flat YAML (`.yaml`, `.yml`), JSON (`.json`) or TOML (`.toml`) file that maps argument names to values; its suffix picks the parser. Flags on the command line override its values. A key or flag that is no argument is an error that names it, and so is a file its parser rejects. Flags are converted to the argument's type by argparse. Values in the file are converted by pydantic (in its lax mode): the string `"false"` is the bool `false`, the string `"1e-3"` the float 0.001, and an int is accepted where a float is expected. A value that cannot be converted, a bool given for a number, or a value outside the argument's range is an error that names the argument; the command prints the errors of the first failing check (reading the file, its unknown keys, the checks across arguments, then the values) and exits with status 1. `staticlm train --help` lists every argument with its default.

The three formats give the same arguments for the same content, as these three files do. They differ in a few values:

- YAML reads a number with an exponent as a float only with a decimal point and a signed exponent; it reads `1e-3` and `1.0e3` as strings, which a float argument then converts. JSON and TOML read `1e-3` as a number.
- TOML has no null. Leave a key out to keep its default.
- YAML and TOML read an unquoted date such as `2026-12-02` as a date, which is an error for a string argument. Quote it.
- A dict argument such as `lr_scheduler_kwargs` is a mapping in YAML, an object in JSON, and a table or an inline table in TOML.

```yaml
static_model_name_or_path: minishlab/potion-base-8M
config_name: examples/config/model/lm_static.json
dataset_name: Salesforce/wikitext
dataset_config_name: wikitext-103-raw-v1
output_dir: outputs/small
learning_rate: 1.0e-3
lr_scheduler_type: warmup_stable_decay
lr_scheduler_kwargs:
  num_decay_steps: 3000
  decay_type: linear
```

```json
{
  "static_model_name_or_path": "minishlab/potion-base-8M",
  "config_name": "examples/config/model/lm_static.json",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "output_dir": "outputs/small",
  "learning_rate": 1e-3,
  "lr_scheduler_type": "warmup_stable_decay",
  "lr_scheduler_kwargs": {"num_decay_steps": 3000, "decay_type": "linear"}
}
```

```toml
static_model_name_or_path = "minishlab/potion-base-8M"
config_name = "examples/config/model/lm_static.json"
dataset_name = "Salesforce/wikitext"
dataset_config_name = "wikitext-103-raw-v1"
output_dir = "outputs/small"
learning_rate = 1e-3
lr_scheduler_type = "warmup_stable_decay"

[lr_scheduler_kwargs]
num_decay_steps = 3000
decay_type = "linear"
```

```bash
staticlm train examples/config/train/lm_static.yaml --max_steps 100 --config_overrides input_embedding=static_unit
```

Logging follows `run_clm.py`: INFO from StaticLM and transformers on the main process (set `--log_level` to change it), WARNING on the other processes. Importing `staticlm` as a library does not change your logging configuration.

The shipped files are under `examples/config/train/`: `lm_baseline.yaml`, `lm_static.yaml` and `lm_static_tied.yaml` for the language models; `mlm_static.yaml` for the masked language model; `lm_baseline_fineweb_packed.yaml` and `mlm_static_fineweb_packed.yaml` for packing; `lm_static_distributed.yaml` for multi-GPU runs. The configs of the research models are in `research/config/` (see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md)).

### Where each argument is described

`staticlm train --help` lists every argument with its default and what it does, in three groups:

- Model (`ModelArguments`): the static model, the model config and the overrides
- Data (`DataTrainingArguments`): the arguments of transformers' `run_clm.py` and `run_mlm.py` (v4.55.0), with their names and defaults
- Training (`StaticLMTrainingArguments`): `transformers.TrainingArguments` plus `global_batch_size`, `use_muon`, `muon_learning_rate` and `muon_momentum`

`staticlm schema train` gives the same arguments as a JSON Schema ([below](#config-file-schema-staticlm-schema)). The rest is described where it is used:

| Topic | Where |
|---|---|
| The fields of a model config file (`config_name`): `input_embedding`, `output_embedding`, `output_small_size`, `output_embedding_size`, `output_static_unit`, `text_config` | [`StaticLMConfig`](../api/models.md#staticlmconfig) in the API reference, and [architecture.md](../conceptual/architecture.md#language-model) for what each mode computes |
| How the text becomes blocks, and where StaticLM differs from `run_clm.py` | [training.md](training.md#data) |
| The datasets cache and nodes without internet access, the static model included | [training.md](training.md#cache-and-offline-nodes) |
| `train_blocks`, `validation_blocks`, and `staticlm tokenize`, which writes the directories they read | [training.md](training.md#token-block-directories) |
| `mlm`, `mlm_probability` | [training.md](training.md#masked-language-model) |
| `packing` and its options | [training.md](training.md#packing) |
| `logging_nan_inf_filter` | [training.md](training.md#steps-that-wait-for-the-gpu) |
| `use_muon` and the Muon arguments | [training.md](training.md#optimizer) |
| What the saved model holds, and its record of where the tables came from | [training.md](training.md#saving-and-sharing), [architecture.md](../conceptual/architecture.md#hugging-face-integration) |
| `global_batch_size`, `deepspeed` | [distributed.md](distributed.md) |
| `report_to` and the trackers' environment variables | [tracking.md](tracking.md) |

### Rules that the help does not state

- `dataset_name`, `train_file` or `train_blocks` is required.
- `config_overrides` applies its `key=value` pairs to the model config after it is read, also on top of `config_name` (unlike `run_clm.py`). It cannot reach into `text_config`; use `text_config_overrides` with the Transformer's own names (`n_layer=4` for GPT-2). A flag replaces the whole string from the file, so repeat the pairs you want to keep.
- A model config file with a key its config class lacks, and a value the model rejects (an unknown `input_embedding`, for example), are errors before training starts. A model config that states `output_embedding_size` needs `output_static_model_name_or_path`, and that model's table must have this width.
- A list argument such as `label_names` takes several values after one flag: `--label_names start_positions end_positions`. `report_to` is the exception: on the command line it takes one integration or `all` (`--report_to wandb tensorboard` is an error, and `--report_to wandb,tensorboard` is read as one name). Give several in the config file as a list, `report_to: [wandb, tensorboard]` (see [tracking.md](tracking.md#turn-it-on)).
- These combinations are refused while the arguments are read, under `invalid arguments`, with a message that names the arguments:
  - `dataset_name` with `train_file` or `validation_file`
  - `train_blocks` or `validation_blocks` with an argument that reads or cuts text: `dataset_name`, `dataset_config_name`, `train_file`, `validation_file`, `validation_split_percentage`, `keep_linebreaks`, `streaming`, `preprocessing_num_workers`, `overwrite_cache` or `packing`
  - `mlm_probability` other than 0.15 without `mlm: true`
  - `packing_strategy` other than its default `bfd_split`, or `packing_mask_document_starts: false`, without `packing: true`
  - `packing` with `streaming`
  - `packing_mask_document_starts: false` with `mlm`
  - `streaming` with `preprocessing_num_workers` or `overwrite_cache`
  - `global_batch_size` with `per_device_train_batch_size` or `auto_find_batch_size`
  - `use_muon` with `deepspeed`
- `train_file` and `validation_file` with different extensions are refused too, but the message names the files, not the arguments: `the data files are read by one datasets builder, so need one extension: {'train': 'a.txt', 'validation': 'b.json'}`.
- `static_model_revision` or `output_static_model_revision` with a local directory passes the argument check. The command stops when it builds the model, with a message that names the directory and not the argument, the same for the input and the output model: `<directory> is a local directory, so revision='main' cannot apply to it`. `output_static_model_revision` without `output_static_model_name_or_path` stops there as well: `output_static_model_revision needs output_static_model_name_or_path`.
- `streaming` needs data with a validation split and `max_steps`. The validation split is read only when the Trainer evaluates (`eval_strategy`).

## Defaults taken from transformers and torch

An argument named after one of transformers or torch takes that one's default, so that it behaves as a user of the original expects. These defaults differ from the original on purpose:

| Setting | StaticLM | Original | Why |
|---|---|---|---|
| `lr_scheduler_type` | `warmup_stable_decay` | `linear` (`TrainingArguments`) | The author's choice for training from scratch ([training.md](training.md#learning-rate-schedules)) |
| WSD `decay_type` | `linear` | `cosine` (`get_wsd_schedule`) | The author's choice |
| WSD `num_decay_steps` | 0.3 of the training steps | none, it must be given (`get_wsd_schedule`) | Chosen with the default schedule |
| Attention | full blocks without a mask run SDPA's flash path (`staticlm_sdpa`) | `sdpa` | Faster training, the same results |
| `num_threads` (ONNX) | the smaller of 4 and the CPUs the process may use | 0: ONNX Runtime decides (one thread per physical core, each pinned) | Under a restricted CPU set, ONNX Runtime's default took 1.6 to 9.7 times as long to decode as the fastest thread count |
| `packing_strategy` | `bfd_split` | `bfd` (trl's `pack_dataset`) | `bfd` drops 48% of the tokens of the first 20,000 FineWeb documents at a block of 512 |
| `block_size` left unset | the model's `max_position_embeddings` | capped at 1024 (`run_clm.py`) | A model of 2,048 positions would train at 1,024 without a word |
| `model_type` | `static_lm` | none (`run_clm.py`) | The library trains `static_lm` models |
| `max_new_tokens` (`staticlm eval`) | 64 | `generate`'s `max_length`, 20 | A prompt of 256 tokens would leave nothing to generate |
| `classifier_pooling` | `mean` | `cls` (`ModernBertConfig`) | The default Transformer is causal, so its first token has seen only itself; on bidirectional bodies `mean` also scored higher in a GLUE pilot (GLUE-L4 81.5 against 80.8, one seed) |
| `provider` (ONNX) | `CPUExecutionProvider` | the first available one (sentence-transformers' ONNX backend) | A CPU library: the decode step is checked on CPU only |
| `temperature`, `top_p` (`staticlm serve`) | unset: the model's generation config (greedy by default) | 1 and 1 (OpenAI's completions API) | As transformers' `generate` |
| Muon's weight decay | the Trainer's `weight_decay` (0.0) | 0.1 (`torch.optim.Muon`) | One setting for both optimizers |
| `vocab_size`, `bos_token_id`, `eos_token_id` of the default `text_config` | 1, none, none | 50257, 50256, 50256 (`GPT2Config`) | The static table replaces GPT-2's token table |

The five below took other defaults before; state the old value to keep the old behaviour. `--no_bf16` of `staticlm eval` is gone with the new default; write `--bf16 false`.

| Argument | Before | Now | Taken from |
|---|---|---|---|
| `muon_learning_rate` (`staticlm train`) | 0.02 | 1e-3 | `lr` of `torch.optim.Muon` |
| `per_device_eval_batch_size` (`staticlm eval`) | 256 | 8 | `TrainingArguments` |
| `bf16` (`staticlm eval`) | true | false | `TrainingArguments` |
| `seed` (`staticlm eval`) | 0 | 42 | `TrainingArguments` |
| `logging_nan_inf_filter` (`staticlm train`) | false | true | `TrainingArguments` |

`seed` decides the noise, the sampling and the bootstrap resamples, so the confidence intervals, and with generation (`evaluator_name_or_path`) the sampled scores, of a config that leaves it out change; `bf16` changes `ce` on CUDA. `per_device_eval_batch_size` changes the time of an evaluation, `decode_step_ms` with `backend`, and the `ce` of an int8 graph (`quantize`), which depends on the batch (see [generation.md](generation.md)). The shipped evaluation configs state all three, so their results do not change. `logging_nan_inf_filter: true` makes every step wait for the GPU to check its loss ([training.md](training.md#steps-that-wait-for-the-gpu)); the shipped training configs and the research grids set it to false, so their runs do not change.

## Evaluation (`staticlm eval`)

`staticlm eval` takes `[CONFIG] [--flag value ...]` as `staticlm train` does: an optional flat YAML, JSON or TOML file, flags that override it, and an error for a key or flag that is no argument. It logs as `staticlm train` does, at INFO or the level of `--log_level`: StaticLM's messages to standard output, transformers' to standard error.

See `examples/config/eval/lm.yaml` for the language models, `examples/config/eval/lm_generation.yaml` for generation quality and `examples/config/eval/lm_fineweb.yaml` for a model trained on FineWeb. The command reads the model type from the saved `config.json` and tokenizes with the tokenizer saved next to it.

`staticlm eval --help` lists the arguments in two groups: Eval (`model_name_or_path` and `output_file`, which are required, the batch size, the bootstrap, generation, and the backend with its settings) and Data, the data arguments of `staticlm train` without `train_file`, `train_blocks`, `max_train_samples`, `mlm` and `mlm_probability`. `staticlm schema eval` gives the same as a JSON Schema. What the help does not state:

- `dataset_name`, `validation_file` or `validation_blocks` is required.
- A language model also generates when `evaluator_name_or_path` names a saved `static_lm` model that scores the continuations (see [training.md](training.md#generation-quality)). `prefix_length`, `max_new_tokens` and `temperatures` without it are an error.
- With `packing`, `ce` is the mean of the packed rows' means and is not comparable with the `ce` of blocks; `packing` does not combine with `streaming` or generation (see [training.md](training.md#packing)).
- `temperatures` takes several values after one flag (`--temperatures 1.0 0.7`), and they must be distinct.
- `prefix_length + max_new_tokens` must fit in the blocks and in the evaluator's positions. Otherwise the command stops after loading the evaluator: `prefix_length + max_new_tokens is <n>, but the blocks hold <block_size> tokens and the evaluator has max_position_embeddings=<m>`.
- `backend` scores the blocks through a generation backend (see [generation.md](generation.md#measure-a-backend-from-the-command-line)). `num_threads`, `quantize`, `file_name`, `provider` and `export` are settings of `backend: onnx`, and an error without it; `backend: torch` takes none. A setting given at its default value is accepted without `backend`. `packing` and `evaluator_name_or_path` are an error with `backend`, even at their defaults; `bf16` is ignored with it, as on a CPU.

The research models' arguments and metrics (`noise_ratios`, `greedy`, `flow_steps`) belong to the research entry point; see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#configuration).

## Token blocks (`staticlm tokenize`)

`staticlm tokenize [CONFIG] [--flag value ...]` reads its arguments as `staticlm train` does. `text_file`, `static_model_name_or_path`, `block_size`, `output_dir` and `cache_dir` are required; `add_special_tokens`, `append_eos_token`, `keep_linebreaks` and `preprocessing_num_workers` are those of `staticlm train`, and the run that reads the blocks must use the same `add_special_tokens`, `append_eos_token` and `block_size`. See `examples/config/tokenize/fineweb.yaml`, `staticlm tokenize --help`, and [training.md](training.md#token-block-directories) for what the directory holds and how `train_blocks` and `validation_blocks` read it.

## Config file schema (`staticlm schema`)

`staticlm schema tokenize`, `staticlm schema train`, `staticlm schema eval` and `staticlm schema serve` print the JSON Schema of a config file of that command: every argument with its type, default and description, and no other key. No argument is required in the file, since flags can give the rest. `staticlm schema result` prints the schema of the JSON that `staticlm eval` writes. An editor that reads JSON Schema completes and checks a config file with it, for example the YAML extension of VS Code through a comment on the first line of the file:

```bash
staticlm schema train > train.schema.json
```

```yaml
# yaml-language-server: $schema=train.schema.json
static_model_name_or_path: minishlab/potion-base-8M
```

The schema checks the types strictly. A value that the command converts, such as YAML's string `1e-3` for a float argument, is flagged by the editor and still accepted by the command; write `1.0e-3`. The other way round, an argument that takes a name or any string, such as `lr_scheduler_type` or `optim`, passes the schema with any string, and the command rejects a name it does not know. The schemas cover StaticLM's arguments; a research entry point's own arguments are unknown keys to them.
