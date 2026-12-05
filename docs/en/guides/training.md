# Training and evaluation

## Training loop

Training runs on `transformers.Trainer`. StaticLM adds no loop of its own: checkpoints, resuming, logging (`report_to`), seeding, evaluation intervals and bf16 mixed precision are the Trainer's. `report_to: wandb` or `report_to: tensorboard` needs the `tracking` extra (`pip install 'staticlm[tracking]'`); see [tracking.md](tracking.md). `StaticLMTrainer` changes these things:

- `log` adds throughput, the input token count, parameter norm, perplexity and GPU memory to every log, and raises when the logged training loss is NaN or infinite. See [Logged metrics](#logged-metrics).

One optimizer step sees `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size` tokens (32,768 with the shipped configs on one GPU; see [Batch size and memory](#batch-size-and-memory)). With several GPUs, each process reads its own share of every batch; see [distributed.md](distributed.md).

## Data

`staticlm train` and `staticlm eval` prepare text as transformers' example scripts `run_clm.py` and `run_mlm.py` (v4.55.0) do, with their argument names (see [configuration.md](configuration.md#where-each-argument-is-described)):

1. `datasets.load_dataset` reads the text: `dataset_name` (and `dataset_config_name`), a Hub id or a local directory, or the files `train_file` and `validation_file` (`.txt`, one text per line; `.csv`, `.json` or `.parquet`, from the column `text` or else the first column). A local path or an `hf://` path works. Without a validation split, the first `validation_split_percentage` percent (5) of the train split are held out for validation.
2. The tokenizer of `static_model_name_or_path` (`AutoTokenizer`) tokenizes every text and, with `add_special_tokens: true` (the default), puts its special tokens around it: what the tokenizer's own template adds, as `tokenizer(text)` adds it. That is `[CLS]` (id 2) before and `[SEP]` (id 3) after each text for the potion tokenizers, the BOS before each text for a Llama tokenizer, and nothing for GPT-2's. With `append_eos_token: true` the tokenizer's EOS follows every text as well (see [Where a text ends](#where-a-text-ends)).
3. `group_texts` concatenates the tokens of each batch of 1,000 texts and cuts them into blocks of `block_size` tokens (by default, and at most, the `max_position_embeddings` of the model's Transformer). A block can cross the boundary between two texts. The tokens after the last full block of each batch are dropped.
4. The Trainer reads the blocks in a new random order each epoch (seeded by `seed`). `num_train_epochs` counts epochs; `max_steps`, when set, overrides it, and the Trainer starts a new epoch when it runs out of blocks. `max_train_samples` and `max_eval_samples` keep the first blocks only.

Each block holds `input_ids` only. The collator makes the labels: for a causal language model a copy of `input_ids` in each batch (the model shifts them itself), for a masked language model the masked tokens (see [Masked language model](#masked-language-model)).

Where StaticLM differs from `run_clm.py` and `run_mlm.py`:

- Empty and blank texts are skipped. `run_clm.py` would tokenize each as `[CLS] [SEP]`; in wikitext-2's validation split, 1,299 of the 3,760 lines are blank.
- `add_special_tokens: false` keeps the text tokens only. The shipped WikiText-103 configs use it, so that their blocks are the windows the preliminary experiment trained on.
- The blocks keep `input_ids` only, without the tokenizer's `attention_mask` and `token_type_ids`: every block is full, so the mask would be all ones, and a GPT-2 Transformer would add a token-type embedding for `token_type_ids`. `run_clm.py`'s blocks also hold `labels`, a copy of `input_ids`; StaticLM's collator makes that copy in each batch, so the cache holds the blocks once.
- `block_size` defaults to the `max_position_embeddings` of the model's Transformer (512 for the shipped language models) and must not exceed it; `run_clm.py` takes the tokenizer's `model_max_length`, capped at 1,024.
- Files may be `.parquet` (FineWeb), and `dataset_name` together with a file is an error instead of the file being ignored. `train_file` and `validation_file` are read each on its own, so a run that does not evaluate does not read the validation file.
- `streaming` needs data with a validation split (a `validation_file`, or a dataset that has one) and is an error otherwise. `run_clm.py` holds out a stream's rows by their index, which every dataloader worker counts from 0 over its own shards, so training and `staticlm eval` would hold out different rows.
- Only the splits a run uses are tokenized: the train split, and the validation split when the Trainer evaluates (`eval_strategy`). `run_clm.py` tokenizes every split.
- The blocks are stored as lists of exactly `block_size` int32 ids.

The dropped remainders depend on how the texts fall into batches of 1,000 (and on `preprocessing_num_workers`, which splits the texts into that many contiguous shards). On average a batch drops half a block. For FineWeb's file of 1,048,581 documents (about 706M tokens) that is about 1,049 batches x 256 = 270k tokens, or 0.04% of the tokens (estimated; a sample of the first 20,000 documents dropped 320 tokens per batch on average). The old pipeline cut one concatenation of the whole file and dropped fewer than 512 tokens.

The old `train_windows: random` (windows at uniformly random offsets, drawn with replacement) is gone, with nothing in its place: the blocks start at multiples of `block_size` within each batch, and an epoch reads each block once.

### Where a text ends

A causal language model learns to stop only if every text of its training data ends in a token. `staticlm train` finds that token from what the tokenizer puts around a text, not from the names of its special tokens, which need not agree: a BERT tokenizer has no EOS and ends a text with `[SEP]`, GPT-2's has an EOS and adds nothing, and a Llama tokenizer adds its EOS only when it was built with `add_eos_token=True`. Setting `tokenizer.add_eos_token = True` on a tokenizer read from its `tokenizer.json`, as a saved Llama tokenizer is read, rebuilds its template from `add_bos_token`, which reads false there, and so drops the BOS.

| Tokenizer | Around a text | End token the model learns |
|---|---|---|
| BERT WordPiece (potion) | `[CLS] text [SEP]` | `[SEP]` |
| Llama built with `add_eos_token=True`, T5 | `<s> text </s>`, `text </s>` | `</s>` |
| GPT-2, Llama by default | `text`, `<s> text` | none: refused, see below |
| `append_eos_token: true` on GPT-2 or Llama | `text <eos>`, `<s> text </s>` | the EOS |

With `add_special_tokens: true`, a causal language model whose texts would end in no token is refused before any data is read, and the error names what to set: `append_eos_token: true`, which puts the tokenizer's EOS after every text; for a tokenizer whose own `add_eos_token` appends the EOS without dropping its start token (GPT-2's), saving the tokenizer with `tokenizer.add_eos_token = True`; or `add_special_tokens: false`, which trains without an end token, so that generation runs to `max_new_tokens`. `append_eos_token` is refused for a tokenizer without an EOS (the potion tokenizers) and where `add_special_tokens` already ends every text with a token. It is recorded with the data: in `token_blocks.json` of a token block directory and in the record of `train_sources`, written only when true, so a directory made without it holds the file that earlier versions wrote and read.

### Cache and offline nodes

Both `datasets.map` steps (tokenizing, grouping) write Arrow files to the `datasets` cache, `HF_DATASETS_CACHE` (default `~/.cache/huggingface/datasets`), and the next run with the same text, tokenizer, `add_special_tokens` and `block_size` reads them instead of tokenizing again (the other arguments do not change the cache) (`overwrite_cache: true` tokenizes again). The first run also converts the raw text to Arrow there, and downloads Hub data under it. Measured on 20,000 FineWeb documents: the raw text column takes 4.6 bytes per token, the tokenized texts 4.0 and the blocks 4.0 (input_ids as int32), so FineWeb's file of 706M tokens takes about 9 GB plus the 2.15 GB download. Tokenizing it takes about 5 minutes in one process on an Apple M-series laptop (6 s for the 13.7M tokens of the sample); `preprocessing_num_workers` spreads it over processes. Put the cache on a node-local or scratch disk, not on a shared disk that other jobs fill:

```bash
export HF_DATASETS_CACHE=/local/scratch/$USER/hf_datasets
```

On a node without internet access, either point `train_file` and `validation_file` at local copies of the files, or fill `HF_DATASETS_CACHE` on a node with internet access (one run, or `datasets.load_dataset(name, config)`) and set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` on the offline node. The static model (`static_model_name_or_path`, its table and tokenizer, and `output_static_model_name_or_path` when it is set) comes from the Hub cache (`HF_HOME`) the same way: download it with the same `HF_HOME` first, for example `hf download minishlab/potion-base-8M` (add `--revision` when the run pins `static_model_revision`). `streaming: true` reads and tokenizes the text while training or scoring and writes no cache; training then reads the blocks in file order, needs `max_steps`, and every run tokenizes again. `examples/config/eval/lm_fineweb.yaml` uses it to score the first 4,033 blocks of a held-out file without converting the whole file.

The `.bin` files of the old `staticlm-prepare` cannot be read anymore. To get the same data, give the corpus they came from: `dataset_name: Salesforce/wikitext`, `dataset_config_name: wikitext-103-raw-v1` and `add_special_tokens: false` for `wikitext103_potion8m`, or `train_file` and `validation_file` of the two FineWeb parquet files for `fineweb_potion8m` (see `examples/config/train/lm_baseline_fineweb.yaml`). Only the leading blocks are the old windows; after the first batch of 1,000 texts, the remainders above shift every block against them. Validation numbers measured on the old `.bin` windows are therefore not bit-comparable with numbers measured on the new blocks: re-measure every model of a comparison with one pipeline. `staticlm eval` gives the same numbers only for the same blocks. The arguments name files and splits, not ranges of documents: `max_eval_samples: 4033` of `examples/config/eval/lm_fineweb.yaml` takes the old `valid` split (the first 3,000 documents of the validation file), but the old `test` split (documents 3,000 to 6,000) has no equivalent.

### Token block directories

`staticlm tokenize` cuts a text file into blocks once and writes them to a directory that `staticlm train` and `staticlm eval` read in place of the text:

```bash
staticlm tokenize examples/config/tokenize/fineweb.yaml        # data/token_blocks/fineweb_000
staticlm tokenize examples/config/tokenize/fineweb.yaml \
  --text_file hf://datasets/HuggingFaceFW/fineweb/sample/10BT/007_00000.parquet \
  --output_dir data/token_blocks/fineweb_007
staticlm train examples/config/train/lm_baseline_fineweb_blocks.yaml
```

The blocks are those that steps 1 to 3 above cut from the whole file with the same `static_model_name_or_path`, `block_size`, `add_special_tokens`, `append_eos_token`, `keep_linebreaks` and `preprocessing_num_workers`. A token block directory holds the whole file, as `staticlm train` reads a `train_file` when a `validation_file` is named; without one, it holds out the first 5 percent. The directory is what `datasets.Dataset.save_to_disk` writes, one column `input_ids` of `block_size` ids, each stored in the smallest unsigned integer type that holds the vocabulary (uint16 for the 29,528 tokens of the potion tokenizers), and `token_blocks.json`, written last. It records the text file, the static model, the vocabulary size and a SHA-256 of its tokens, the settings and the number of blocks. On the first 19,990 documents of FineWeb's `000_00000.parquet` (26,726 blocks of 512, 13.7M tokens), the directory takes 2.0 bytes per token, and the `datasets` cache that training on the text leaves 12.6.

`cache_dir` takes the Arrow files and the caches of `datasets`, 14.6 bytes per token on that sample, and the downloads of the static model's tokenizer and of an `hf://` file (`cache_dir/hub`; on a node without internet access, fill it there first). Neither `HF_DATASETS_CACHE` nor the Hub cache is written, and `output_dir` gets the result alone. Put `cache_dir` on a node-local disk and remove it afterwards. `output_dir` must not exist or must be empty.

`train_blocks` and `validation_blocks` take one or several directories, read memory-mapped and concatenated in the order given. The ids come out as Python ints, so the batches are those of the text. `max_train_samples` and `max_eval_samples` keep the first blocks of the concatenation. `staticlm eval` takes `validation_blocks` and records it in its JSON.

- The arguments that read or cut text are refused with them: `dataset_name`, `dataset_config_name`, `train_file`, `validation_file`, `validation_split_percentage`, `keep_linebreaks`, `streaming`, `preprocessing_num_workers`, `overwrite_cache` and `packing`. Packing needs whole texts, which the blocks no longer are, and streaming would read again what is memory-mapped already.
- A run with `train_blocks` that evaluates during training needs `validation_blocks`.
- A run stops before training or scoring when a directory has no `token_blocks.json`, holds another number of blocks than it records, or was made with another vocabulary, `block_size`, `add_special_tokens` or `append_eos_token` than the run uses. The vocabulary is checked by its tokens; a change of the tokenizer's template that keeps its tokens (saving it with `add_eos_token=True`, say) is not recorded, so make a new directory after one. An unset `block_size` is the model's `max_position_embeddings`, so a directory of shorter blocks needs `block_size` set to its own.
- It also stops when a block it will read holds an id outside the vocabulary. Only the blocks that `max_train_samples` keeps are checked.
- Reading every block for that check takes time at each start: on the 45.2B tokens of 74 directories of 512 (84 GiB, a network volume), 286 s with nothing in the page cache and 10 s with all of it; opening the directories took another 152 s and 8 s. `staticlm tokenize` therefore reads the blocks it wrote once and writes their largest id to `token_blocks_verified.json`, with the size and modification time of each Arrow file; a run takes the largest id from there instead of reading the blocks. With a record, the check covers all the directory's blocks, not only those `max_train_samples` keeps. A directory whose data files changed in size or modification time after that stops the run, with the command that writes the record again: a copy that keeps modification times to the nanosecond (`cp -a`; `rsync -a` 3.1 or later) keeps the record valid, a plain `cp -r` does not, and an unreadable record stops the run too. For a directory written by an earlier version, `staticlm.data.verify_token_blocks(directory)` writes the record; without one, the blocks are read as before.
- Opening a directory reads the header of every record batch of its Arrow files. `save_to_disk` writes batches of 1,000 rows, 1,392 for a FineWeb file of 1.39M blocks: 2.55 s per directory (three files) with nothing cached on the network volume, against 0.05 s for batches of 100,000 rows. `staticlm tokenize` therefore writes its files again in batches of 100,000 rows (`BATCH_ROWS`) before the record; `staticlm.data.compact_token_blocks(directory)` does the same for a directory of an earlier version; the rows do not change. It keeps each old file beside the new one as `<name>.uncompacted` and returns their paths: over NFS a file renamed over is gone for every node, so delete them only once no run that started before reads the directory. A valid record is kept valid file by file; without one, the directory is verified at the end.

`join_token_blocks: true` reads blocks of `train_blocks` and `validation_blocks` longer than the stored ones without writing the directories again (`train_sources` cut text at `block_size` and take no joined directories): a `block_size` that is a multiple k of their block size (2048 from blocks of 512) reads k consecutive stored blocks as one block, from the memory map, when the batch asks for it. A directory of n blocks gives n // k blocks, and no block spans two directories; `max_train_samples` and `max_eval_samples` count the joined blocks. A `block_size` that is not a multiple of the stored one, or directories of different block sizes, stop the run before it starts. Without `join_token_blocks`, a directory of shorter blocks is refused as before, and the error says how many of its blocks one block would join.

A joined block is a run of the text's tokens except where it spans the end of a batch of 1,000 texts (or of a share of `preprocessing_num_workers`). In the first batch the joined blocks are those that cutting the text at `block_size` gives; after it they are shifted, and each batch keeps every token that cutting at `block_size` keeps and up to k - 1 stored blocks more, since cutting at `block_size` drops up to `block_size` - 1 tokens at a batch's end and the stored blocks fewer than one stored block. Writing the directory dropped the tokens after the last full stored block of each batch, fewer than one stored block, the end of the batch's last text and its `[SEP]` among them. A joined block that spans such an end holds a text cut short and then the `[CLS]` of the next batch's first text. There is at most one such block per batch: on FineWeb, where a batch gives about 1,300 blocks of 512, at most about one in 330 joined blocks of 2,048, and fewer where a batch happens to end at a joined block's end. A run on joined blocks and a run on blocks of 2,048 cut from the text are not the same run; compare runs on one of the two forms. `evaluate_language_model` and the Trainer read joined blocks as any other rows; a `span_lm` model of the research code is refused with them.

Files written one by one do not give the blocks of one run on all of them: each file drops the remainder of its own last batch of 1,000 texts, and `preprocessing_num_workers` divides each file, not all of them, into shares. Compare runs on one of the two forms.

### Reading sources while training

`train_sources` trains on data it never stores whole: each source, `NAME=PATH[,PATH...]`, is a list of Parquet files (local, or URLs such as `hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet`; a glob expands in sorted order) and token block directories, read in the order given. Worker processes (`source_workers`, the usable CPUs less one by default) tokenize the texts of every 1,000 rows as steps 1 to 3 above cut a batch of 1,000 texts, so a file that holds no blank text gives the blocks `staticlm tokenize` writes for it. A thread assembles the blocks into a bounded queue ahead of the training loop, and remote files are downloaded two ahead into `source_cache_dir` (a temporary directory by default) and removed once read.

```yaml
train_sources:
  - web=hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet
  - books=data/token_blocks/books
train_source_weights: [3, 1]      # 3 blocks of web, then 1 of books, in every 4
max_train_samples: 1000000        # blocks; max_steps follows from it
dataloader_num_workers: 0         # the sources run processes of their own
```

- Order: the blocks of every 16 consecutive units (1,000 rows, or 1,024 blocks of a directory) are shuffled together, by a permutation that `data_seed` (else `seed`) fixes. A budget (`max_train_samples`) reads the first blocks of each source that its share covers, the same blocks as `max_train_samples` of the same files stored as token blocks; a larger budget reads every block of a smaller one. The order is not the stored path's, which shuffles the whole budget.
- Mixing: the sources alternate block by block in a fixed pattern holding `train_source_weights` blocks of each in every `sum(weights)` blocks, and every training log has `source_tokens/<name>`, the tokens each source gave so far. `source_exhausted` says what happens when a source has no blocks left: `error` (the default) stops training, `repeat` reads its files again with new permutations.
- Resuming: a run resumed from a checkpoint starts at the block after the checkpoint's step, without reading the blocks before it again (the Trainer's `ignore_data_skip` is set), and with the random state of the checkpoint, restored after the first batches are read as the Trainer does where it skips data (it would otherwise restore it before the data loader draws its seed from it). The blocks of every unit read are counted in `<output_dir>/data_sources`, with `data_sources.json`, the record of the sources and settings; a resume on other sources or settings stops.
- Failures: a download that fails is tried again for up to an hour, each failure logged; a training loop that waits five minutes for data logs a warning, and again every five minutes. The record keeps the paths, not the files' contents: pin a revision in `hf://` paths (`hf://datasets/<repo>@<commit>/...`) so that a resume reads the files the run started with.
- Many sources: with `source_download: false` a remote file is not downloaded; each unit's row groups are read over the network, so a mixture of a hundred sources needs no disk. Each tokenizing process reads every source and keeps the footer of the file each source is reading (about 10 MB parsed for one FineWeb file), so its memory grows with the number of sources and not as the sources move on to later files. Each source reads two windows ahead, so such a mixture takes `source_window_units: 1` (the crawls already alternate block by block): memory and the time to the first block grow with sources times window. A failed read is tried again for up to an hour. `research/tools/fineweb_crawls.py` writes FineWeb's crawls as sources weighted by size, and `research/tools/stream_rate.py` measures the rate a mixture delivers on the CPUs alone.
- Held-out documents: `source_exclude_ids` names a text file of document ids, one a line; Parquet rows whose `id` column is listed are left out before tokenizing (token block directories hold no ids and are read whole). The record keeps the list's hash, so a resume with another list stops, and every training log has `source_excluded/<name>`, the listed ids found so far, each counted once (the units read ahead included, so at the end an upper bound of the listed documents the run would have read); `<output_dir>/data_sources/<name>.excluded.txt` lists them. The `id` column must hold strings: a list of ids in another form than the files' (FineWeb's are `<urn:uuid:...>`) matches nothing, so a count that stays 0 means the list does not fit the files.
- Only the main process reads the sources, and hands each process its share (accelerate's `dispatch_batches`, the default); `dispatch_batches: false` and DeepSpeed AutoTP are refused.

Every training log also has `data_wait_share`, the share of the steps' time that the training loop waited for a batch, on any data path. The GPU may still be running the steps queued before the wait, so this bounds the GPU's idle time from above: a high share with a busy GPU is harmless, a high share with an idle one means the data path is too slow.

### Packing

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/packing-dark.svg">
    <img alt="Three texts of 6, 5 and 4 tokens and one padding token are packed into one row of 16 tokens. document_ids gives each token's text (-1 for the padding), and position_ids restart at 0 with each text. The attention masks are block diagonal: under a causal Transformer (GPT-2) each block is lower triangular, under a bidirectional one (BERT) each block is full, and no token attends across a text boundary." src="../../_static/brand/diagrams/packing-light.svg" width="830">
  </picture>
</p>

`packing: true` packs whole texts into rows instead of cutting their concatenation into blocks, and lets each token attend only to the tokens of its own text. It needs trl 1.19 or later (`pip install 'staticlm[packing]'`) and a `static_lm` model whose Transformer attends to the whole sequence in every layer, such as GPT-2 or BERT. A Transformer with windowed layers (ModernBERT's `local_attention`, a `sliding_window`) is refused before any text is tokenized: set `packing: false`, or for ModernBERT `global_attn_every_n_layers: 1` in `text_config`. A `sliding_window` is refused even when it is no shorter than `block_size`, where it would change nothing. Both objectives take it:

```bash
staticlm train examples/config/train/lm_baseline_fineweb_packed.yaml   # causal language model on FineWeb
staticlm train examples/config/train/mlm_static_fineweb_packed.yaml    # masked language model on FineWeb
staticlm train examples/config/train/lm_baseline.yaml --packing true
```

1. The texts are tokenized as in step 2 above. `trl.data_utils.pack_dataset` then packs the texts of each batch of 1,000 into rows of at most `block_size` tokens, best fit decreasing, in place of step 3. Each row holds `input_ids` and `seq_lengths`, the lengths of its texts. A text is one row of the data: a FineWeb document, but one line (a paragraph or a heading) of WikiText. Best fit decreasing places the longest texts first, so `max_train_samples` and `max_eval_samples` keep the first rows, which hold the longest texts of the first batches, not the first texts.
2. `packing_strategy: bfd_split` (the default) cuts a text longer than `block_size` into pieces of `block_size` tokens and a shorter last piece, and packs each piece as a text of its own: it starts again at position 0, does not see the pieces before it, and only the first piece starts with `[CLS]` (only the last ends with `[SEP]`). With `packing_mask_document_starts`, the first token of every piece is left out of the causal loss. `bfd` keeps the first piece and drops the rest. trl's third strategy, `wrapped`, cuts the concatenation as `group_texts` does, so `packing: false` is that. Each run logs how many tokens were cut and how full the rows are. Measured at `block_size: 512` on the first 20,000 documents of the FineWeb training file (with `[CLS]` and `[SEP]`): `bfd` cuts 48.1% of the tokens (6.58M of 13.70M) and fills the rows to 99.2%; `bfd_split` keeps every token in 26,821 rows filled to 99.7%, against 26,737 blocks without packing. On wikitext-2's validation split (`add_special_tokens: false`) no line exceeds 512 tokens, so neither cuts anything, and the rows are 99.6% full.
3. The collators pad each batch to its longest row and hand the model `document_ids`, a `(B, T)` integer tensor with each token's text within its row (-1 at the padding). `StaticLMModel.forward` turns them, on the model's device and in the dtype of the Transformer's input, into positions that start at 0 with each text and a `(B, 1, T, T)` additive attention mask: 0 where a token may attend, the dtype's minimum elsewhere. A token attends to its own text only, in the direction the Transformer attends to that text alone: in both directions when `text_config` sets `is_causal: false` (transformers then builds a bidirectional mask, whatever the attention modules declare) or when no attention module declares `is_causal: true` (BERT), causally otherwise (GPT-2). A text is a run of one id: an id that comes back later in the row starts another text. The padding is a text of its own. transformers passes a 4D mask to the attention as it is. Tests check, for GPT-2 and BERT under `sdpa` and `eager`, in float32, under bfloat16 autocast and with bfloat16 weights, that a packed text's logits do not change when the other text of its row changes and equal those of the text alone (within 1e-5 in float32).
4. A causal language model's labels are the `input_ids`, with -100 at the padding and, with `packing_mask_document_starts: true` (the default), at the first token of each text, which the last token of the text before would otherwise be scored on predicting. The loss is the mean over the scored tokens of the batch, so it weighs each text by its scored tokens (a test checks this against the texts alone). A masked language model's tokens are masked as without packing (see [Masked language model](#masked-language-model)); padding is a special token and never chosen.

The boundaries go to the model as `document_ids`, which only `StaticLMModel` reads; it refuses them together with `attention_mask` or `position_ids`, and with a key and value cache (`generate` refuses them as unused). A transformers Transformer given `document_ids` itself would drop the unknown keyword without a word and let the texts see each other, so the packed collators are for `static_lm` models. MIREI, which this packing is adapted from (https://github.com/iamtatsuki05/MIREI, MIT License), passes a decoder the restarting `position_ids` alone and turns off the key and value cache, so that transformers derives the packed mask from them. transformers skips that derivation whenever the model holds a cache: with `use_cache` left on, GPT-2 builds one even in training, and the texts see each other. An encoder never derives it. StaticLM therefore gives the boundaries explicitly, independent of the cache settings.

Per batch the collators hand over `B x T` ids (1.5 MiB for 128 rows of 512, made in 9 ms on one CPU thread for the causal model; 74 ms and 130 MiB when they made the 4D mask themselves), and the model builds the `B x T x T` mask on its device at every forward. The training dataset keeps its `seq_lengths` column for the collator, so `staticlm train` sets `remove_unused_columns: false`. The token count of the logs takes the mean row length (see [Token counts](#token-counts)).

With packing, `eval_loss` and `staticlm eval`'s `ce` score each token within its own text, from position 0 of that text. Their numbers do not continue those of blocks, where a block's tokens see the text before them and cross text boundaries; compare packed models with packed models. `staticlm eval` with `packing: true` takes each row's mean cross-entropy over the tokens its labels score, and reports the mean of those row means with its interval, not a mean weighted by tokens. A row without a scored token (one made only of one-token texts or pieces) has no mean and is left out of the metrics and of `num_blocks`. The result also holds `packing_strategy` and `packing_mask_document_starts`. Generation, which continues one text from a block, is refused. `staticlm eval` cannot stream packed rows, so it tokenizes the whole validation file: `--packing true --streaming false` with `examples/config/eval/lm_fineweb.yaml`.

`streaming` is an error with packing, which needs the whole dataset to pack. The speed and memory on a GPU, DDP and DeepSpeed have not been measured with packing.

## Masked language model

`mlm: true` trains the config's masked language model, `StaticLMForMaskedLM` for `static_lm` (see [architecture.md](../conceptual/architecture.md#masked-language-model)), instead of the causal language model. The argument names are those of transformers' `run_mlm.py`:

```bash
staticlm train examples/config/train/mlm_static.yaml
staticlm train examples/config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

The blocks are the same as for the language model. transformers' `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` masks each batch: it chooses `mlm_probability` (default 0.15) of the tokens, replaces 80% of the chosen ones with `[MASK]` and 10% with a random token, leaves 10% as they are, and sets the label of every other position to -100. The blocks carry no `special_tokens_mask`, so the collator asks the tokenizer which ids are special and never chooses `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]` or `[MASK]`. `run_mlm.py` keeps the tokenizer's `special_tokens_mask` instead, which marks only the `[CLS]` and `[SEP]` the tokenizer adds, so it can mask an `[UNK]` (107 of the 243,578 tokens of wikitext-2's validation split) or a `[MASK]` written in the text. The masks are drawn again each time a block is read, evaluation included, so two evaluations of one checkpoint differ slightly. In training, `StaticLMTrainer` draws them itself, with the same shares, from a generator seeded anew for every micro-batch by `seed`, the step, the micro-batch and the data-parallel rank, so that a run resumed from a checkpoint draws the masks the unbroken run draws, with data-loader workers too (the collator draws them ahead of the step, from generators a checkpoint does not hold). A checkpoint of a masked language model written by StaticLM before this is refused on resume, since its masks cannot be drawn again. The logged `perplexity` is the exponential of the masked-token loss, not a language model's perplexity, and `staticlm eval`, which scores causal language models, refuses a masked language model checkpoint before computing any metric. A `mlm_probability` other than 0.15 without `mlm: true` is an error.

`examples/config/train/mlm_static.yaml` trains one BERT layer of width 256 (`examples/config/model/mlm_static.json`) on the static input, with the width, blocks, token budget and schedule of `lm_static.yaml`. Its BERT config states `hidden_dropout_prob` and `attention_probs_dropout_prob` as 0.0, like the language models (BERT's default is 0.1), and `type_vocab_size: 1`: StaticLM does not read `token_type_ids`, so BERT adds its first token-type row at every position and a second row would never be trained.

`score_masked_only: true` in the model config (or `--config_overrides score_masked_only=true`) makes a training step run the transform and the output layer on the masked positions alone: the loss and the gradients are the same, and the output layer, the largest part of a small model's step, works on `mlm_probability` of the positions instead of all of them. In training mode with `labels` the model then returns the logits of the masked positions alone, `(N, V)` in place of `(B, T, V)`; in eval mode (evaluation, `Trainer.predict`) or without `labels` it scores every position as before.

### Use as a sentence encoder

The body of a trained masked language model is a sentence encoder for [sentence-transformers](https://sbert.net). `staticlm train` saves the tokenizer next to the weights, and sentence-transformers' `Transformer` module loads the body through `AutoModel`, so it needs `import staticlm` and no `trust_remote_code`:

```python
import staticlm  # registers static_lm with the Auto classes
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# Loads the trained StaticLMModel through AutoModel. max_seq_length is the max_position_embeddings of
# examples/config/model/mlm_static.json: sentence-transformers reads its limit from the tokenizer, not the model.
body = Transformer('outputs/mlm_static', max_seq_length=512)
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(that directory) loads it again
```

When it loads the body, transformers reports the masked language model's head (`transform.*`, `lm_head.*`) as unexpected weights; the body itself loads in full. Mean pooling skips padding, and a bidirectional Transformer does not attend to it, so a sentence gets the same embedding alone and in a padded batch. sentence-transformers is not a dependency of StaticLM; install it yourself. The tests that check this snippet's modules and the padding run only where it is installed (checked with 6.3.0), so the test suite skips them otherwise. StaticLM does not yet train the encoder further with a contrastive loss.

[examples/train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py) trains a masked language model and saves its encoder this way, and [examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py) scores an encoder on STS-B.

### Fine-tune on a classification task

`StaticLMForSequenceClassification` puts a classifier on the body of a trained masked language model: the mean of the hidden states over the tokens that are not padding (`classifier_pooling: mean`, the default) or the state of the first token (`cls`), dropout (`classifier_dropout`, default 0.0) and one linear layer. With `num_labels` 1 it is a regression with a mean squared error loss, as for STS-B; otherwise the loss is cross-entropy over the classes. `AutoModelForSequenceClassification` reads the body from a masked language model's directory and starts the classifier at random; transformers reports the masked language model's head (`transform.*`, `lm_head.*`) as unexpected weights and the classifier as newly initialized. Sentence pairs go in as the tokenizer joins them, `[CLS] A [SEP] B [SEP]`; StaticLM does not read `token_type_ids`.

```python
import staticlm  # registers static_lm with the Auto classes
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained('outputs/mlm_static', num_labels=2, classifier_dropout=0.1)
tokenizer = AutoTokenizer.from_pretrained('outputs/mlm_static')
batch = tokenizer(['a fine film', 'a dull film'], padding=True, return_tensors='pt')
logits = model(**batch).logits  # (2, 2); train it with transformers.Trainer like any classifier
```

### Export the token rows to model2vec

`to_static_model(tokenizer, normalize=False)` turns the token rows of any `static_lm` model (`StaticLMModel`, `StaticLMForCausalLM` or `StaticLMForMaskedLM`) into a [model2vec](https://github.com/MinishLab/model2vec) `StaticModel`. It embeds a text as the mean of its tokens' rows, without the Transformer. It needs the `model2vec` extra (`pip install 'staticlm[model2vec]'`):

```python
import staticlm  # registers static_lm with the Auto classes
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

[examples/export_model2vec.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/export_model2vec.py) runs these steps on a saved model.

Only the input side is exported: the output layer, including a separate `output_static_table`, is not part of the `StaticModel`. Save it in a directory of its own: model2vec writes its own `config.json`, which would replace the model's. sentence-transformers loads the same directory as a `StaticEmbedding` module, followed by `Normalize` when `normalize=True` (checked with sentence-transformers 6.3.0 and model2vec 0.11.0).

The `StaticModel` has `vocab_size` rows, one per token id of the tokenizer. The row of token `x` is the vector `x` contributes to the Transformer's input: the input embedding's output for `x` alone (see the table in [architecture.md](../conceptual/architecture.md#language-model)). Its width is the Transformer's `hidden_size` for every `input_embedding`. For `learned` the row is the learned row `W_e[x]`. For the other modes it is a trained projection: `P E[x]` for `static`, `P [E[x]; S[x]]` for `static_small` and `P E'[x]` for `static_init` (the trained copy, then `P`). So even `static` exports something trained, not the static table it was built from.

The Transformer adds the position embeddings (GPT-2) or the position and token-type embeddings and LayerNorm (BERT) after the input embedding, so the rows hold no position. This exports rows only. It is not model2vec's distillation, which embeds each token with the whole Transformer: model2vec's `distill` extra (0.11.0) requires transformers older than 5.4, which StaticLM cannot use.

## Learning-rate schedules

Set `lr_scheduler_type`. The default is WSD (warmup, stable, decay), unlike the Trainer's `linear`. With no `lr_scheduler_kwargs`, it decays linearly to 0 over the last 30% of the steps after a warmup of `warmup_steps` (0 by default). The shipped configs state the whole schedule:

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # a value below 1 is a fraction of max_steps
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 30% of 10,000 steps (0.3 says the same); the stable phase is the remainder
  decay_type: linear
  min_lr_ratio: 0.0
```

`num_decay_steps` is a number of steps, or, as a float below 1, a share of the training steps. The decay is linear: the rate falls in a straight line from the peak to `min_lr_ratio` times the peak at the last step. staticlm fills in `num_decay_steps: 0.3` and `decay_type: linear` when `lr_scheduler_kwargs` leaves them out (transformers would decay with a cosine and needs `num_decay_steps`). For a cosine decay, set `decay_type: cosine` (or pass `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`); `1-sqrt` is the third shape transformers offers.

Earlier versions of the shipped configs decayed with a cosine (see the [changelog](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md)). Models trained with those configs, and the measured WSD results in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md), used the cosine decay.

To switch to transformers' `cosine` schedule, which has no stable phase, change one line and drop the WSD-only arguments:

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

or on the command line: `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'`. `linear`, `constant_with_warmup`, `cosine_with_min_lr` and the other transformers schedules work the same way.

## Optimizer

The default is the Trainer's AdamW, which skips weight decay on biases and LayerNorm weights. The research entry point adds `decay_all_parameters` for the preliminary experiment's decay on every parameter (see [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#configuration)).

`use_muon: true` trains with two optimizers. [Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) (`torch.optim.Muon`) updates the weight of every `nn.Linear`, and of every `Conv1D` of a GPT-2 Transformer, except the projection to the vocabulary: the attention and MLP matrices, the input projection and the map `lm_head.proj` of every `output_embedding` but `learned`. The optimizer named by `optim` updates the rest: embedding tables, the vocabulary projection, the vocabulary-sized tables of the output layers (`lm_head.small`, `lm_head.rows_table`), recurrent weights, biases and LayerNorm weights. `muon_learning_rate` (default 1e-3) and `muon_momentum` (default 0.95) are Muon's, with the defaults of `torch.optim.Muon`; `weight_decay` applies to Muon's matrices and to the other optimizer's decayed parameters. Muon decays a matrix by `1 - muon_learning_rate x weight_decay` per step, so the same `weight_decay` is `muon_learning_rate / learning_rate` times stronger on Muon's matrices than under the other optimizer (20 times with a `muon_learning_rate` of 0.02 and a `learning_rate` of 1e-3). torch scales Muon's rate per matrix by `sqrt(max(1, outputs / inputs))` of the layer; `muon_learning_rate` and the logged value are the rate before that scaling. GPT-2's `Conv1D` stores its matrix transposed (inputs by outputs), and StaticLM gives it the factor of the same layer written as `nn.Linear`: `sqrt(3)` for the attention's `c_attn`, 1 for its `c_proj`, 2 for the MLP's first matrix `c_fc` and 1 for its second `c_proj` (with the default 4x MLP width). `optim` must be `adamw_torch`, `adamw_torch_fused`, `adafactor` or `sgd`. One schedule scales both learning rates (`reduce_lr_on_plateau` works, but `muon_learning_rate` is then not logged), and checkpoints save and restore both states. It is an error together with `deepspeed`, and a checkpoint cannot be resumed with a different `use_muon` setting.

### Learning rate per component

`learning_rate_multipliers` trains each named part of the model at a multiple of the scheduled rate: `learning_rate_multipliers: {input: 3}` in a config file, or `--learning_rate_multipliers '{"input": 3}'` as a flag. The parts of a `static_lm` model are `input` (`model.input_embedding`), `body` (`model.text_model`) and `output` (`lm_head`; for a masked language model also its `transform`; for sequence classification `classifier` in its place). A tied output's table lives in the input layer, so it follows `input`, and `output` then holds only the bias. When the body's config lists the kind of each layer, each kind is a name under `body`: for lfm2 `body.conv` and `body.full_attention`. A kind holds whole blocks, with their norms and feed-forward; the final norm is only in `body`. A parameter takes the most specific name given, so `{body: 0.5, body.conv: 2}` trains the conv blocks at twice the rate and the rest of the body at half. An unknown name is an error that lists the model's names, raised when the trainer is built.

The multiplier scales the rate of the parameter's group, so it composes with everything else that sets a rate: every schedule scales each group from its own peak (the floor of `cosine_with_min_lr` and the decay of `warmup_stable_decay` included), the decayed and undecayed groups are split apart and keep their decay, and under `use_muon` a component's matrices train at `muon_learning_rate` times the multiplier. The logged `learning_rate` and `muon_learning_rate` stay the unscaled rates. The groups and their order depend only on the model and the multipliers, so a resumed run gets the same groups; as with `learning_rate`, a resumed run takes its rates from the checkpoint. `optim` must be `adamw_torch`, `adamw_torch_fused`, `adafactor` or `sgd`.

A model class names its parts in its `components` table (part name to module paths). A Transformer names its kinds of layer through `layer_types` in its config, or, when its config calls that field otherwise, through an entry in `staticlm.models.static_lm.modeling_static_lm.BODY_LAYER_KINDS` (model type to field name).

## Steps that wait for the GPU

The CPU queues the GPU work of the next step while the GPU still runs the current one, unless a step reads a value from the GPU. Two Trainer options read one at every step, so the shipped training configs turn both off:

- `logging_nan_inf_filter` checks every loss for NaN or inf. Its default is the Trainer's, `true`; the shipped training configs set `false`. Training then stops at the next log after a NaN or infinite loss (see [A NaN or infinite loss stops training](#a-nan-or-infinite-loss-stops-training)).
- `include_num_input_tokens_seen` counts the tokens of every batch with `.item()`. The Trainer's default is `no`, and the shipped configs no longer set it. StaticLM counts the tokens of every batch on the device instead and reads the count only when it logs or saves a checkpoint, under the same names (see [Token counts](#token-counts)).

Measured on an RTX 3090 with the Trainer, three alternating runs each: 442.5k tokens per second with both on, 450.6k with both off (+1.8%). Losses and weights stay bit-identical. To get the Trainer's behavior back, set `logging_nan_inf_filter: true` or `include_num_input_tokens_seen: true` in the config or as a flag.

## Batch size and memory

The first two settings are the Trainer's own; StaticLM only makes the model support checkpointing. The third is StaticLM's.

- `gradient_accumulation_steps: k` runs `k` micro-batches of `per_device_train_batch_size` blocks before each optimizer step. The model's loss is a mean over equally long blocks, and the Trainer divides each micro-batch loss by `k`, so accumulating 4 micro-batches of `B/4` gives the same gradient as one batch of `B`. A test checks this on the same blocks with SGD (weights within 1e-7). `max_steps`, `logging_steps`, `save_steps` and the schedule count optimizer steps, not micro-batches.
- `activation_checkpointing: true` (the transformers 5 name; `gradient_checkpointing` is its deprecated alias) recomputes each Transformer layer in the backward pass instead of keeping its activations. The loss and the gradients are the same as without it (a test checks both).
  `activation_checkpointing_kwargs: {every_n_layers: 2}` recomputes only every second layer and keeps the others' activations. That saves a little over half of what checkpointing every layer saves (0.55 in a CPU measurement at 4 x 256 and 8 x 512; a test checks the order). Checkpointing applies to the Transformer's layers only. For a small model the larger part of what backward keeps is the output layer's loss over the vocabulary, about 4 bytes per token per vocabulary entry (for example 484 MB for 8 blocks of 512 tokens over 29,528 entries). Checkpointing does not reduce that, because the loss needs the full logits.

- `global_batch_size: N` (a StaticLM argument, in place of `per_device_train_batch_size`) fixes the blocks per optimizer step over all processes and sets `per_device_train_batch_size = N / (data-parallel processes x gradient_accumulation_steps)`. It is an error when that does not divide, and when `per_device_train_batch_size` is set to anything but its default (8). See [distributed.md](distributed.md). `accelerator_config.split_batches: true` is an error with any batch setting: it splits each batch across the processes, while `global_batch_size` and the logged `batch_size`, `consumed_samples` and `samples_per_second` take `per_device_train_batch_size` as the blocks each process reads.

Tokens per optimizer step = `per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps x block_size`, which is `global_batch_size x block_size` when `global_batch_size` is set. The data-parallel processes are the processes that read different batches: the world size (1 for a plain `staticlm train` run, the process count under `torchrun` or `accelerate launch`). To keep the shipped 32,768 tokens with less memory on one GPU, use `per_device_train_batch_size: 16` with `gradient_accumulation_steps: 4`, or `global_batch_size: 64` with `gradient_accumulation_steps: 4`.

## Precision

With `bf16: true` the forward pass runs under bf16 autocast; weights and optimizer state stay float32, and the loss is computed from float32 logits. In training, the model returns the loss without the logits (`return_logits=False`), so that accelerate does not copy them to float32 as it does with every returned tensor; evaluation and generation get them. Under `deepspeed` with the shipped `ds_config` files, DeepSpeed's own bf16 mode applies instead and casts the whole model to bfloat16; see [distributed.md](distributed.md#deepspeed).

## Attention kernel

Attention runs through PyTorch's `scaled_dot_product_attention` (SDPA), which on a GPU in bf16 takes its flash kernel only when it gets no mask. Training blocks need none: they have no padding, no cache and no packing, so a decoder needs only causality (`is_causal=True`) and an encoder nothing. StaticLM therefore gives a Transformer that asks for `sdpa`, the default, the attention `staticlm_sdpa`: transformers' SDPA attention that leaves the mask out for such a batch. Plain `sdpa` hands SDPA a causal mask under `torch_compile: true`, because transformers cannot read the positions it makes to rule out packed sequences, and SDPA then runs its memory-efficient kernel. For the same reason the masked language model's collator of blocks (`staticlm.data_collator.BlockMaskedLMCollator`) drops the all-ones `attention_mask` that padding adds. A batch with padding, packed rows, a cache, or a Transformer with windowed attention (`sliding_window`, or `layer_types` other than `full_attention` and `conv`) keeps its mask. The logits and gradients are those of the masked path (a test checks both). Measured on one RTX PRO 6000 Blackwell GPU with bf16, `torch_compile: true` and batches of 128 blocks of 512 tokens (medians of three alternating runs): a training step of a Llama-type Transformer took 4.6%, 9.7% and 13.1% less time at widths 128, 320 and 768 (2, 5 and 12 layers), of an LFM2-type one 2.4%, 7.8% and 5.7% less; peak memory was within 0.06 GiB. In float32 the losses of 50 steps agree within 1e-6; in bf16 the other kernel rounds differently, so the losses of the two paths drift apart by a few thousandths over 200 steps, in neither direction consistently. A run records its path when training starts: the log line `attention: {'attn_implementation': ..., 'full_blocks_without_mask': ...}`, and with W&B the same values as `staticlm_attention` in the run's config. To see which kernel a run takes, profile a few steps with `torch.profiler` and CUDA activities: the step calls `aten::_scaled_dot_product_flash_attention` on the flash kernel and `aten::_scaled_dot_product_efficient_attention` on the memory-efficient one.


### FlashAttention 2

SDPA's flash kernel is FlashAttention 2: PyTorch ships its kernels (`torch/include/ATen/native/transformers/cuda/flash_attn/flash_api.h` in torch 2.15; a profile names them `pytorch_flash::flash_fwd_kernel`). `sdpa`, the default, therefore runs FlashAttention 2 on full blocks without any other package. `attn_implementation: flash_attention_2` selects the `flash-attn` package through transformers instead, as for any transformers model: `StaticLMForCausalLM.from_pretrained(path, attn_implementation='flash_attention_2')`, or `attn_implementation` in a `staticlm train` config. It is refused with an error, never replaced by another implementation, when the package is missing (the message names the package and the `flash-attn` extra), when the Transformer's transformers class does not support it (the research bodies with their own attention, such as the recurrent and mixer bodies), and for packed rows and 4D masks (the block model's), which need `sdpa` or `eager`. Llama, LFM2, GPT-2, EuroBERT, ModernBERT and BERT bodies support it. It runs in bf16 or fp16 only (train with `bf16: true`). There is no `flash-attn` wheel for every pair of torch and CUDA versions: `pip install 'staticlm[flash-attn]' --no-build-isolation` compiles it against the installed ones, which needs `nvcc` (for torch 2.15 and CUDA 13.2, version 2.8.3.post2 also had to be compiled as C++20, and its kernels for head dimension 64 alone took 27 minutes on 4 cores). Measured at a context of 2,048 tokens, 32 sequences per step, Llama-type bodies of widths 128, 320 and 768 (2, 5 and 12 layers), bf16 and `torch_compile: true`, medians of three alternating runs: against `sdpa`, `flash_attention_2` took 0.9%, 0.5% and 1.8% less time per step on an A100 PCIe 40GB and 0.2%, 0.5% and 0.6% less on an RTX PRO 6000 Blackwell, with the same peak memory. The two run the same FlashAttention 2 kernels (the same tile shapes in a profile). Over 200 steps the losses of the two differed by 0.002 to 0.003 per step on average, no more than splitting each batch into two accumulated halves changes them; in float32, which flash-attn does not run, no equality can be shown. `sdpa` stays the default: the package gains at most 2% here and must be compiled for each torch and CUDA.

## Logged metrics

At every `logging_steps`, `StaticLMTrainer.log` adds these to the Trainer's `loss`, `grad_norm` and `learning_rate`. They are added before the Trainer copies the values into `log_history` and passes them to the `report_to` integrations, so every destination gets the same names.

| Name | Meaning |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | L2 norm of all trained parameters (the frozen static table is left out) |
| `batch_size` | Blocks per optimizer step over all data-parallel processes (the Trainer's total train batch size) |
| `consumed_samples` | Blocks trained on so far: `global_step x batch_size`. Wrong after a resume that changes the batch size, the accumulation steps or the number of processes |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | Twelve values over every parameter the optimizer holds Adam state for: the L2 norm, the L1 norm and the largest absolute entry of the second-moment estimate (`exp_avg_sq`), its square root, the first-moment estimate (`exp_avg`) and the weights. These are the values llm-jp Megatron-LM logs as `optimizer/...`; W&B shows them as `train/optimizer/...`. Left out for parameters without these states. Under DeepSpeed ZeRO they cover only the part of the parameters this process holds |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | With `use_muon`: the same three norms of Muon's momentum buffer and of the matrices Muon updates. The `variance`, `momentum` and `weight` values above then cover only the parameters of the other optimizer |
| `muon_learning_rate` | With `use_muon`: Muon's learning rate at the step of the Trainer's `learning_rate`, which is the other optimizer's. It is the rate before the per-layer scaling by `sqrt(max(1, outputs / inputs))` (see above) |
| `seconds_per_step` | Wall time per optimizer step over the logging interval. Data loading counts; evaluation and checkpoint saving do not. The clock starts at the first step of each launch, so start-up and, on a resume, skipping the batches read before the checkpoint do not count (nor does the data loading of that first step) |
| `samples_per_second` | Blocks per second over the interval, all processes together: the Trainer's total batch (`per_device_train_batch_size x data-parallel processes x gradient_accumulation_steps`) / `seconds_per_step` |
| `tokens_per_second` | Input tokens per second over the interval, all processes together, counted as `num_input_tokens_seen` counts them |
| `num_input_tokens_seen` | Input tokens trained on so far, in every log (evaluation and the final log included). See [Token counts](#token-counts) |
| `max_memory_allocated_gib` | Peak `torch.cuda.max_memory_allocated` on this process's GPU since the previous log. Absent on CPU |
| `eval_perplexity` | `exp(eval_loss)`, logged with each evaluation |

`samples_per_second` and `tokens_per_second` are per interval, unlike the Trainer's `train_tokens_per_second`, which averages from the start of the launch.

### Token counts

StaticLM counts the input tokens of every batch the model trains on: the ones that are not padding. Padding is what the batch's `attention_mask` leaves out, or in packed rows (`packing: true`, see [Packing](#packing)) the padding after the last document of a row; a batch with neither, such as the blocks of one length that `staticlm.data` builds, counts all its tokens. So `num_input_tokens_seen` is `global_step x batch_size x block_size` for full batches of blocks, the last batch of an epoch counts only the blocks it holds, and packed rows count their tokens without the padding. Any `datasets` dataset works, whatever the length of its rows.

Each micro-batch adds its count to a tensor on the device, and no step reads it. StaticLM reads it at each log and before each checkpoint, adds it to `state.num_input_tokens_seen` and starts again from zero, so the logs and `trainer_state.json` show the same number and a resume continues from the checkpoint's count. Under DDP or DeepSpeed ZeRO each process counts its own batches, and the read sums the counts over all processes with one all-reduce: the logged number covers every process. The sum is divided by the tensor, context and sequence parallel sizes, as transformers divides its count of the items in a batch by them. The tokens of a step count once its optimizer step has run, so a checkpoint saved within a step (`enable_jit_checkpoint`) leaves them out, and the resume counts them when it runs that step again. The read is a collective, so code that calls `trainer.log` itself must call it on every process, as the Trainer does.

`include_num_input_tokens_seen: true` counts the padding of each batch too; `non_padding` counts the ids that are not `[PAD]`, since the packed batches hold no `attention_mask`: the tokens of the rows less any `[PAD]` written in the text, which the potion tokenizers also give id 0 (a test checks it over one epoch on a text without one).

StaticLM does not use the Trainer's own count because it calls `.item()` after every micro-batch, which makes the CPU wait for the GPU (see [Steps that wait for the GPU](#steps-that-wait-for-the-gpu)). To use the Trainer's count, set `include_num_input_tokens_seen: true` (or `non_padding`). StaticLM then does not count, and the Trainer's number fills `num_input_tokens_seen` in the logs and `trainer_state.json`. `tokens_per_second` is then the Trainer's count per second over the interval, and every training log also gets the Trainer's `train_runtime` and `train_tokens_per_second`.

### A NaN or infinite loss stops training

With `logging_nan_inf_filter: false`, as in the shipped training configs (the default is the Trainer's, `true`), a NaN or infinite loss at any step makes the logged `loss` of that interval NaN or infinite. `StaticLMTrainer.log` passes that log to `log_history` and the trackers, and then raises `RuntimeError`. When checkpoints are saved at logging steps, as in the shipped configs, the run stops before the checkpoint of that step is saved, so `save_total_limit` does not delete the last good checkpoint. A checkpoint saved between two logs can hold NaN weights: with a `save_steps` that is not a multiple of `logging_steps`, or at the last step when `max_steps` is not a multiple of `logging_steps`. A NaN after the last log makes the final `train_loss` NaN, and training stops at that log, before `staticlm train` saves the model. Without fp16's loss scaler, one such step makes the weights NaN, and training could not recover. Resume from the last checkpoint, for example with a lower `learning_rate`.

The check reads the loss that the Trainer already averages at each `logging_steps`, so it adds no wait. It does not catch a loss that grows but stays finite. Watch `loss`, `grad_norm` and the `optimizer/*` norms for that.

With `logging_nan_inf_filter: true`, the default, the Trainer replaces a NaN or infinite step loss with the mean of the earlier steps of the interval, training goes on until `max_steps`, and evaluation leaves NaN or infinite blocks out of `eval_loss`. Once the weights are NaN, every step is NaN, and the logged `loss` is `0.0` (`perplexity` 1.0) while `grad_norm` is NaN. Set it to `true` with fp16 if you want the loss scaler to skip such steps and keep training.

## Saving and sharing

`staticlm train` saves the trained model at the root of `output_dir`, as transformers' `run_clm.py` does, next to the Trainer's `checkpoint-*` directories: `config.json`, `generation_config.json`, `model.safetensors`, the static model's tokenizer and `README.md`, the model card. With `push_to_hub: true` the Trainer uploads that directory to `hub_model_id` at the end of training.

- Training records the tokenizer's pad token (`[PAD]`, id 0 for potion) in the Transformer's config and in `generation_config.json`, so `generate` and `pipeline` read it, and the Trainer no longer warns that it aligned them. A causal language model learns to end each text with the token every text of its data ends in ([Where a text ends](#where-a-text-ends)), so `staticlm train` writes that id as `generation_config.eos_token_id` and `generate` stops there: `[SEP]` (id 3) for potion. With `add_special_tokens: false` and no `append_eos_token` it writes none (the Trainer still adds the tokenizer's EOS, if it has one, as transformers does).
- `save_pretrained` of any StaticLM model writes a model card, `README.md`, except into a Trainer checkpoint (`checkpoint-*`). `StaticLMTrainer.create_model_card`, which `staticlm train` and `Trainer.push_to_hub` call, writes it with the training arguments (learning rate, batch size, steps, optimizer, schedule and its arguments, `bf16`) and the last training and evaluation losses, each with its step; with `load_best_model_at_end`, the evaluation of the best step, whose weights are saved. A card StaticLM wrote starts with an HTML comment that says so, and StaticLM replaces only such a card: remove the comment, or write a `README.md` of your own, and neither `save_pretrained` nor the Trainer (a resumed run included) replaces it. The training arguments and results are written by `StaticLMTrainer.create_model_card` only: loading a trained model and saving it again in the same directory with `save_pretrained` leaves the card without them.
- The usage examples name `hub_model_id` when it is set; otherwise they hold `<hub id or directory>` and say to replace it. The title is the last name of the directory as given. No card holds a path: a local static model or dataset is left out of the metadata, and a local table is named by its SHA-256 only.
- The card's metadata says `library_name: staticlm`, the task (`pipeline_tag`: `text-generation`, `fill-mask` or `feature-extraction`) and, for a table read from the Hub, `base_model`. It states two sizes: the trained parameters (`num_parameters()`), and the values in the weight files, which the Hub shows as the model's size and which also count the fixed static tables.
- What `library_name: staticlm` means on the Hub: the model page shows no "Use this model" snippet until `staticlm` is registered with the Hub's library list; `pipeline(model=id)` without a task stops with "This model is meant to be used with staticlm", while `pipeline('text-generation', model=id)` works; and transformers does not recognize the architecture without `import staticlm`. The card therefore starts with the `pip install` line and `import staticlm`. Downloads are counted as for any transformers model, from `config.json`.
- A push of the Trainer uploads everything in `output_dir` except what transformers leaves out, `checkpoint-*` and names starting with `_`, and except `runs/`, `wandb/` and `training_args.bin`, which stay on disk. This holds for the push at the end of training (`push_to_hub`, which `staticlm train` runs) and for the pushes during training that `hub_strategy` sets: `every_save` uploads `output_dir` at each save, `checkpoint` also uploads the checkpoint as `last-checkpoint/`, and `all_checkpoints` each checkpoint under its own name. An uploaded checkpoint has no `training_args.bin` either; the Trainer does not read that file, and a run resumes from the downloaded checkpoint. `runs/` is TensorBoard's default log directory (`report_to: tensorboard`), whose directory and file names hold the machine's host name; logs written elsewhere in `output_dir` through `TENSORBOARD_LOGGING_DIR` are uploaded. `wandb/` is W&B's directory (`.wandb/` with `WANDB_USE_DOT_WANDB`, also left out), which is in `output_dir` when `WANDB_DIR` or the working directory is `output_dir`; it holds W&B's logs and run files (see [Experiment tracking](tracking.md)). `training_args.bin` holds the Trainer's arguments as given: `output_dir` as you wrote it, and `hub_token` if you set it there. With `checkpoint` or `all_checkpoints`, the uploaded `trainer_state.json` records the path of the best checkpoint under `output_dir` as given (`best_model_checkpoint`, kept when `metric_for_best_model` is set). So give `output_dir` as a relative path, as the shipped configs do, and the token through `HF_TOKEN`. In a run of a shipped config (transformers 5.24), the other files at the root held no host name, user name or home directory. To put the logs or the arguments on the Hub, upload them yourself with `huggingface_hub`, for example `HfApi().upload_folder(repo_id=..., folder_path='out/runs', path_in_repo='runs')`.
- A push adds and overwrites files and deletes none, so `runs/`, `wandb/` and `training_args.bin` that an earlier push uploaded stay in the repository. `HfApi().delete_files(repo_id=..., delete_patterns=['runs/*', 'wandb/*', '.wandb/*', '*training_args.bin'])` removes them, those of uploaded checkpoints included, from the current revision of the default branch (pass `revision` for another branch). Earlier commits keep them until the history is rewritten, for example with `HfApi().super_squash_history(repo_id=...)`, which squashes the branch into one commit and cannot be undone.
- `model.push_to_hub(repo_id)` and `model.save_pretrained(directory, push_to_hub=True, repo_id=...)` upload the StaticLM card of `save_pretrained` to a repository that has no card, with the repository id in the usage examples and the tags transformers adds (the model's `model_tags`, which hold `staticlm`, and any `tags` you pass). A card the repository holds, the Trainer's or another one, stays as it is, and transformers only adds the tags to it, as transformers and sentence-transformers' `push_to_hub` keep a card they find. The card checked is the one on the default branch, also for a push to another `revision`. To get a fresh card, delete `README.md` from the repository before the push, or upload the one `save_pretrained` wrote. After `save_pretrained(..., push_to_hub=True)` the directory's `README.md` is the card that was uploaded, also in place of a `README.md` of your own.
- A Trainer push uploads the card of `output_dir` (above) unless the repository's card was not written by StaticLM: a card without the comment, such as one written by hand, stays, and every push of the run, at the end and during training, leaves `README.md` out and says so once in the log. A repository without a card, or with a card StaticLM wrote, gets the card of the run, so the card with the training arguments and results replaces the plain one, and training again replaces the card of the earlier run. When the card cannot be read, as without a network, that push leaves `README.md` out with a warning, and training goes on. Each push that would upload a card reads the card on the default branch again. Together with `model.push_to_hub` above, one rule holds: a card without the comment is never replaced, and a StaticLM card is replaced only by a Trainer's card: that card describes the weights just trained, while the card of `model.push_to_hub` holds less than the card it would replace.

## Saving at chosen steps

With `save_strategy: steps`, the Trainer saves every `save_steps` steps. To save at other steps, such as log-spaced ones early in training, set `control.should_save` in a `TrainerCallback` of your own. Callbacks you add run after the Trainer's rule, so yours decides. The shipped configs keep one checkpoint (`save_total_limit: 1`), so raise the limit to keep the early ones:

```python
from transformers import TrainerCallback

from staticlm.cli.arguments import parse_arguments
from staticlm.cli.train import build_trainer


class SaveAtSteps(TrainerCallback):
    def __init__(self, steps):
        self.steps = set(steps)

    def on_step_end(self, args, state, control, **kwargs):
        control.should_save = state.global_step in self.steps or state.global_step == state.max_steps


trainer = build_trainer(parse_arguments(['examples/config/train/lm_static.yaml', '--save_total_limit', '100']))
trainer.add_callback(SaveAtSteps([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]))
trainer.train()
```

## Evaluation

`staticlm eval` scores the first `max_eval_samples` blocks of the validation split (up to 480 blocks of 512 tokens of WikiText-103's validation split in `examples/config/eval/lm.yaml`; all blocks when unset). It cuts the blocks as `staticlm train` does (see [Data](#data)), with the tokenizer saved with the model. StaticLM does not save the training `block_size` and `add_special_tokens` with the model, so state in the evaluation config the values the model was trained with: `add_special_tokens` always (the shipped evaluation configs do), and `block_size` when training set one (both default to the model's `max_position_embeddings`). For example, score with `examples/config/eval/lm.yaml` for `examples/config/train/lm_baseline.yaml` and `examples/config/eval/lm_fineweb.yaml` for `examples/config/train/lm_baseline_fineweb.yaml`. Every metric is computed per block, and the reported value is the mean over blocks with a 95% bootstrap interval that resamples blocks. The interval is the 2.5th and 97.5th percentiles (`numpy.percentile`) of the means of `bootstrap_samples` resamples drawn with a NumPy generator seeded with `seed`. It draws the same resamples and takes the same percentiles as the prototype's `boot`; a test checks this.

| Metric | Meaning |
|---|---|
| `ce` | Mean token cross-entropy (nats) |

A language model gets `ce`, from blocks of `block_size` tokens (by default the model's `max_position_embeddings`). For `static_lm`, `logits[:, t]` predicts token `t + 1`, so the first token of each block is not scored. `examples/config/eval/lm.yaml` scores the blocks of 512 tokens of WikiText-103's validation split in batches of 16 with `max_eval_samples: 480`, as the preliminary experiment did (the split holds 465 such blocks, the old `valid.bin` 466 windows, so all are scored). The metrics of the research models are in [research/README.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README.md#configuration).

### Generation quality

With `evaluator_name_or_path` set, `staticlm eval` also continues each block and scores the new tokens, as the preliminary experiment's `flow.py` did. The first `prefix_length` tokens are the prompt, the model appends `max_new_tokens` tokens, and the evaluator (a separately trained `static_lm`, 8 layers in the prototype) scores them. As in the prototype, a sample does not stop at the checkpoint's `eos_token_id` (`[SEP]` after training with `add_special_tokens: true`): the reference continuation runs on into the next text of the block, and every sample has `max_new_tokens` tokens. `examples/config/eval/lm_generation.yaml` uses 256 blocks, a 256-token prompt and 64 new tokens.

| Metric | Meaning |
|---|---|
| `<label>/nll` | Mean cross-entropy of the new tokens under the evaluator. Lower is not always better: repetitive text scores low |
| `<label>/distinct` | Fraction of distinct tokens among the new tokens; read it next to `nll` |
| `<label>/match_gold` | Fraction of new tokens equal to the reference at the same position |

The labels are `gold` (the reference continuation; `nll` and `distinct` only), and `sample_t<T>` for a `static_lm` sampled at each of `temperatures`. The evaluator scores in float32 even with `bf16: true`, as in the prototype. Differences from the prototype: `distinct` gets a per-block interval (the prototype averaged it per batch of 64). `temperatures` must be distinct, positive values.

### Through a generation backend

With `backend: torch` or `backend: onnx`, `staticlm eval` scores the blocks as `StaticLMGenerator` runs the model, one token at a time with its cache on the CPU, and adds `decode_step_ms`, the time of one decode step of a batch (its mean and interval over the batches), to `ce`. The `onnx` settings are arguments too. See [Measure a backend from the command line](generation.md#measure-a-backend-from-the-command-line).

### Result schema

```json
{
  "model_name_or_path": "outputs/lm_baseline",
  "dataset_name": "Salesforce/wikitext",
  "dataset_config_name": "wikitext-103-raw-v1",
  "validation_file": null,
  "num_blocks": 465,
  "block_size": 512,
  "device": "NVIDIA A100-SXM4-40GB",
  "staticlm_version": "0.1.0",
  "metrics": {
    "ce": {"mean": 2.33, "ci_low": 2.31, "ci_high": 2.35}
  }
}
```

Every entry in `metrics` has the same three fields. The numbers above only show the shape. With `validation_blocks`, the JSON adds `validation_blocks` after `validation_file`. With `backend`, the JSON adds `backend`, `backend_settings` (the backend's settings that were given), `backend_batch_size` and `backend_num_threads` after `metrics`. The schema is `staticlm.evaluation.EvaluationResult` (`EvaluationResult.model_json_schema()`).

### From Python

`staticlm.evaluation.evaluate_language_model(model, blocks)` scores a model on rows with `input_ids` (a list of dicts or a `datasets.Dataset`) and returns the same `EvaluationResult` without the data fields (`dataset_name`, `dataset_config_name`, `validation_file`, `validation_blocks`, `packing_strategy`). The example scores the blocks of `examples/config/eval/lm.yaml`:

```python
from itertools import chain

from transformers import AutoTokenizer

from staticlm import StaticLMForCausalLM
from staticlm.data import DataArguments, first_blocks, load_raw_dataset, tokenize_into_blocks
from staticlm.data_collator import PackedCausalLMCollator
from staticlm.evaluation import causal_lm_metrics, distinct_ratio, evaluate_language_model

model = StaticLMForCausalLM.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
data_args = DataArguments(
    dataset_name='Salesforce/wikitext', dataset_config_name='wikitext-103-raw-v1', add_special_tokens=False
)
raw = load_raw_dataset(data_args, 'validation')
blocks = first_blocks(tokenize_into_blocks(raw, tokenizer, 512, data_args), 480)
result = evaluate_language_model(model, blocks)
print(result.metrics['ce'])  # {'mean': ..., 'ci_low': ..., 'ci_high': ...}


# Further metrics, here next to the cross-entropy: yield (name, one value per block) pairs.
def ce_and_distinct(input_ids):
    return chain(causal_lm_metrics(model, input_ids), [('distinct', distinct_ratio(input_ids))])


result = evaluate_language_model(model, blocks, metrics=ce_and_distinct)

# Packed rows need the collator that marks each row's texts.
packed_args = DataArguments(
    dataset_name='Salesforce/wikitext',
    dataset_config_name='wikitext-103-raw-v1',
    add_special_tokens=False,
    packing=True,
)
rows = tokenize_into_blocks(load_raw_dataset(packed_args, 'validation'), tokenizer, 512, packed_args)
result = evaluate_language_model(model, rows, data_collator=PackedCausalLMCollator(tokenizer))
```

The blocks must all have one length. Packed rows need `data_collator=PackedCausalLMCollator(tokenizer)`; without it they are refused. For the same model and blocks it gives the numbers `staticlm eval` writes, on the same device, when given `staticlm eval`'s `seed` (`seed=42` unless the config states one; the function's default is 0); `staticlm eval` with `bf16: true` on CUDA scores under `torch.autocast(dtype=torch.bfloat16)`, so wrap the call in it to match. With packed rows, its `block_size` is the longest row scored, where `staticlm eval` writes the configured `block_size`.
