# 学習と評価

## 学習のループ

学習には `transformers.Trainer` を使い、StaticLM 独自のループは持ちません。checkpoint、再開、logging(`report_to`)、seed、評価の間隔、bf16 の混合精度は Trainer の機能です。`report_to: wandb` や `report_to: tensorboard` を使う場合は、extra の `tracking` を入れてください(`pip install 'staticlm[tracking]'`)。[tracking.md](tracking.md) を参照。`StaticLMTrainer` が変えるのは次の点です。

- `log`: 各 log に throughput、入力トークン数、パラメータのノルム、perplexity、GPU メモリを足し、log する学習の loss が NaN か無限大なら例外を投げる。[log する指標](#log-する指標) を参照。

optimizer の 1 step で見るトークン数は `per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps x block_size` で、同梱の設定を GPU 1 枚で動かすと 32,768 です([batch size とメモリ](#batch-size-とメモリ) を参照)。GPU が複数のときは、各プロセスがどの batch でも自分の取り分を読みます。[distributed.md](distributed.md) を参照。

## データ

`staticlm train` と `staticlm eval` は、transformers の example script `run_clm.py` と `run_mlm.py`(v4.55.0)と同じ手順と引数名でテキストを準備します([configuration.md](configuration.md#各引数の説明の参照先) を参照)。

1. `datasets.load_dataset` がテキストを読みます。読む先は、`dataset_name`(と `dataset_config_name`)で指定する Hub の id かローカルのディレクトリ、または `train_file` と `validation_file` のファイルです(`.txt` は 1 行が 1 テキスト。`.csv`、`.json`、`.parquet` は `text` 列、なければ最初の列)。ローカルのパスも `hf://` のパスも使えます。validation の split がないときは、train の split の先頭 `validation_split_percentage` %(5)を validation に回します。
2. `static_model_name_or_path` の tokenizer(`AutoTokenizer`)が各テキストをトークン化し、`add_special_tokens: true`(既定)のときは前後に特殊トークンを付けます。付けるのは tokenizer 自身の template が足すもので、`tokenizer(text)` と同じです。potion の tokenizer では各テキストの前が `[CLS]`(id 2)、後ろが `[SEP]`(id 3)です。Llama の tokenizer では前に BOS が付き、GPT-2 の tokenizer では何も付きません。`append_eos_token: true` にすると、さらに各テキストの後ろに tokenizer の EOS を付けます([テキストの終わり](#テキストの終わり)を参照)。
3. `group_texts` が 1,000 テキストずつの batch ごとにトークンを連結し、`block_size` トークン(既定値かつ上限は、モデルの Transformer の `max_position_embeddings`)のブロックに切ります。ブロックは 2 つのテキストの境目をまたぐことがあります。各 batch の最後の完全なブロックより後ろのトークンは捨てます。
4. Trainer はブロックを epoch ごとに新しいランダムな順(`seed` で決まる)で読みます。epoch 数は `num_train_epochs` で決まります。`max_steps` を指定するとそちらが優先され、ブロックを読み切ると Trainer が次の epoch を始めます。`max_train_samples` と `max_eval_samples` は先頭のブロックだけを残します。

各ブロックが持つのは `input_ids` だけです。ラベルは collator が作ります。因果言語モデルでは batch ごとに `input_ids` をコピーし(ずらすのはモデルの側です)、masked language model ではマスクしたトークンをラベルにします([masked language model](#masked-language-model) を参照)。

`run_clm.py` と `run_mlm.py` との違いは次のとおりです。

- 空のテキストと空白だけのテキストは飛ばします。`run_clm.py` ならそれぞれを `[CLS] [SEP]` にトークン化します。wikitext-2 の validation の split では、3,760 行のうち 1,299 行が空白です。
- `add_special_tokens: false` にすると本文のトークンだけを残します。同梱の WikiText-103 の設定はこれを使い、ブロックを予備実験で学習した窓と同じにしています。
- ブロックに残すのは `input_ids` だけで、tokenizer の `attention_mask` と `token_type_ids` は残しません。どのブロックも埋まっているので mask はすべて 1 になり、GPT-2 の Transformer は `token_type_ids` を渡すと token type の埋め込みを足してしまうためです。`run_clm.py` のブロックは `input_ids` のコピーである `labels` も持ちますが、StaticLM では collator が batch ごとにそのコピーを作るので、キャッシュにはブロックを 1 回だけ書きます。
- `block_size` の既定値はモデルの Transformer の `max_position_embeddings`(同梱の言語モデルでは 512)で、これを超える値は指定できません。`run_clm.py` は tokenizer の `model_max_length` を使い、1,024 で頭打ちにします。
- ファイルは `.parquet`(FineWeb)でも構いません。`dataset_name` とファイルを一緒に指定すると、ファイルを無視するのではなくエラーにします。`train_file` と `validation_file` は別々に読むので、評価しない run は validation のファイルを読みません。
- `streaming` には validation の split がある data(`validation_file`、またはその split を持つ dataset)が必要で、ないときはエラーにします。`run_clm.py` は stream の行を番号で振り分けますが、dataloader の worker はそれぞれ自分の shard の行を 0 から数えるので、学習と `staticlm eval` で別の行を取り分けることになるためです。
- トークン化するのは run が使う split だけです。train の split と、Trainer が評価するとき(`eval_strategy`)の validation の split です。`run_clm.py` はすべての split をトークン化します。
- ブロックは、ちょうど `block_size` 個の int32 の id の list として保存します。

捨てる余りの量は、テキストが 1,000 個ずつの batch にどう分かれるかで変わります(`preprocessing_num_workers` もテキストをその数の連続した shard に分けるので影響します)。平均すると 1 batch あたり半ブロックを捨てます。FineWeb の 1,048,581 文書(約 706M トークン)のファイルなら、約 1,049 batch x 256 = 270k トークン、つまりトークンの 0.04% です(見積もり。先頭 20,000 文書の標本では、1 batch あたり平均 320 トークンを捨てました)。以前のパイプラインはファイル全体を 1 本に連結してから切っていたので、捨てるのは 512 トークン未満でした。

以前の `train_windows: random`(一様にランダムな位置から重複を許して窓を取る)はなくなり、代わりの機能もありません。ブロックは各 batch の中で `block_size` の倍数の位置から始まり、1 epoch で各ブロックを 1 回ずつ読みます。

### テキストの終わり

因果言語モデルが生成を止めることを学ぶのは、学習データの各テキストが何かのトークンで終わっているときだけです。`staticlm train` はそのトークンを、tokenizer がテキストの前後に実際に付けるものから決めます。特殊トークンの名前からは決めません。名前と実際は一致しないことがあるからです。BERT の tokenizer は EOS を持たず、テキストを `[SEP]` で終えます。GPT-2 の tokenizer は EOS を持っていても何も付けません。Llama の tokenizer が EOS を付けるのは、`add_eos_token=True` で作ったときだけです。`tokenizer.json` から読んだ tokenizer(保存した Llama の tokenizer はこう読まれます)で `tokenizer.add_eos_token = True` にすると、template を `add_bos_token` から作り直します。読んだ tokenizer ではこれが false なので、BOS が落ちます。

| tokenizer | テキストの前後 | モデルが学ぶ終了トークン |
|---|---|---|
| BERT WordPiece(potion) | `[CLS] text [SEP]` | `[SEP]` |
| `add_eos_token=True` で作った Llama、T5 | `<s> text </s>`、`text </s>` | `</s>` |
| GPT-2、既定の Llama | `text`、`<s> text` | なし。下のとおり止めます |
| GPT-2 か Llama で `append_eos_token: true` | `text <eos>`、`<s> text </s>` | EOS |

`add_special_tokens: true` で、テキストがどのトークンでも終わらない因果言語モデルを学習しようとすると、データを読む前に止めます。エラーには設定方法を書きます。1 つ目は `append_eos_token: true` で、各テキストの後ろに tokenizer の EOS を付けます。2 つ目は `tokenizer.add_eos_token = True` にして tokenizer を保存し直す方法です。これは、その設定で開始トークンを落とさずに EOS を付けられる tokenizer(GPT-2 のもの)のときだけ示します。3 つ目は `add_special_tokens: false` で、終了トークンなしで学習します。その場合、生成は `max_new_tokens` まで続きます。`append_eos_token` は、EOS を持たない tokenizer(potion の tokenizer)と、`add_special_tokens` ですでに各テキストが何かのトークンで終わるときには使えません。この設定はデータと一緒に記録します。token ブロックのディレクトリでは `token_blocks.json`、`train_sources` では学習の記録に書きます。書くのは true のときだけなので、この設定なしで作ったディレクトリのファイルは、以前の版が書き、読めるものと同じです。

### キャッシュとオフラインのノード

`datasets.map` の 2 つの段(トークン化と連結・分割)は、`datasets` のキャッシュ `HF_DATASETS_CACHE`(既定は `~/.cache/huggingface/datasets`)に Arrow のファイルを書きます。テキスト、tokenizer、`add_special_tokens`、`block_size` が同じなら、次の run はトークン化し直さずにそれを読みます(ほかの引数はキャッシュに影響しません)(`overwrite_cache: true` ならトークン化し直します)。最初の run では、生のテキストもそこで Arrow に変換し、Hub のデータもその下にダウンロードします。FineWeb の 20,000 文書で測ると、1 トークンあたり生のテキストの列が 4.6 バイト、トークン化したテキストが 4.0 バイト、ブロックが 4.0 バイト(int32 の input_ids)でした。706M トークンの FineWeb のファイルなら、ダウンロードの 2.15 GB に加えて約 9 GB を使います。そのトークン化には、Apple M シリーズのノート PC の 1 プロセスで約 5 分かかります(標本の 13.7M トークンで 6 秒)。`preprocessing_num_workers` を指定すれば複数のプロセスに分けられます。キャッシュはノードのローカルディスクか scratch に置いてください。ほかの job が書き込んで埋まる共有のディスクは避けます。

```bash
export HF_DATASETS_CACHE=/local/scratch/$USER/hf_datasets
```

インターネットにつながらないノードでは、`train_file` と `validation_file` でファイルのローカルの写しを指すか、つながるノードで `HF_DATASETS_CACHE` を埋めておき(1 回 run するか `datasets.load_dataset(name, config)` を呼ぶ)、オフラインのノードで `HF_HUB_OFFLINE=1` と `HF_DATASETS_OFFLINE=1` を設定します。static なモデル(`static_model_name_or_path` の表と tokenizer。指定していれば `output_static_model_name_or_path` も)も、同じように Hub のキャッシュ(`HF_HOME`)から読みます。同じ `HF_HOME` で先にダウンロードしておいてください(たとえば `hf download minishlab/potion-base-8M`。run で `static_model_revision` を固定するなら `--revision` も付ける)。`streaming: true` は、学習や採点をしながらテキストを読んでトークン化し、キャッシュを書きません。このとき学習はブロックをファイルの順に読み、`max_steps` が必要で、run のたびにトークン化し直します。`examples/config/eval/lm_fineweb.yaml` はこれを使い、学習に使っていないファイルの先頭 4,033 ブロックを、ファイル全体を変換せずに採点します。

以前の `staticlm-prepare` が書いた `.bin` は、もう読めません。同じデータを使うには、その元のコーパスを指定します。`wikitext103_potion8m` なら `dataset_name: Salesforce/wikitext`、`dataset_config_name: wikitext-103-raw-v1`、`add_special_tokens: false` を、`fineweb_potion8m` なら FineWeb の 2 つの parquet ファイルを `train_file` と `validation_file` に指定します(`examples/config/train/lm_baseline_fineweb.yaml` を参照)。以前の窓と同じなのは先頭のブロックだけで、1,000 テキストの最初の batch より後ろは、上で述べた余りの分だけすべてのブロックがずれます。そのため、以前の `.bin` の窓で測った validation の値は、新しいブロックで測った値とビット単位では比べられません。比べるモデルはすべて同じパイプラインで測り直してください。`staticlm eval` が同じ値を出すのは、同じブロックを採点したときだけです。引数で指定できるのはファイルと split で、文書の範囲は指定できません。`examples/config/eval/lm_fineweb.yaml` の `max_eval_samples: 4033` は以前の `valid` の split(validation のファイルの先頭 3,000 文書)にあたりますが、以前の `test` の split(3,000〜6,000 番目の文書)にあたる指定はありません。

### トークンブロックのディレクトリ

`staticlm tokenize` は、テキストのファイルを一度だけブロックに切ってディレクトリに書きます。`staticlm train` と `staticlm eval` は、テキストの代わりにこのディレクトリを読めます。

```bash
staticlm tokenize examples/config/tokenize/fineweb.yaml        # data/token_blocks/fineweb_000
staticlm tokenize examples/config/tokenize/fineweb.yaml \
  --text_file hf://datasets/HuggingFaceFW/fineweb/sample/10BT/007_00000.parquet \
  --output_dir data/token_blocks/fineweb_007
staticlm train examples/config/train/lm_baseline_fineweb_blocks.yaml
```

中身は、上の手順 1〜3 が同じ `static_model_name_or_path`、`block_size`、`add_special_tokens`、`append_eos_token`、`keep_linebreaks`、`preprocessing_num_workers` でファイル全体から切るブロックです。ファイル全体を入れるのは、`validation_file` を指定したときに `staticlm train` が `train_file` を読むのと同じです。`validation_file` がなければ、`staticlm train` は先頭の 5% を validation に回します。ディレクトリの形は `datasets.Dataset.save_to_disk` が書くもので、`input_ids` の列が 1 つあり、各行が `block_size` 個の id を持ちます。id は語彙が収まる最小の符号なし整数型で保存します(potion の tokenizer の 29,528 トークンなら uint16)。最後に `token_blocks.json` を書きます。ここには、テキストのファイル、static なモデル、語彙の大きさとそのトークン列の SHA-256、設定、ブロック数を記録します。FineWeb の `000_00000.parquet` の先頭 19,990 文書(512 トークンのブロック 26,726 個、13.7M トークン)では、ディレクトリは 1 トークンあたり 2.0 バイトでした。テキストで学習したときに残る `datasets` のキャッシュは 12.6 バイトです。

`cache_dir` には、`datasets` の Arrow ファイルとキャッシュ(この標本で 1 トークンあたり 14.6 バイト)と、static なモデルの tokenizer と `hf://` のファイルのダウンロード(`cache_dir/hub`)が入ります。インターネットにつながらないノードでは、先にそこへダウンロードしておいてください。`HF_DATASETS_CACHE` にも Hub のキャッシュにも書かず、`output_dir` には結果だけを書きます。`cache_dir` はノードのローカルディスクに置き、終わったら消してください。`output_dir` は存在しないか、空でなければなりません。

`train_blocks` と `validation_blocks` には、ディレクトリを 1 つ以上指定します。指定した順に連結し、memory map で読みます。id は Python の int として出てくるので、batch はテキストから作るものと同じです。`max_train_samples` と `max_eval_samples` は、連結したものの先頭のブロックを残します。`staticlm eval` は `validation_blocks` を受け取り、出力の JSON に記録します。

- テキストを読んだり切ったりする引数は、一緒に指定すると拒否します。`dataset_name`、`dataset_config_name`、`train_file`、`validation_file`、`validation_split_percentage`、`keep_linebreaks`、`streaming`、`preprocessing_num_workers`、`overwrite_cache`、`packing` です。packing には切る前のテキストが必要で、ブロックはもうそうではありません。streaming は、すでに memory map で読めるものを読み直すだけです。
- `train_blocks` で学習し、学習中に評価する run には `validation_blocks` が必要です。
- ディレクトリに `token_blocks.json` がないとき、記録と違う数のブロックがあるとき、run と違う語彙、`block_size`、`add_special_tokens`、`append_eos_token` で作られたときは、学習や採点の前に止まります。語彙はトークンの並びで照合します。トークンを変えずに tokenizer の template だけを変えた場合(`add_eos_token=True` で保存し直したときなど)は記録に残らないので、ディレクトリを作り直してください。`block_size` を指定しなければモデルの `max_position_embeddings` になるので、それより短いブロックのディレクトリには、その長さを `block_size` に指定してください。
- 読むブロックに語彙の外の id があるときも止まります。調べるのは `max_train_samples` で残すブロックだけです。
- この確認のために全ブロックを読むと、起動のたびに時間がかかります。512 のディレクトリ 74 個、45.2B トークン(84 GiB、ネットワーク上の volume)では、page cache に何もないとき 286 秒、全部あるとき 10 秒でした。ディレクトリを開くのにも別に 152 秒と 8 秒かかりました。そこで `staticlm tokenize` は、書いたブロックを一度だけ読み、最大の id を各 Arrow ファイルの大きさと更新時刻とともに `token_blocks_verified.json` に書きます。run はブロックを読まず、ここから最大の id を取ります。記録があるときは、`max_train_samples` で残すブロックだけでなく、ディレクトリの全ブロックで判定します。記録の後にデータファイルの大きさか更新時刻が変わったディレクトリでは、run が止まり、記録を書き直すコマンドを表示します。更新時刻をナノ秒まで保つコピー(`cp -a`、3.1 以降の `rsync -a`)なら記録はそのまま使えますが、`cp -r` では使えません。読めない記録でも run は止まります。以前の版で書いたディレクトリには `staticlm.data.verify_token_blocks(directory)` で記録を書けます。記録がなければ、これまでどおりブロックを読みます。
- ディレクトリを開くときは、Arrow ファイルの record batch ごとにヘッダを読みます。`save_to_disk` は 1,000 行ずつの batch で書くので、FineWeb の 1 ファイル(139 万ブロック)では 1,392 個になります。ネットワーク上の volume で何も cache にないとき、1 ディレクトリ 2.55 秒かかりました。10 万行ずつの batch なら 0.05 秒です。そこで `staticlm tokenize` は、記録を書く前にファイルを 10 万行ずつの batch で書き直します(`BATCH_ROWS`)。以前の版で書いたディレクトリは、`staticlm.data.compact_token_blocks(directory)` で同じように書き直せます。行は変わりません。古いファイルは `<name>.uncompacted` として新しいファイルの横に残し、そのパスを返します。NFS では、上書きの rename をしたファイルはどのノードからも消えるので、書き直す前から動いている run がそのディレクトリを読まなくなってから消してください。有効な記録があれば、ファイルを 1 つ書き直すたびに記録を更新します。記録がなければ、最後に全ブロックを読んで記録を書きます。

`join_token_blocks: true` を指定すると、ディレクトリを書き直さずに、`train_blocks` と `validation_blocks` から保存したものより長いブロックを読めます(`train_sources` はテキストを `block_size` で切るので、つないだディレクトリは読みません)。`block_size` が保存したブロックの長さの k 倍(512 のブロックから 2048 など)なら、連続する k 個のブロックを 1 つのブロックとして、batch が求めたときに memory map から読みます。n 個のブロックを持つディレクトリからは n // k 個のブロックができ、2 つのディレクトリにまたがるブロックはできません。`max_train_samples` と `max_eval_samples` はつないだあとのブロックを数えます。`block_size` が保存したブロックの長さの倍数でないとき、長さの違うディレクトリを混ぜたときは、run が始まる前に止まります。`join_token_blocks` を指定しなければ、短いブロックのディレクトリはこれまでどおり拒否し、1 つのブロックにいくつつなげばよいかをエラーに書きます。

つないだブロックはテキストのトークンの連続した並びです。例外は、1,000 テキストの batch(または `preprocessing_num_workers` の分担)の終わりをまたぐブロックです。最初の batch では、テキストを `block_size` で切ったときと同じブロックになります。それより後ろでは位置がずれます。`block_size` で切ると batch の終わりで最大 `block_size` - 1 トークンを捨てますが、保存したブロックが捨てるのはブロック 1 つ分より少ないので、各 batch には `block_size` で切ったときのトークンがすべて入り、さらに保存したブロックで最大 k - 1 個分が多く入ります。ディレクトリを書いたとき、各 batch の最後の完全なブロックより後ろのトークン(保存したブロック 1 つ分より短く、batch の最後のテキストの末尾と `[SEP]` を含みます)は捨てられています。そのため、この終わりをまたぐブロックでは、途中で切れたテキストのすぐ後に次の batch の最初のテキストの `[CLS]` が続きます。こうなるブロックは 1 batch に多くて 1 つです。FineWeb では 1 batch から 512 のブロックが約 1,300 個できるので、2,048 につないだブロックの多くて約 330 個に 1 つです。batch の終わりがちょうどつないだブロックの終わりに重なれば、その batch では起きません。つないだブロックで学習した run と、テキストを 2,048 で切ったブロックで学習した run は同じではありません。比べる run はどちらか一方の形にそろえてください。`evaluate_language_model` と Trainer は、つないだブロックをほかの行と同じように読みます。研究用コードの `span_lm` モデルでは拒否します。

ファイルを 1 つずつ書いたものは、すべてのファイルを 1 回の run で読んだときのブロックとは一致しません。各ファイルが 1,000 テキストの最後の batch の余りを捨て、`preprocessing_num_workers` はファイル全体ではなく各ファイルを分けるからです。比べる run はどちらか一方の形にそろえてください。

### 学習しながらソースを読む

`train_sources` を使うと、データ全体を保存せずに学習できます。各ソースは `NAME=PATH[,PATH...]` の形で書き、Parquet ファイル(ローカル、または `hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet` のような URL。glob は名前順に展開)とトークンブロックのディレクトリを並べます。並べた順に読みます。worker プロセス(`source_workers`。既定は使える CPU の数から 1 を引いた数)が 1,000 行ごとのテキストをトークン化し、上の手順 1〜3 が 1,000 テキストの batch を切るのと同じ切り方でブロックにします。空白だけのテキストを含まないファイルからは、`staticlm tokenize` が書くのと同じブロックが得られます。ブロックはスレッドが大きさの決まったキューに先回りして積みます。リモートのファイルは 2 本先まで `source_cache_dir`(既定は一時ディレクトリ)にダウンロードし、読み終えたら消します。

```yaml
train_sources:
  - web=hf://datasets/HuggingFaceFW/fineweb/sample/100BT/*.parquet
  - books=data/token_blocks/books
train_source_weights: [3, 1]      # 4 ブロックごとに web を 3、books を 1
max_train_samples: 1000000        # ブロック数。max_steps はここから決まる
dataloader_num_workers: 0         # ソースは自前のプロセスで読む
```

- 順序: 連続する 16 単位(1,000 行、またはディレクトリの 1,024 ブロック)のブロックをまとめてシャッフルします。並べ替えは `data_seed`(なければ `seed`)で決まります。予算(`max_train_samples`)は各ソースの割り当て分だけ先頭から読みます。読むブロックは、同じファイルをトークンブロックとして保存し `max_train_samples` で読んだ場合と同じで、大きい予算は小さい予算のブロックをすべて含みます。順序は、予算全体をシャッフルする保存経路とは違います。
- 混合: 各ソースを固定のパターンで 1 ブロックずつ交互に読みます。パターンは `sum(weights)` ブロックごとに各ソースを `train_source_weights` 個ずつ含みます。学習の log には毎回 `source_tokens/<name>`(そのソースからこれまでに読んだ token 数)が入ります。ソースのブロックが尽きたときは `source_exhausted` に従います。`error`(既定)なら学習を止め、`repeat` なら新しい並べ替えでファイルを読み直します。
- 再開: checkpoint から再開すると、その step の次のブロックから読み始め、それより前のブロックは読み直しません(Trainer の `ignore_data_skip` を設定します)。乱数の状態は、Trainer がデータを読み飛ばす場合と同じく、最初の batch を読んだ後に checkpoint のものに戻します(そうしないと、data loader がそこから seed を引く前に戻ってしまいます)。読んだ単位ごとのブロック数は、ソースと設定の記録 `data_sources.json` とともに `<output_dir>/data_sources` に残ります。違うソースや設定で再開しようとすると止まります。
- 障害: ダウンロードに失敗すると、失敗を毎回 log に残しながら最長 1 時間やり直します。学習ループがデータを 5 分待つと警告を出し、その後も 5 分ごとに出します。記録に残るのはファイルのパスで、中身ではありません。再開時に学習開始時と同じファイルを読むよう、`hf://` のパスには revision を固定してください(`hf://datasets/<repo>@<commit>/...`)。
- 多数のソース: `source_download: false` にすると、リモートのファイルはダウンロードせず、単位ごとに必要な row group だけをネットワーク越しに読みます。そのため 100 程度のソースを混ぜてもディスクは要りません。トークン化の各プロセスはすべてのソースを読み、各ソースが読んでいるファイルの footer を保持します(FineWeb のファイル 1 つで解析後約 10 MB)。そのためメモリはソース数に比例し、ソースが後ろのファイルへ進んでも増えません。各ソースは 2 窓分を先読みするので、こうした混合では `source_window_units: 1` にします(crawl はもともと 1 ブロックずつ交互に混ざります)。メモリと最初のブロックまでの時間は、ソース数 × 窓の大きさに比例します。読みに失敗すると最長 1 時間やり直します。`research/tools/fineweb_crawls.py` は FineWeb の crawl を大きさで重み付けしたソースとして書き出し、`research/tools/stream_rate.py` は混合が CPU だけで出せる速度を測ります。
- 除外する文書: `source_exclude_ids` に文書 id を 1 行に 1 つ書いたテキストファイルを指定すると、`id` 列がそこに含まれる Parquet の行をトークン化の前に除きます(トークンブロックのディレクトリには id がないので、そのまま全部読みます)。記録にはリストのハッシュが残るので、違うリストで再開しようとすると止まります。学習の log には毎回 `source_excluded/<name>`(これまでに見つかったリスト中の id の数。1 つの id は 1 回だけ数え、先読みした単位も含むので、終了時には読むはずだった除外文書の数の上限)が入り、`<output_dir>/data_sources/<name>.excluded.txt` にその id が残ります。`id` 列は文字列でなければなりません。ファイルの id と違う書式(FineWeb は `<urn:uuid:...>`)のリストは何にも一致しないので、数が 0 のままならリストがファイルに合っていません。
- ソースを読むのはメインプロセスだけで、各プロセスには割り当て分を渡します(accelerate の `dispatch_batches`。既定)。`dispatch_batches: false` と DeepSpeed AutoTP は受け付けません。

どのデータ経路でも、学習の log には `data_wait_share`(step の時間のうち、学習ループがバッチを待っていた割合)が入ります。待っている間も GPU はそれまでに積まれた step を実行していることがあるので、この値は GPU が遊んでいた時間の上限です。値が大きくても GPU が忙しければ問題はなく、GPU が遊んでいればデータ経路が遅すぎます。

### packing

<p align="center" class="slm-figure">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../_static/brand/diagrams/packing-dark.svg">
    <img alt="6、5、4 トークンの 3 つの文書と 1 トークンの padding を、16 トークンの 1 行に詰めた図です。document_ids は各トークンが属する文書(padding は -1)を、position_ids は文書ごとに 0 から数え直す位置を示します。attention の mask はブロック対角で、因果的な Transformer(GPT-2)では各ブロックが下三角、両方向の Transformer(BERT)では各ブロックが全面になり、どのトークンも文書の境界を越えて attention しません。" src="../../_static/brand/diagrams/packing-light.svg" width="830">
  </picture>
</p>

`packing: true` にすると、テキストの連結をブロックに切る代わりに、テキストを丸ごと行に詰め、各トークンが自分のテキストのトークンだけに attention を向けるようにします。trl 1.19 以降(`pip install 'staticlm[packing]'`)と、Transformer の全層が系列全体に attention を向ける `static_lm` のモデル(GPT-2 や BERT)が必要です。窓の中だけに attention を向ける層を持つ Transformer(ModernBERT の `local_attention`、`sliding_window`)は、テキストをトークン化する前にエラーにします。直すには `packing: false` にするか、ModernBERT なら `text_config` で `global_attn_every_n_layers: 1` にします。`sliding_window` は `block_size` 以上で影響がないときもエラーにします。因果言語モデルと masked language model のどちらにも使えます。

```bash
staticlm train examples/config/train/lm_baseline_fineweb_packed.yaml   # FineWeb の因果言語モデル
staticlm train examples/config/train/mlm_static_fineweb_packed.yaml    # FineWeb の masked language model
staticlm train examples/config/train/lm_baseline.yaml --packing true
```

1. テキストは上の手順 2 のとおりトークン化します。そのあと手順 3 の代わりに、`trl.data_utils.pack_dataset` が 1,000 テキストずつの batch ごとに、best fit decreasing でテキストを `block_size` トークン以下の行に詰めます。各行は `input_ids` と、行のテキストの長さを並べた `seq_lengths` を持ちます。ここでのテキストはデータの 1 行です。FineWeb なら 1 文書ですが、WikiText では 1 行(段落か見出し)です。best fit decreasing は長いテキストから詰めるので、`max_train_samples` と `max_eval_samples` が残す先頭の行には、先頭のテキストではなく、先頭の batch の長いテキストが入っています。
2. `packing_strategy: bfd_split`(既定)は、`block_size` より長いテキストを `block_size` トークンずつの断片と、それより短い最後の断片に切り、各断片を別のテキストとして詰めます。断片は位置 0 から始まり、前の断片を見ません。`[CLS]` で始まるのは最初の断片だけで、`[SEP]` で終わるのは最後の断片だけです。`packing_mask_document_starts` のときは、各断片の先頭のトークンも因果言語モデルの loss から外れます。`bfd` は最初の断片だけを残し、残りを捨てます。trl の 3 つ目の strategy の `wrapped` は `group_texts` と同じく連結を切るだけなので、`packing: false` がそれにあたります。run ごとに、切り捨てたトークン数と行の埋まり具合を log に出します。FineWeb の学習用ファイルの先頭 20,000 文書(`[CLS]` と `[SEP]` 付き)を `block_size: 512` で測ると、`bfd` はトークンの 48.1%(13.70M のうち 6.58M)を切り捨て、行は 99.2% 埋まりました。`bfd_split` はすべてのトークンを 26,821 行に詰め、行は 99.7% 埋まりました。packing なしのブロックは 26,737 個です。wikitext-2 の validation の split(`add_special_tokens: false`)では 512 トークンを超える行がないので、どちらも何も切り捨てず、行は 99.6% 埋まりました。
3. collator は各 batch を最も長い行に合わせて padding し、各トークンが行の中で何番目のテキストに属するかを並べた `(B, T)` の整数 tensor の `document_ids`(padding は -1)をモデルに渡します。`StaticLMModel.forward` はそれを、モデルの device 上で Transformer の入力と同じ dtype のまま、テキストごとに 0 から始まる位置と、`(B, 1, T, T)` の加算型の attention mask に変えます。mask の値は、attention を向けてよい位置が 0、それ以外がその dtype の最小値です。向けてよいのは自分のテキストの中だけで、向きはそのテキストを単独で入れたときの Transformer と同じです。`text_config` が `is_causal: false` のとき(transformers は attention の module の宣言によらず双方向の mask を作ります)と、`is_causal: true` を宣言する attention の module がないとき(BERT)は両方向、それ以外は前方だけ(GPT-2)です。テキストは同じ id が続く範囲で、同じ id が行の後ろで再び現れたら別のテキストになります。padding はそれだけで 1 つのテキストになります。transformers は 4D の mask をそのまま attention に渡します。GPT-2 と BERT のそれぞれについて、`sdpa` と `eager` の両方で、float32、bfloat16 の autocast、bfloat16 の重みのそれぞれで、詰めたテキストの logits が同じ行のもう 1 つのテキストを変えても変わらないこと、そのテキストを単独で入れたときの logits と一致すること(float32 では差 1e-5 以内)をテストで確かめています。
4. 因果言語モデルのラベルは `input_ids` で、padding と、`packing_mask_document_starts: true`(既定)のときは各テキストの先頭のトークンを -100 にします。先頭のトークンを残すと、前のテキストの最後のトークンがそれを予測するよう採点されるからです。loss は batch 内の採点するトークンの平均なので、各テキストは採点するトークンの数で重み付けされます(テキストを単独で入れた場合と一致することをテストで確かめています)。masked language model では packing なしと同じくトークンをマスクします([masked language model](#masked-language-model) を参照)。padding は特殊トークンなので選ばれません。

境界は `document_ids` としてモデルに渡り、それを読むのは `StaticLMModel` だけです。`attention_mask` や `position_ids` と同時に指定したとき、key と value の cache があるときはエラーにします(`generate` は使われない引数としてエラーにします)。transformers の Transformer に `document_ids` を直接渡すと、知らない引数として黙って捨てられ、テキストどうしが見えてしまいます。そのため、packing の collator は `static_lm` のモデル専用です。この packing のもとにした MIREI(https://github.com/iamtatsuki05/MIREI 、MIT License)は、decoder に折り返す `position_ids` だけを渡し、key と value の cache を切って、transformers がそこから packing 用の mask を作るようにしています。transformers はモデルが cache を持つとその導出を省きます。`use_cache` を有効のままにすると GPT-2 は学習中も cache を作るので、テキストどうしが見えてしまいます。encoder はそもそも導出しません。そこで StaticLM は、cache の設定に依存しないよう、境界を明示して渡します。

collator が 1 batch で渡すのは `B x T` 個の id です(512 トークンの行 128 個で 1.5 MiB。因果言語モデルの collator は CPU の 1 スレッドで 9 ms。collator が 4D の mask を作っていたときは 74 ms、130 MiB)。`B x T x T` の mask は、モデルが forward のたびに自分の device で作ります。学習の dataset は collator のために `seq_lengths` 列を残すので、`staticlm train` は `remove_unused_columns: false` にします。log のトークン数は行の平均の長さで数えます([トークン数](#トークン数) を参照)。

packing では、`eval_loss` と `staticlm eval` の `ce` は、各トークンを自分のテキストの中だけで、そのテキストの位置 0 から採点します。ブロックではトークンが前のテキストも見て、テキストの境目もまたいで採点されるので、packing ありの値はブロックの値と連続しません。packing したモデルどうしで比べてください。`packing: true` の `staticlm eval` は、各行について、ラベルが採点するトークンの交差エントロピーの平均を求め、その行ごとの平均の平均を区間とともに報告します。トークン数による加重平均ではありません。採点するトークンがない行(1 トークンのテキストや断片だけの行)は平均を持たないので、指標からも `num_blocks` からも除きます。結果には `packing_strategy` と `packing_mask_document_starts` も書きます。ブロックから 1 つのテキストを続ける生成は拒否します。packing した行は streaming できないので、validation のファイル全体をトークン化します。`examples/config/eval/lm_fineweb.yaml` なら `--packing true --streaming false` を付けます。

packing はデータ全体を詰めるので、`streaming` と併用するとエラーです。GPU での速度とメモリ、DDP、DeepSpeed は、packing では測っていません。

## masked language model

`mlm: true` にすると、因果言語モデルの代わりに、config の masked language model(`static_lm` では `StaticLMForMaskedLM`。[architecture.md](../conceptual/architecture.md#masked-language-model))を学習します。引数の名前は transformers の `run_mlm.py` と同じです。

```bash
staticlm train examples/config/train/mlm_static.yaml
staticlm train examples/config/train/mlm_static.yaml --mlm_probability 0.3 --text_config_overrides num_hidden_layers=4
```

ブロックは言語モデルのブロックと同じです。transformers の `DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=...)` が batch ごとにマスクします。トークンの `mlm_probability`(既定 0.15)を選び、選んだもののうち 80% を `[MASK]` に、10% をランダムなトークンに置き換え、10% はそのまま残します。選ばなかった位置のラベルは -100 です。ブロックには `special_tokens_mask` がないので、collator はどの id が特殊トークンかを tokenizer に問い合わせ、`[CLS]`、`[SEP]`、`[PAD]`、`[UNK]`、`[MASK]` を選びません。`run_mlm.py` は代わりに tokenizer の `special_tokens_mask` を残しますが、これが印を付けるのは tokenizer が足した `[CLS]` と `[SEP]` だけなので、`[UNK]`(wikitext-2 の validation の split の 243,578 トークンのうち 107 個)や本文に書かれた `[MASK]` をマスクすることがあります。マスクはブロックを読むたびに引き直すので(評価でも同じ)、同じ checkpoint を 2 回評価すると値が少し変わります。学習中のマスクは `StaticLMTrainer` が同じ割合で自分で引きます。乱数は micro-batch ごとに `seed`、step、micro-batch の番号、データ並列の rank から作り直すので、checkpoint から再開した学習は、中断しなかった学習と同じマスクを引きます(data loader の worker を使う場合も同じです)。collator は step より先に、checkpoint に残らない乱数でマスクを引くためです。この変更より前の StaticLM が書いた masked language model の checkpoint は、マスクを引き直せないので、再開を拒否します。log される `perplexity` はマスクしたトークンの loss の指数で、言語モデルの perplexity ではありません。因果言語モデルを採点する `staticlm eval` は、masked language model の checkpoint を指標の計算前に拒否します。`mlm: true` なしで `mlm_probability` に 0.15 以外を指定するとエラーになります。

`examples/config/train/mlm_static.yaml` は、幅 256 の BERT の層 1 つ(`examples/config/model/mlm_static.json`)を static な入力で学習します。幅、ブロック、トークン数、schedule は `lm_static.yaml` と同じです。BERT の config には、言語モデルと同じく `hidden_dropout_prob` と `attention_probs_dropout_prob` を 0.0 と書き(BERT の既定値は 0.1)、`type_vocab_size: 1` にしています。StaticLM は `token_type_ids` を読まないので、BERT はどの位置にも 1 行目の token type を足し、2 行目は学習されないからです。

model の config に `score_masked_only: true`(または `--config_overrides score_masked_only=true`)と書くと、学習の step は transform と出力層を、マスクした位置だけで計算します。loss と勾配は変わりません。小さいモデルの step で最も大きい出力層が、すべての位置ではなく `mlm_probability` の割合の位置だけを計算します。このときモデルは、training mode で `labels` を受け取ると、マスクした位置だけの logits を `(B, T, V)` ではなく `(N, V)` で返します。eval mode(評価や `Trainer.predict`)や `labels` がないときは、これまでどおりすべての位置を計算します。

### 文埋め込みモデルとして使う

学習した masked language model の本体は、[sentence-transformers](https://sbert.net) の文埋め込みモデルとして使えます。`staticlm train` は tokenizer を重みと同じディレクトリに保存し、sentence-transformers の `Transformer` モジュールは本体を `AutoModel` で読むので、`import staticlm` さえすれば `trust_remote_code` は要りません。

```python
import staticlm  # static_lm を Auto クラスに登録する
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

# 学習した StaticLMModel を AutoModel で読む。max_seq_length は examples/config/model/mlm_static.json の
# max_position_embeddings。sentence-transformers は最大長をモデルではなく tokenizer から読む。
body = Transformer('outputs/mlm_static', max_seq_length=512)
encoder = SentenceTransformer(modules=[body, Pooling(body.get_embedding_dimension(), 'mean')])
embeddings = encoder.encode(['the cat sat on the mat', 'a dog barked'])  # (2, 256)
encoder.save('outputs/mlm_static/sentence_encoder')  # SentenceTransformer(このディレクトリ) で読み直せる
```

本体を読むとき、transformers は masked language model の head(`transform.*`、`lm_head.*`)を想定外の重みとして報告しますが、本体はすべて読み込まれます。mean pooling は padding を除き、双方向の Transformer も padding には attention を向けないので、文の埋め込みは単独でも padding のある batch の中でも同じです。sentence-transformers は StaticLM の依存には入っていないので、別に入れてください。このコード例のモジュールと padding を確かめるテストは、sentence-transformers があるときだけ動き(6.3.0 で確認)、ないときは skip されます。対照学習で埋め込みモデルをさらに学習する機能は、まだありません。

[examples/train_masked_lm.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/train_masked_lm.py) は masked language model を学習して、この形で埋め込みモデルを保存します。[examples/evaluate_embeddings.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/evaluate_embeddings.py) は埋め込みモデルを STS-B で評価します。

### 分類のタスクで fine-tuning する

`StaticLMForSequenceClassification` は、学習した masked language model の本体に分類器を載せます。padding 以外のトークンの hidden state の平均(`classifier_pooling: mean`、既定)か先頭のトークンの state(`cls`)を取り、dropout(`classifier_dropout`、既定 0.0)と線形層 1 つを通します。`num_labels` が 1 なら STS-B のような回帰で、loss は平均二乗誤差です。それ以外ではクラスの cross-entropy です。`AutoModelForSequenceClassification` は masked language model のディレクトリから本体を読み、分類器はランダムに初期化します。このとき transformers は masked language model の head(`transform.*`、`lm_head.*`)を想定外の重みとして、分類器を新しく初期化したものとして報告します。文のペアは tokenizer がつなぐとおり `[CLS] A [SEP] B [SEP]` で渡します。StaticLM は `token_type_ids` を読みません。

```python
import staticlm  # static_lm を Auto クラスに登録する
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained('outputs/mlm_static', num_labels=2, classifier_dropout=0.1)
tokenizer = AutoTokenizer.from_pretrained('outputs/mlm_static')
batch = tokenizer(['a fine film', 'a dull film'], padding=True, return_tensors='pt')
logits = model(**batch).logits  # (2, 2)。ほかの分類器と同じく transformers.Trainer で学習する
```

### トークンの行を model2vec に書き出す

`to_static_model(tokenizer, normalize=False)` は、`static_lm` のモデル(`StaticLMModel`、`StaticLMForCausalLM`、`StaticLMForMaskedLM`)のトークンの行を、[model2vec](https://github.com/MinishLab/model2vec) の `StaticModel` にします。`StaticModel` は、文をそのトークンの行の平均で埋め込み、Transformer を使いません。`model2vec` extra が必要です(`pip install 'staticlm[model2vec]'`)。

```python
import staticlm  # static_lm を Auto クラスに登録する
from model2vec import StaticModel
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained('outputs/lm_baseline')
tokenizer = AutoTokenizer.from_pretrained('outputs/lm_baseline')
model.to_static_model(tokenizer, normalize=True).save_pretrained('outputs/lm_baseline/model2vec')
static_model = StaticModel.from_pretrained('outputs/lm_baseline/model2vec')
embeddings = static_model.encode(['the cat sat on the mat'])  # (1, 256)
```

[examples/export_model2vec.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/export_model2vec.py) は、保存したモデルでこの手順を動かします。

書き出すのは入力側だけで、出力層(出力用の別の表 `output_static_table` を含む)は `StaticModel` に入りません。保存先は専用のディレクトリにしてください。model2vec は自分の `config.json` を書くので、モデルの `config.json` が置き換わってしまいます。sentence-transformers は同じディレクトリを `StaticEmbedding` モジュールとして読み、`normalize=True` ならその後に `Normalize` を置きます(sentence-transformers 6.3.0 と model2vec 0.11.0 で確認)。

`StaticModel` の行数は `vocab_size` で、tokenizer のトークン id ごとに 1 行です。トークン `x` の行は、`x` が Transformer の入力に寄与するベクトル、つまり `x` 単独を入れたときの入力の埋め込みの出力です([architecture.md](../conceptual/architecture.md#言語モデル) の表を参照)。幅はどの `input_embedding` でも Transformer の `hidden_size` です。`learned` では学習した行 `W_e[x]` になります。それ以外では学習した射影で、`static` なら `P E[x]`、`static_small` なら `P [E[x]; S[x]]`、`static_init` なら `P E'[x]`(学習済みコピーに `P` をかけたもの)です。そのため `static` でも、元の static な表ではなく学習した結果を書き出します。

位置埋め込み(GPT-2)や、位置と token type の埋め込みと LayerNorm(BERT)は Transformer が入力の埋め込みの後で足すので、行に位置の情報は入りません。ここで書き出すのは行だけです。各トークンを Transformer 全体で埋め込む model2vec の蒸留とは違います。model2vec の `distill` extra(0.11.0)は transformers 5.4 より前を要求し、StaticLM では使えません。

## 学習率の scheduler

`lr_scheduler_type` で選びます。既定は WSD(warmup、stable、decay)で、Trainer の既定の `linear` とは違います。`lr_scheduler_kwargs` を指定しなければ、`warmup_steps`(既定は 0)の warmup の後、最後の 30% の step で 0 まで線形に下げます。同梱の設定は schedule をすべて書いています。

```yaml
lr_scheduler_type: warmup_stable_decay
warmup_steps: 0.03            # 1 未満の値は max_steps に対する比
lr_scheduler_kwargs:
  num_decay_steps: 3000       # 10,000 step の 30%(0.3 と書いても同じ)。stable は残りの step
  decay_type: linear
  min_lr_ratio: 0.0
```

`num_decay_steps` は step 数か、1 未満の小数なら学習の step 数に対する比です。decay は線形で、学習率は最大値から最後の step の `min_lr_ratio` × 最大値まで直線で下がります。`lr_scheduler_kwargs` に `num_decay_steps` と `decay_type` がなければ、staticlm が `num_decay_steps: 0.3` と `decay_type: linear` を補います(transformers のままだと cosine で下げ、`num_decay_steps` がないと動きません)。cosine で下げたいときは `decay_type: cosine` にします(コマンドラインなら `--lr_scheduler_kwargs '{"num_decay_steps": 3000, "decay_type": "cosine", "min_lr_ratio": 0.0}'`)。transformers にはもう 1 つ `1-sqrt` もあります。

以前の版の同梱設定は cosine で下げていました([changelog](https://github.com/iamtatsuki05/staticlm/blob/main/CHANGELOG.md) を参照)。その設定で学習したモデルと、[research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md) にある WSD の実測値は、cosine の decay を使っています。

stable の区間がない transformers の `cosine` scheduler に替えるには、1 行を変えて WSD 用の引数を外します。

```yaml
lr_scheduler_type: cosine
lr_scheduler_kwargs: {}
```

コマンドラインなら `--lr_scheduler_type cosine --lr_scheduler_kwargs '{}'` です。`linear`、`constant_with_warmup`、`cosine_with_min_lr` など、transformers のほかの scheduler も同じように選べます。

## optimizer

既定は Trainer の AdamW で、bias と LayerNorm の重みには weight decay をかけません。予備実験と同じく全パラメータに weight decay をかける `decay_all_parameters` は、研究用の入口にあります([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#設定) を参照)。

`use_muon: true` にすると、2 つの optimizer で学習します。[Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)(`torch.optim.Muon`)は、語彙への射影を除くすべての `nn.Linear` と、GPT-2 の Transformer のすべての `Conv1D` の重みを更新します。attention と MLP の行列、入力の射影、`learned` 以外の `output_embedding` の写像 `lm_head.proj` です。残りは `optim` で指定した optimizer が更新します。埋め込みの表、語彙への射影、出力層の語彙と同じ行数の表(`lm_head.small`、`lm_head.rows_table`)、再帰層の重み、bias、LayerNorm の重みです。`muon_learning_rate`(既定 1e-3)と `muon_momentum`(既定 0.95)は Muon の設定で、既定値は `torch.optim.Muon` と同じです。`weight_decay` は Muon の行列と、もう一方の optimizer で decay をかけるパラメータに使います。Muon は行列を 1 step ごとに `1 - muon_learning_rate x weight_decay` 倍するので、同じ `weight_decay` でも、Muon の行列にはもう一方の optimizer の `muon_learning_rate / learning_rate` 倍(`muon_learning_rate` が 0.02、`learning_rate` が 1e-3 なら 20 倍)の強さでかかります。torch は Muon の学習率を、層ごとに `sqrt(max(1, 出力の数 / 入力の数))` 倍します。`muon_learning_rate` と log される値は、この補正をかける前のものです。GPT-2 の `Conv1D` は行列を転置して(入力 x 出力で)持ちますが、StaticLM は同じ層を `nn.Linear` で書いたときの倍率をかけます。attention の `c_attn` は `sqrt(3)`、その `c_proj` は 1、MLP の 1 つ目の行列 `c_fc` は 2、2 つ目の `c_proj` は 1 です(MLP の幅が既定の 4 倍のとき)。`optim` は `adamw_torch`、`adamw_torch_fused`、`adafactor`、`sgd` のどれかにしてください。1 つの schedule が両方の学習率を同じ係数で動かし(`reduce_lr_on_plateau` も使えますが、その場合 `muon_learning_rate` は log されません)、checkpoint は両方の状態を保存・復元します。`deepspeed` と一緒に指定するとエラーになり、`use_muon` の設定を変えて checkpoint から再開することもできません。

### 部分ごとの学習率

`learning_rate_multipliers` を指定すると、モデルの部分ごとに、schedule が決める学習率の何倍で学習するかを決められます。config ファイルでは `learning_rate_multipliers: {input: 3}`、flag では `--learning_rate_multipliers '{"input": 3}'` と書きます。`static_lm` のモデルの部分は `input`(`model.input_embedding`)、`body`(`model.text_model`)、`output`(`lm_head`。masked language model では `transform` も含み、分類モデルでは代わりに `classifier`)です。tied の出力層の表は入力層にあるので `input` に属し、`output` には bias だけが残ります。body の config が層ごとの種類を持つ場合は、種類ごとに `body` の下の名前ができます。lfm2 なら `body.conv` と `body.full_attention` です。種類はブロック全体を指し、ブロック内の norm と feed-forward も含みます。最後の norm は `body` にだけ属します。1 つのパラメータに複数の名前が当てはまるときは、最も細かい名前の倍率を使います。`{body: 0.5, body.conv: 2}` なら、conv のブロックは 2 倍、body の残りは 0.5 倍です。モデルにない名前はエラーになり、使える名前を一覧で示します。このエラーは trainer を作る時点で出ます。

倍率はパラメータが属する group の学習率にかかるので、学習率を決めるほかの設定とそのまま組み合わせられます。どの schedule も group ごとの peak に係数をかけます(`cosine_with_min_lr` の下限や `warmup_stable_decay` の減衰も同じです)。weight decay をかける group とかけない group は別々に分けられ、それぞれの decay を保ちます。`use_muon` のときは、その部分の行列を `muon_learning_rate` の倍率倍で学習します。log される `learning_rate` と `muon_learning_rate` は、倍率をかける前の値です。group とその順序はモデルと倍率だけで決まるので、再開した run も同じ group になります。`learning_rate` と同じく、再開した run の学習率は checkpoint から読みます。`optim` は `adamw_torch`、`adamw_torch_fused`、`adafactor`、`sgd` のどれかにしてください。

部分の名前はモデルの class が `components` の表(部分の名前から module のパスへ)で決めます。層の種類は Transformer の config の `layer_types` から作ります。config でこのフィールドの名前が違う場合は、`staticlm.models.static_lm.modeling_static_lm.BODY_LAYER_KINDS` に model type とフィールド名を登録します。

## GPU を待つ step

CPU は、GPU が今の step を計算している間に次の step の処理を GPU に積みます。ただし step の中で GPU 上の値を読むと、そこで GPU を待ちます。Trainer の次の 2 つの設定は毎 step 値を読むので、同梱の学習設定は両方を無効にしています。

- `logging_nan_inf_filter` は毎 step の loss が NaN か inf かを確かめます。既定値は Trainer と同じ `true` で、同梱の学習設定は `false` にしています。`false` では、NaN や無限大の loss が出ると次の log で学習が止まります([NaN や無限大の loss で学習が止まる](#nan-や無限大の-loss-で学習が止まる) を参照)。
- `include_num_input_tokens_seen` は batch ごとのトークン数を `.item()` で数えます。Trainer の既定は `no` で、同梱の設定でも指定しなくなりました。StaticLM は代わりに各 batch のトークン数を device 上で数え、log と checkpoint の保存のときだけ読み、同じ名前で log します([トークン数](#トークン数) を参照)。

RTX 3090 で Trainer を使い、交互に 3 回ずつ測った値は、両方有効で 442.5k トークン/秒、両方無効で 450.6k トークン/秒(+1.8%)でした。loss と重みはビット単位で同じです。Trainer の動作に戻すには、設定ファイルかフラグで `logging_nan_inf_filter: true` または `include_num_input_tokens_seen: true` を指定してください。

## batch size とメモリ

最初の 2 つは Trainer の機能で、StaticLM はモデルが checkpointing に対応するようにしただけです。3 つ目は StaticLM の設定です。

- `gradient_accumulation_steps: k` は、`per_device_train_batch_size` 個のブロックの micro-batch を `k` 回流してから optimizer の step を 1 回進めます。モデルの loss は同じ長さのブロックの平均で、Trainer は micro-batch ごとの loss を `k` で割るので、`B/4` の micro-batch 4 回の蓄積は、`B` の batch 1 回と同じ勾配になります。同じブロックを SGD で学習してこれを確かめるテストがあります(重みの差は 1e-7 以内)。`max_steps`、`logging_steps`、`save_steps`、scheduler が数えるのは optimizer の step で、micro-batch ではありません。
- `activation_checkpointing: true`(transformers 5 での名前。`gradient_checkpointing` は非推奨の別名)は、Transformer の各層の activation を保持せず、backward で計算し直します。loss と勾配は、使わない場合と同じです(両方をテストで確かめています)。
  `activation_checkpointing_kwargs: {every_n_layers: 2}` にすると、1 層おきに計算し直し、残りの層の activation は保持します。減る量は、全層で計算し直す場合の半分を少し超えます(4 x 256 と 8 x 512 の CPU での計測で 0.55。大小関係はテストで確かめています)。計算し直すのは Transformer の層だけです。小さいモデルで backward のために保持するものの大半は、出力層の語彙全体に対する loss で、トークンと語彙の 1 項目ごとに約 4 byte です(たとえば 512 トークンの 8 ブロック、語彙 29,528 なら 484 MB)。loss は logits 全体を必要とするので、checkpointing ではここは減りません。

- `global_batch_size: N`(StaticLM の引数。`per_device_train_batch_size` の代わりに使う)は、全プロセス合計の optimizer 1 step あたりのブロックの数を固定し、`per_device_train_batch_size = N / (データ並列のプロセス数 x gradient_accumulation_steps)` を計算します。割り切れない場合と、`per_device_train_batch_size` を既定(8)以外の値にした場合はエラーです。[distributed.md](distributed.md) を参照。`accelerator_config.split_batches: true` は、batch の設定によらずエラーです。各 batch をプロセス間で分けますが、`global_batch_size` と、log の `batch_size`、`consumed_samples`、`samples_per_second` は、`per_device_train_batch_size` を各プロセスが読むブロックの数とみなすためです。

optimizer の 1 step あたりのトークン数 = `per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps x block_size` で、`global_batch_size` を指定したときは `global_batch_size x block_size` です。データ並列のプロセス数は、別々の batch を読むプロセスの数です。world size(普通に `staticlm train` を動かせば 1、`torchrun` や `accelerate launch` ではプロセス数)です。GPU 1 枚で同梱の 32,768 トークンを保ったままメモリを減らすには、`per_device_train_batch_size: 16` と `gradient_accumulation_steps: 4`、または `global_batch_size: 64` と `gradient_accumulation_steps: 4` を組み合わせます。

## 精度

`bf16: true` のとき、forward は bf16 の autocast の中で計算します。重みと optimizer の状態は float32 のままで、loss は float32 の logits から計算します。学習中、モデルは logits を返さず loss だけを返します(`return_logits=False`)。accelerate は返された tensor をすべて float32 にコピーするので、その分を省くためです。評価と生成では logits を返します。同梱の `ds_config` の設定を `deepspeed` で使う場合は、代わりに DeepSpeed 自身の bf16 が働き、モデル全体を bfloat16 にします([distributed.md](distributed.md#deepspeed) を参照)。

## attention の kernel

attention は PyTorch の `scaled_dot_product_attention`(SDPA)で計算します。GPU 上の bf16 で SDPA が flash kernel を使うのは、mask を渡されなかったときだけです。学習の block には padding も cache も packing もないので、decoder に要るのは因果性(`is_causal=True`)だけで、encoder には何も要りません。そこで StaticLM は、`sdpa`(既定値)を指定した Transformer に attention `staticlm_sdpa` を使わせます。transformers の SDPA attention と同じもので、このような batch では mask を渡しません。`torch_compile: true` のとき、素の `sdpa` は SDPA に因果 mask を渡します。transformers は自分で作った位置を読めず、packing された系列でないと判断できないからです。このとき SDPA は memory-efficient kernel を使います。同じ理由で、masked language model の block 用 collator(`staticlm.data_collator.BlockMaskedLMCollator`)は、padding が付ける全要素 1 の `attention_mask` を外します。padding や packing した行、cache がある batch と、窓のある attention を持つ Transformer(`sliding_window`、または `full_attention` と `conv` 以外の `layer_types`)では mask を残します。logits と勾配は mask を渡す経路と同じです(テストで両方を確かめています)。RTX PRO 6000 Blackwell 1 枚、bf16、`torch_compile: true`、512 トークンの block 128 個の batch で、交互に 3 回ずつ測った中央値は、Llama 型の Transformer の学習 step が幅 128、320、768(2、5、12 層)でそれぞれ 4.6%、9.7%、13.1% 短く、LFM2 型では 2.4%、7.8%、5.7% 短くなりました。peak メモリの差は 0.06 GiB 以内です。float32 では 50 step の loss が 1e-6 以内で一致します。bf16 では kernel が違うので丸めが変わり、200 step の間に二つの経路の loss は千分の数ずれます。ずれの向きは一定しません。 学習を始めるときに、run はどちらの経路かを記録します。log に `attention: {'attn_implementation': ..., 'full_blocks_without_mask': ...}` の行を書き、W&B を使うときは同じ値を run の config の `staticlm_attention` に入れます。どの kernel を使っているかは、数 step を `torch.profiler` で CUDA activities を付けて profile すれば分かります。flash kernel なら `aten::_scaled_dot_product_flash_attention`、memory-efficient kernel なら `aten::_scaled_dot_product_efficient_attention` が呼ばれます。


### FlashAttention 2

SDPA の flash kernel は FlashAttention 2 です。PyTorch がその kernel を同梱しています(torch 2.15 の `torch/include/ATen/native/transformers/cuda/flash_attn/flash_api.h`。profile では `pytorch_flash::flash_fwd_kernel` と出ます)。したがって既定の `sdpa` は、ほかのパッケージなしで full block に FlashAttention 2 を使います。`attn_implementation: flash_attention_2` を指定すると、ほかの transformers のモデルと同じく、transformers 経由で `flash-attn` パッケージを使います。`StaticLMForCausalLM.from_pretrained(path, attn_implementation='flash_attention_2')` のように指定するか、`staticlm train` の設定に `attn_implementation` を書きます。パッケージがないとき(メッセージにパッケージ名と extra の `flash-attn` を出します)、Transformer の transformers のクラスが対応していないとき(recurrent body や mixer body など、attention を自前で持つ研究用ボディ)、packing した行と 4D の mask(block model の mask)には、エラーにします。ほかの実装に黙って置き換えることはしません。packing と 4D の mask には `sdpa` か `eager` を使ってください。Llama、LFM2、GPT-2、EuroBERT、ModernBERT、BERT のボディは対応しています。bf16 か fp16 でだけ動きます(`bf16: true` で学習してください)。`flash-attn` には torch と CUDA の組み合わせごとの wheel がそろっていません。`pip install 'staticlm[flash-attn]' --no-build-isolation` は、インストール済みの torch と CUDA に合わせてコンパイルするので `nvcc` が要ります(torch 2.15 と CUDA 13.2 では、2.8.3.post2 を C++20 でコンパイルする必要もあり、head dimension 64 の kernel だけで 4 コア 27 分かかりました)。文脈長 2,048 トークン、1 step 32 系列、幅 128・320・768(2・5・12 層)の Llama 型ボディ、bf16、`torch_compile: true` で、交互に 3 回ずつ測った中央値は次のとおりです。`sdpa` に比べて `flash_attention_2` の 1 step は、A100 PCIe 40GB でそれぞれ 0.9%、0.5%、1.8%、RTX PRO 6000 Blackwell で 0.2%、0.5%、0.6% 短くなりました。peak メモリは同じです。両者は同じ FlashAttention 2 の kernel を使います(profile では tile の形も同じです)。200 step の loss の差は 1 step あたり平均 0.002〜0.003 で、各 batch を 2 つに分けて勾配を積み上げたときの差と同程度以下でした。flash-attn は float32 では動かないので、float32 で一致を示すことはできません。既定値は `sdpa` のままにします。このパッケージで速くなるのはここでは 2% までで、torch と CUDA ごとにコンパイルが要るからです。

## log する指標

`logging_steps` ごとに、`StaticLMTrainer.log` が Trainer の `loss`、`grad_norm`、`learning_rate` に次の値を足します。Trainer が値を `log_history` に写し、`report_to` の integration に渡す前に足すので、どの記録先にも同じ名前で載ります。

| 名前 | 意味 |
|---|---|
| `perplexity` | `exp(loss)` |
| `param_norm` | 学習するすべてのパラメータの L2 ノルム(固定した静的テーブルは含めない) |
| `batch_size` | optimizer の 1 step あたりのブロックの数。データ並列の全プロセスの合計(Trainer の全体の batch) |
| `consumed_samples` | そこまでに学習したブロックの数。`global_step x batch_size`。batch の大きさ、accumulation の step 数、プロセス数を変えて再開した後は正しくない |
| `optimizer/{variance,variance_sqrt,momentum,weight}_{l2,l1,abs_max}` | optimizer が Adam の状態を持つすべてのパラメータにわたる 12 個の値。二次モーメントの推定(`exp_avg_sq`)、その平方根、一次モーメントの推定(`exp_avg`)、重みのそれぞれについて、L2 ノルム、L1 ノルム、絶対値の最大。llm-jp 版 Megatron-LM が `optimizer/...` として log する値で、W&B では `train/optimizer/...` と表示される。これらの状態を持たないパラメータは含めない。DeepSpeed の ZeRO では、このプロセスが持つ分のパラメータだけの値になる |
| `optimizer/muon_{momentum,weight}_{l2,l1,abs_max}` | `use_muon` のとき。Muon の momentum buffer と、Muon が更新する行列についての同じ 3 つのノルム。このとき上の `variance`、`momentum`、`weight` は、もう一方の optimizer のパラメータだけの値になる |
| `muon_learning_rate` | `use_muon` のとき。Trainer の `learning_rate`(もう一方の optimizer のもの)と同じ step での Muon の学習率。層ごとにかける `sqrt(max(1, 出力の数 / 入力の数))` 倍の補正(上の説明を参照)の前の値 |
| `seconds_per_step` | log の間隔での、optimizer の 1 step あたりの経過時間。データの読み込みは含め、評価と checkpoint の保存は含めない。計時は各起動の最初の step から始めるので、起動の準備と、再開時に checkpoint より前に読んだ batch を読み飛ばす時間は含めない(その最初の step のデータの読み込みも含めない) |
| `samples_per_second` | 間隔内の 1 秒あたりのブロックの数。全プロセスの合計で、Trainer の全体の batch(`per_device_train_batch_size x データ並列のプロセス数 x gradient_accumulation_steps`)/ `seconds_per_step` |
| `tokens_per_second` | 間隔内の 1 秒あたりの入力トークン数。全プロセスの合計。`num_input_tokens_seen` と同じ数え方 |
| `num_input_tokens_seen` | ここまでに学習した入力トークン数。評価と最後の log を含むすべての log に付く。[トークン数](#トークン数) を参照 |
| `max_memory_allocated_gib` | 前回の log 以降の、このプロセスの GPU での `torch.cuda.max_memory_allocated` の最大値。CPU では出さない |
| `eval_perplexity` | `exp(eval_loss)`。評価のたびに log する |

`samples_per_second` と `tokens_per_second` は log の間隔ごとの値です。Trainer の `train_tokens_per_second` は起動の開始からの平均なので、意味が違います。

### トークン数

StaticLM は、モデルが学習する各 batch の入力トークンのうち、padding でないものを数えます。padding は、batch の `attention_mask` が除くトークンと、packing した行(`packing: true`、[packing](#packing) を参照)の最後の文書より後ろのトークンです。どちらも持たない batch(`staticlm.data` が作る、長さのそろったブロックなど)は全トークンを数えます。そのため、ブロックの batch が満杯なら `num_input_tokens_seen` は `global_step x batch_size x block_size` になり、epoch の最後の batch は持っているブロックの分だけを数え、packing した行は padding を除いたトークンを数えます。行の長さにかかわらず、どの `datasets` の dataset でも動きます。

micro-batch ごとの数は device 上の tensor に足し、どの step もその値を読みません。StaticLM は log のたびと checkpoint を保存する前にだけ値を読み、`state.num_input_tokens_seen` に足して 0 に戻します。そのため log と `trainer_state.json` には同じ値が載り、再開したときは checkpoint の値から続けて数えます。DDP や DeepSpeed の ZeRO では、各プロセスが自分の batch を数え、読むときに 1 回の all-reduce で全プロセスの値を合計します。log の値は全プロセスの合計です。合計は、transformers が batch の要素の数を割るのと同じく、テンソル並列、コンテキスト並列、系列並列の大きさで割ります。step のトークンは、その optimizer の step が済んでから数えます。そのため step の途中で保存した checkpoint(`enable_jit_checkpoint`)にはその step の分は入らず、再開でその step をやり直すときに数えます。値を読む処理はプロセス間の集団通信なので、`trainer.log` を自分で呼ぶコードは、Trainer と同じく全プロセスで呼んでください。

`include_num_input_tokens_seen: true` は各 batch の padding も数えます。`non_padding` は `[PAD]` でない id を数えます。packing の batch は `attention_mask` を持たないからです。そのため数は行のトークンから、本文中の `[PAD]`(potion の tokenizer はこれも id 0 にします)を引いたものになります(本文に `[PAD]` がないテキストで、1 epoch で一致することをテストで確かめています)。

Trainer 自身の数え方を使わないのは、micro-batch ごとに `.item()` を呼び、そのたびに CPU が GPU を待つからです([GPU を待つ step](#gpu-を待つ-step) を参照)。Trainer の数え方を使うには `include_num_input_tokens_seen: true`(または `non_padding`)にします。このとき StaticLM は数えず、log と `trainer_state.json` の `num_input_tokens_seen` には Trainer の値が入ります。`tokens_per_second` は間隔内の Trainer の値を秒で割ったものになり、学習の各 log に Trainer の `train_runtime` と `train_tokens_per_second` も付きます。

### NaN や無限大の loss で学習が止まる

同梱の学習設定のように `logging_nan_inf_filter: false` にすると(既定値は Trainer と同じ `true`)、どこかの step の loss が NaN か無限大になったとき、その間隔で log する `loss` も NaN か無限大になります。`StaticLMTrainer.log` はその log を `log_history` と tracker に渡してから `RuntimeError` を投げます。同梱の設定のように log の step で checkpoint を保存する場合は、その step の checkpoint を保存する前に止まるので、`save_total_limit` が最後の正常な checkpoint を消すことはありません。次の場合は、2 つの log の間に保存した checkpoint の重みが NaN になることがあります。`save_steps` が `logging_steps` の倍数でない場合と、`max_steps` が `logging_steps` の倍数でないときの最後の step です。最後の log の後に NaN が出ると最後の `train_loss` が NaN になり、その log で学習が止まります。`staticlm train` がモデルを保存する前です。fp16 の loss scaler を使わない場合、そのような step が 1 回あると重みが NaN になり、学習は元に戻りません。最後の checkpoint から、たとえば `learning_rate` を下げて再開してください。

この確認は、Trainer が `logging_steps` ごとにすでに平均している loss を読むだけなので、待ちは増えません。有限のまま大きくなる loss は検出しません。それには `loss`、`grad_norm`、`optimizer/*` のノルムを見てください。

`logging_nan_inf_filter: true`(既定値)では、Trainer は NaN や無限大の step の loss を、その間隔のそれまでの step の平均で置き換え、学習は `max_steps` まで続きます。評価でも NaN や無限大のブロックを `eval_loss` から除きます。重みが NaN になると以降の step はすべて NaN になり、log される `loss` は `0.0`(`perplexity` は 1.0)、`grad_norm` は NaN になります。fp16 で loss scaler にそのような step を飛ばさせて学習を続けたい場合は `true` にしてください。

## 保存と共有

`staticlm train` は、学習したモデルを transformers の `run_clm.py` と同じく `output_dir` の直下に、Trainer の `checkpoint-*` のディレクトリと並べて保存します。中身は `config.json`、`generation_config.json`、`model.safetensors`、static なモデルの tokenizer、model card の `README.md` です。`push_to_hub: true` なら、学習の最後に Trainer がこのディレクトリを `hub_model_id` に上げます。

- 学習は tokenizer の pad token(potion では `[PAD]`、id 0)を Transformer の config と `generation_config.json` に書きます。`generate` と `pipeline` はここから読み、Trainer が揃えたことを知らせる警告も出なくなります。因果言語モデルは、データの各テキストが終わるトークン([テキストの終わり](#テキストの終わり))でテキストを終えることを学びます。そこで `staticlm train` はその id を `generation_config.eos_token_id` に書き、`generate` はそこで止まります。potion では `[SEP]`(id 3)です。`add_special_tokens: false` で `append_eos_token` もないときは書きません(tokenizer が EOS を持っていれば、transformers と同じく Trainer がそれを足します)。
- StaticLM のどのモデルも、`save_pretrained` は model card の `README.md` を書きます。ただし Trainer の checkpoint(`checkpoint-*`)には書きません。`staticlm train` と `Trainer.push_to_hub` が呼ぶ `StaticLMTrainer.create_model_card` は、学習の引数(学習率、batch の大きさ、step 数、optimizer、schedule とその引数、`bf16`)と、最後の学習・評価の loss をそれぞれの step と一緒に書きます。`load_best_model_at_end` では、重みを保存した最良の step の評価を書きます。StaticLM が書いた card はそのことを示す HTML のコメントで始まり、StaticLM が置き換えるのはその card だけです。コメントを消すか自分の `README.md` を書けば、`save_pretrained` も Trainer(再開した run も含む)も置き換えません。学習の引数と結果を書くのは `StaticLMTrainer.create_model_card` だけです。学習したモデルを読み込んで同じディレクトリに `save_pretrained` で保存し直すと、card はそれらの無い基本の card に戻ります。
- 使い方の例は、`hub_model_id` があればそれを使い、無ければ `<hub id or directory>` と書いて置き換えるよう促します。題名は、与えたディレクトリの最後の名前です。どの card にも path は入りません。ローカルの static なモデルやデータセットは metadata に載せず、ローカルの表は SHA-256 だけで示します。
- card の metadata は `library_name: staticlm`、task(`pipeline_tag`: `text-generation`、`fill-mask`、`feature-extraction`)、Hub から読んだ表なら `base_model` です。大きさは 2 つ書きます。学習するパラメータ数(`num_parameters()`)と、重みのファイルにある値の数です。後者は Hub がモデルの大きさとして示す数で、固定した static な表も数えます。
- `library_name: staticlm` の Hub での意味: `staticlm` が Hub のライブラリの一覧に登録されるまで、モデルのページに "Use this model" の snippet は出ません。task を省いた `pipeline(model=id)` は "This model is meant to be used with staticlm" で止まり、`pipeline('text-generation', model=id)` は動きます。`import staticlm` が無いと transformers はこのアーキテクチャを認識しません。そのため card は `pip install` の行と `import staticlm` から始めます。download 数は transformers のモデルと同じく `config.json` の取得で数えます。
- Trainer の push は `output_dir` のうち、transformers が除く `checkpoint-*` と `_` で始まる名前と、`runs/`、`wandb/`、`training_args.bin` を除く全部を上げます。これらはディスクには残ります。これは学習の最後の push(`staticlm train` が実行する `push_to_hub`)にも、`hub_strategy` で決まる学習中の push にも当てはまります。`every_save` は保存のたびに `output_dir` を上げ、`checkpoint` はさらに checkpoint を `last-checkpoint/` として、`all_checkpoints` は各 checkpoint をその名前で上げます。上げた checkpoint にも `training_args.bin` は入りません。Trainer はこの file を読まないので、ダウンロードした checkpoint から run を再開できます。`runs/` は TensorBoard の既定の log ディレクトリ(`report_to: tensorboard`)で、ディレクトリ名と file 名にはマシンのホスト名が入ります。`TENSORBOARD_LOGGING_DIR` で `output_dir` の別の場所に書いた log は上がります。`wandb/` は W&B のディレクトリ(`WANDB_USE_DOT_WANDB` では `.wandb/` で、これも除きます)で、`WANDB_DIR` か作業ディレクトリが `output_dir` のとき `output_dir` にでき、W&B の log と run の file を持ちます([実験の追跡](tracking.md)を参照)。`training_args.bin` は Trainer の引数をそのまま持ち、書いたとおりの `output_dir` と、そこに書いた場合は `hub_token` も含みます。`checkpoint` と `all_checkpoints` では、上げた `trainer_state.json` が、書いたとおりの `output_dir` の下の最良の checkpoint の path(`best_model_checkpoint`。`metric_for_best_model` を設定したときに記録されます)を持ちます。そのため `output_dir` は同梱の設定のように相対 path で書き、token は `HF_TOKEN` で渡してください。同梱の設定で 1 回学習したとき(transformers 5.24)、直下のほかの file にはホスト名、ユーザー名、ホームディレクトリは入っていませんでした。log や引数を Hub に置きたいときは、`huggingface_hub` で自分で上げてください。たとえば `HfApi().upload_folder(repo_id=..., folder_path='out/runs', path_in_repo='runs')` です。
- push は file を足して上書きするだけで、消しはしません。そのため、前の push が上げた `runs/`、`wandb/`、`training_args.bin` は repository に残ります。`HfApi().delete_files(repo_id=..., delete_patterns=['runs/*', 'wandb/*', '.wandb/*', '*training_args.bin'])` は、上げた checkpoint のものも含めて、既定の branch の現在の revision からそれらを消します(別の branch には `revision` を渡します)。前の commit には、履歴を書き換えるまで残ります。たとえば `HfApi().super_squash_history(repo_id=...)` は branch を 1 つの commit にまとめ、元に戻せません。
- `model.push_to_hub(repo_id)` と `model.save_pretrained(directory, push_to_hub=True, repo_id=...)` は、card の無い repository に `save_pretrained` の StaticLM の card を上げます。使い方の例には repository の id が入り、tag は transformers が足すもの(モデルの `model_tags` の `staticlm` と、渡した `tags`)を持ちます。repository にある card は、Trainer のものもほかのものもそのまま残り、transformers が tag を足すだけです。transformers と sentence-transformers の `push_to_hub` も、見つけた card を残します。調べる card は既定の branch のもので、別の `revision` への push でも同じです。新しい card にしたいときは、push の前に repository の `README.md` を消すか、`save_pretrained` が書いた card を上げてください。`save_pretrained(..., push_to_hub=True)` のあと、ディレクトリの `README.md` は上げた card になります。自分で書いた `README.md` があっても置き換わります。
- Trainer の push は `output_dir` の card(上記)を上げます。ただし repository の card が StaticLM の書いたものでないとき、つまり手で書いたものなどコメントの無い card のときは、その card が残ります。run のすべての push(最後の push も学習中の push も)が `README.md` を除き、そのことを log に 1 回書きます。card の無い repository と、StaticLM が書いた card のある repository には run の card が上がります。そのため、学習の引数と結果を書いた card が基本の card を置き換え、もう一度学習すれば前の run の card が置き換わります。ネットワークが無いときなど card を読めないときは、その push は警告を出して `README.md` を除き、学習は続きます。card を上げる push のたびに、既定の branch から card を読み直します。上の `model.push_to_hub` と合わせると、規則は 1 つです。コメントの無い card は置き換えず、StaticLM の card を置き換えるのは Trainer の card だけです。Trainer の card は学習したばかりの重みを説明しますが、`model.push_to_hub` の card は置き換える card より持つ情報が少ないからです。

## 好きな step で保存する

`save_strategy: steps` のとき、Trainer は `save_steps` ごとに保存します。学習の序盤に対数間隔で保存するなど、別の step で保存したい場合は、自分の `TrainerCallback` で `control.should_save` を決めてください。後から足した callback は Trainer の規則の後に動くので、その値が使われます。同梱の設定は checkpoint を 1 つだけ残す(`save_total_limit: 1`)ので、序盤の checkpoint を残すには上限を上げます。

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

## 評価

`staticlm eval` は validation の split の先頭から `max_eval_samples` 個のブロックを採点します(`examples/config/eval/lm.yaml` では WikiText-103 の validation の split の 512 トークンのブロックを最大 480 個。指定しなければすべてのブロック)。ブロックは `staticlm train` と同じ方法で切り([データ](#データ) を参照)、tokenizer はモデルと一緒に保存したものを使います。StaticLM は学習の `block_size` と `add_special_tokens` をモデルと一緒に保存しないので、評価の設定には学習と同じ値を明示してください。`add_special_tokens` は常に(同梱の評価の設定は明示しています)、`block_size` は学習で指定したときに書きます(どちらも既定はモデルの `max_position_embeddings`)。たとえば `examples/config/train/lm_baseline.yaml` で学習したモデルは `examples/config/eval/lm.yaml` で、`examples/config/train/lm_baseline_fineweb.yaml` は `examples/config/eval/lm_fineweb.yaml` で採点します。どの指標もブロックごとに計算し、ブロックの平均と、ブロックを単位に resample した bootstrap の 95% 区間を報告します。区間は、`seed` で初期化した NumPy の生成器で `bootstrap_samples` 回 resample した平均の 2.5 と 97.5 の percentile(`numpy.percentile`)です。試作の `boot` と同じ resample を引き、同じ percentile を取ることをテストで確かめています。

| 指標 | 意味 |
|---|---|
| `ce` | トークンの cross-entropy の平均(nats) |

言語モデルの指標は `ce` で、ブロックの長さは `block_size`(既定はモデルの `max_position_embeddings`)です。`static_lm` では `logits[:, t]` がトークン `t + 1` を予測するので、各ブロックの最初のトークンは採点しません。`examples/config/eval/lm.yaml` は予備実験と同じく `max_eval_samples: 480` で、WikiText-103 の validation の split の 512 トークンのブロックを 16 個ずつ採点します。この split にあるブロックは 465 個(以前の `valid.bin` の窓は 466 個)なので、すべてを採点します。研究用のモデルの指標は [research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#設定) にあります。

### 生成の質

`evaluator_name_or_path` を指定すると、`staticlm eval` は予備実験の `flow.py` と同じく、各ブロックの続きを生成して採点します。先頭の `prefix_length` トークンを prompt とし、モデルが `max_new_tokens` トークンを足し、別に学習した `static_lm`(評価用モデル。試作では 8 層)が新しいトークンを採点します。試作と同じく、サンプルは checkpoint の `eos_token_id`(`add_special_tokens: true` で学習したときは `[SEP]`)で止まりません。正解の続きはブロックの中で次のテキストへ続くので、どのサンプルも `max_new_tokens` トークンです。`examples/config/eval/lm_generation.yaml` はブロック 256 個、prompt 256 トークン、新しいトークン 64 個です。

| 指標 | 意味 |
|---|---|
| `<label>/nll` | 評価用モデルでの新しいトークンの平均 CE。低いほどよいとは限らない(繰り返しの多い文は低くなる) |
| `<label>/distinct` | 新しいトークンのうち異なるトークンの割合。`nll` と並べて読む |
| `<label>/match_gold` | 新しいトークンのうち、同じ位置の正解と一致する割合 |

ラベルは次のとおりです。`gold` は正解の続き(`nll` と `distinct` だけ)、`sample_t<T>` は `static_lm` を `temperatures` の各温度でサンプルしたものです。評価用モデルは、`bf16: true` でも試作と同じく float32 で採点します。試作との違いは、`distinct` にもブロックごとの区間を付けることです(試作は 64 窓のバッチごとに平均していました)。`temperatures` は、重複のない正の値にしてください。

### 生成の backend で採点する

`backend: torch` か `backend: onnx` を指定すると、`staticlm eval` は `StaticLMGenerator` と同じ方法でモデルを動かしてブロックを採点します。CPU 上で cache を使いながら 1 トークンずつ入力し、`ce` に加えて、batch の decode の 1 step の時間 `decode_step_ms`(平均と区間は batch について)を出します。`onnx` の設定も引数で指定できます。[コマンドラインで backend を測る](generation.md#コマンドラインで-backend-を測る) を参照してください。

### 結果の JSON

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

`metrics` の各項目は同じ 3 つの値を持ちます。上の数値は形を示すためのものです。`validation_blocks` を指定すると、JSON の `validation_file` のあとに `validation_blocks` が加わります。`backend` を指定すると、JSON の `metrics` のあとに `backend`、`backend_settings`(指定した backend の設定)、`backend_batch_size`、`backend_num_threads` が加わります。形は `staticlm.evaluation.EvaluationResult` が定めます(`EvaluationResult.model_json_schema()`)。

### Python から

`staticlm.evaluation.evaluate_language_model(model, blocks)` は、`input_ids` を持つ行(dict の list や `datasets.Dataset`)でモデルを評価し、同じ `EvaluationResult` を返します。データの項目(`dataset_name`、`dataset_config_name`、`validation_file`、`validation_blocks`、`packing_strategy`)は入りません。次の例は `examples/config/eval/lm.yaml` のブロックを評価します。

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


# 指標を足すには、(名前, ブロックごとの値) の組を yield する。ここでは CE と並べる。
def ce_and_distinct(input_ids):
    return chain(causal_lm_metrics(model, input_ids), [('distinct', distinct_ratio(input_ids))])


result = evaluate_language_model(model, blocks, metrics=ce_and_distinct)

# packing した行には、行の中のテキストの境目を付ける collator が要る。
packed_args = DataArguments(
    dataset_name='Salesforce/wikitext',
    dataset_config_name='wikitext-103-raw-v1',
    add_special_tokens=False,
    packing=True,
)
rows = tokenize_into_blocks(load_raw_dataset(packed_args, 'validation'), tokenizer, 512, packed_args)
result = evaluate_language_model(model, rows, data_collator=PackedCausalLMCollator(tokenizer))
```

ブロックはすべて同じ長さにします。packing した行には `data_collator=PackedCausalLMCollator(tokenizer)` が要り、無いと拒否されます。同じモデルとブロックで同じデバイスなら、`staticlm eval` と同じ `seed` を渡せば、`staticlm eval` が書く値と一致します。設定に `seed` がなければ 42 を渡します(この関数の既定は 0 です)。CUDA で `bf16: true` の `staticlm eval` は `torch.autocast(dtype=torch.bfloat16)` の中で評価するので、合わせるには呼び出しをその中に入れます。packing した行では、`block_size` は評価した行のうち最長のものの長さです。`staticlm eval` は設定した `block_size` を書きます。
