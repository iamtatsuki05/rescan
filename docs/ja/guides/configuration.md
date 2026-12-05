# 設定

`staticlm train` は transformers の example script `run_clm.py` と同じ形で引数を受け取ります。3 つの dataclass を `HfArgumentParser` で読み、引数名は `TrainingArguments` と `run_clm.py` に揃えてあります。`staticlm eval` も同じ形で 2 つの dataclass に読み、そのうち 1 つは `staticlm train` と共通のデータの引数です。

## 学習(`staticlm train`)

```bash
staticlm train [CONFIG] [--flag value ...]
```

`CONFIG` は省略できる平坦な YAML(`.yaml`、`.yml`)、JSON(`.json`)、TOML(`.toml`)のファイルで、引数名から値への対応を書きます。どの形式で読むかは拡張子で決まります。コマンドラインの flag はファイルの値より優先され、引数にないキーや flag はその名前を示すエラーになります。形式として読めないファイルも、ファイル名を示すエラーになります。flag は argparse が引数の型に変換します。ファイルの値は pydantic(lax モード)が変換します。文字列の `"false"` は bool の `false` に、文字列の `"1e-3"` は float の 0.001 になり、float の引数には int も書けます。変換できない値、数値の引数に書いた bool、引数の範囲を外れる値は、その引数名を示すエラーになります。検査はファイルの読み込み、未知のキー、引数をまたぐ検査、値の順に進み、コマンドは最初に失敗した段階のエラーをまとめて表示して、終了コード 1 で終わります。`staticlm train --help` で全引数と既定値を一覧できます。

同じ内容なら、3 つの形式のどれで書いても同じ引数になります。次の 3 つのファイルも同じ引数になります。形式によって読み方が違う値は次のとおりです。

- YAML が指数のある数値を float として読むのは、小数点と符号付きの指数の両方があるときだけです。`1e-3` や `1.0e3` は文字列として読まれ、float の引数がそれを数値に変換します。JSON と TOML は `1e-3` を数値として読みます。
- TOML には null がありません。既定値のままにするキーは書かないでください。
- YAML と TOML は `2026-12-02` のような引用符のない日付を日付として読み、文字列の引数ではエラーになります。引用符で囲んでください。
- `lr_scheduler_kwargs` のような dict の引数は、YAML では mapping、JSON では object、TOML では table か inline table で書きます。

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

logging は `run_clm.py` に揃えています。主プロセスでは StaticLM と transformers の INFO を出し(`--log_level` で変えられます)、ほかのプロセスでは WARNING 以上だけを出します。ライブラリとして import したときは、利用者の logging の設定を変えません。

同梱の設定は `examples/config/train/` にあります。言語モデルは `lm_baseline.yaml`、`lm_static.yaml`、`lm_static_tied.yaml`、masked language model は `mlm_static.yaml`、packing は `lm_baseline_fineweb_packed.yaml` と `mlm_static_fineweb_packed.yaml`、複数 GPU は `lm_static_distributed.yaml` です。研究用のモデルの設定は `research/config/` にあります([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md) を参照)。

### 各引数の説明の参照先

`staticlm train --help` を実行すると、すべての引数が既定値と説明つきで、次の 3 つのグループに分かれて表示されます。

- Model(`ModelArguments`): static なモデル、モデルの設定、その上書き
- Data(`DataTrainingArguments`): 名前と既定値を transformers の `run_clm.py` と `run_mlm.py`(v4.55.0)に揃えた引数
- Training(`StaticLMTrainingArguments`): `transformers.TrainingArguments` に `global_batch_size`、`use_muon`、`muon_learning_rate`、`muon_momentum` を足したもの

`staticlm schema train` は同じ引数を JSON Schema で出力します([後述](#設定ファイルの-schemastaticlm-schema))。help にない説明は、それぞれを使う場面のページにあります。

| 内容 | 参照先 |
|---|---|
| モデルの設定ファイル(`config_name`)の項目: `input_embedding`、`output_embedding`、`output_small_size`、`output_embedding_size`、`output_static_unit`、`text_config` | 英語版の API リファレンスの <a href="../../en/api/models.html#staticlmconfig" hreflang="en"><code>StaticLMConfig</code></a>。各方式が何を計算するかは [architecture.md](../conceptual/architecture.md#言語モデル) |
| テキストからブロックを作る手順と、`run_clm.py` との違い | [training.md](training.md#データ) |
| `datasets` のキャッシュと、インターネットにつながらないノード(static なモデルを含む) | [training.md](training.md#キャッシュとオフラインのノード) |
| `train_blocks`、`validation_blocks` と、それらが読むディレクトリを書く `staticlm tokenize` | [training.md](training.md#トークンブロックのディレクトリ) |
| `mlm`、`mlm_probability` | [training.md](training.md#masked-language-model) |
| `packing` とその設定 | [training.md](training.md#packing) |
| `logging_nan_inf_filter` | [training.md](training.md#gpu-を待つ-step) |
| `use_muon` と Muon の引数 | [training.md](training.md#optimizer) |
| 保存したモデルの中身と、表の出どころの記録 | [training.md](training.md#保存と共有)、[architecture.md](../conceptual/architecture.md#hugging-face-との関係) |
| `global_batch_size`、`deepspeed` | [distributed.md](distributed.md) |
| `report_to` と、追跡のツールの環境変数 | [tracking.md](tracking.md) |

### help に書いていない規則

- `dataset_name`、`train_file`、`train_blocks` のどれかが必要です。
- `config_overrides` の `key=value` の組は、モデルの設定を読んだあとに適用します。`run_clm.py` と違い、`config_name` で読んだ設定にも適用します。`config_overrides` では `text_config` の中の項目を変えられないので、Transformer の項目は `text_config_overrides` に Transformer 自身の名前で書きます(GPT-2 なら `n_layer=4`)。フラグで渡すとファイルの文字列全体を置き換えるので、残したい組も書き直してください。
- モデルの設定ファイルに設定のクラスにないキーがあるときと、モデルが受け付けない値(知らない `input_embedding` など)があるときは、学習を始める前にエラーになります。`output_embedding_size` を書いた設定には `output_static_model_name_or_path` が必要で、そのモデルの表の幅は `output_embedding_size` と同じでなければなりません。
- `label_names` のようなリストの引数は、1 つのフラグのあとに値を並べます(`--label_names start_positions end_positions`)。`report_to` だけは例外で、コマンドラインでは integration を 1 つか `all` しか渡せません。`--report_to wandb tensorboard` はエラーになり、`--report_to wandb,tensorboard` は 1 つの名前として読まれます。複数を指定するときは、設定ファイルにリストで `report_to: [wandb, tensorboard]` と書きます([tracking.md](tracking.md#有効にする) を参照)。
- 次の組み合わせは、引数を読む段階で `invalid arguments` として拒否され、メッセージに引数名が出ます。
  - `dataset_name` と、`train_file` または `validation_file`
  - `train_blocks` または `validation_blocks` と、テキストを読んだり切ったりする引数(`dataset_name`、`dataset_config_name`、`train_file`、`validation_file`、`validation_split_percentage`、`keep_linebreaks`、`streaming`、`preprocessing_num_workers`、`overwrite_cache`、`packing`)
  - `mlm: true` なしで 0.15 以外の `mlm_probability`
  - `packing: true` なしで、既定の `bfd_split` 以外の `packing_strategy`、または `packing_mask_document_starts: false`
  - `packing` と `streaming`
  - `mlm` と `packing_mask_document_starts: false`
  - `streaming` と、`preprocessing_num_workers` または `overwrite_cache`
  - `global_batch_size` と、`per_device_train_batch_size` または `auto_find_batch_size`
  - `use_muon` と `deepspeed`
- 拡張子の違う `train_file` と `validation_file` も拒否されますが、メッセージに出るのは引数名ではなくファイル名です(`the data files are read by one datasets builder, so need one extension: {'train': 'a.txt', 'validation': 'b.json'}`)。
- ローカルのディレクトリに `static_model_revision` や `output_static_model_revision` を付けても、引数の検査は通ります。止まるのはモデルを作る段階で、メッセージには引数名ではなくディレクトリ名が出ます。入力側と出力側で同じ文面です(`<directory> is a local directory, so revision='main' cannot apply to it`)。`output_static_model_name_or_path` なしの `output_static_model_revision` も同じ段階で止まります(`output_static_model_revision needs output_static_model_name_or_path`)。
- `streaming` には、validation の split がある data と `max_steps` が必要です。validation の split は、Trainer が評価するとき(`eval_strategy`)だけ読みます。

## transformers と torch から受け継ぐ既定値

transformers や torch の引数と同じ名前の引数は、その既定値を使います。元の引数を知っている人が戸惑わないようにするためです。次の既定値は、意図して元と変えています。

| 設定 | StaticLM | 元の既定値 | 理由 |
|---|---|---|---|
| `lr_scheduler_type` | `warmup_stable_decay` | `linear`(`TrainingArguments`) | 一から学習するときの既定として作者が選んだ([training.md](training.md#学習率の-scheduler) を参照) |
| WSD の `decay_type` | `linear` | `cosine`(`get_wsd_schedule`) | 作者が選んだ |
| WSD の `num_decay_steps` | 学習 step の 0.3 | なし。必ず指定する(`get_wsd_schedule`) | 既定の schedule に合わせて決めた |
| attention | mask のない full block では SDPA の flash の経路(`staticlm_sdpa`) | `sdpa` | 結果は同じで、学習が速い |
| `num_threads`(ONNX) | 4 と、プロセスが使える CPU 数の小さいほう | 0。ONNX Runtime が決める(物理コアごとに 1 スレッドを固定) | CPU を制限した環境では、ONNX Runtime の既定だと、最も速いスレッド数の 1.6〜9.7 倍の時間が decode にかかった |
| `packing_strategy` | `bfd_split` | `bfd`(trl の `pack_dataset`) | `bfd` では、FineWeb の先頭 2 万文書を block 512 で詰めると、トークンの 48% が捨てられる |
| `block_size` を指定しないとき | モデルの `max_position_embeddings` | 1024 が上限(`run_clm.py`) | 2,048 位置のモデルが、知らないうちに 1,024 で学習されてしまう |
| `model_type` | `static_lm` | なし(`run_clm.py`) | このライブラリが学習するのは `static_lm` のモデル |
| `max_new_tokens`(`staticlm eval`) | 64 | `generate` の `max_length` の 20 | 256 トークンの prompt では、生成する分が残らない |
| `classifier_pooling` | `mean` | `cls`(`ModernBertConfig`) | 既定の Transformer は因果なので、先頭のトークンは自分しか見ていない。双方向の本体でも、GLUE の予備実験では `mean` のほうが高かった(GLUE-L4 で 81.5 と 80.8、seed は 1 つ) |
| `provider`(ONNX) | `CPUExecutionProvider` | 使えるもののうち最初のもの(sentence-transformers の ONNX backend) | CPU 向けのライブラリで、decode の step は CPU でしか確かめていない |
| `temperature`、`top_p`(`staticlm serve`) | 指定しなければモデルの generation config に従う(既定は greedy) | 1 と 1(OpenAI の completions API) | transformers の `generate` と同じ |
| Muon の weight decay | Trainer の `weight_decay`(0.0) | 0.1(`torch.optim.Muon`) | 2 つの optimizer を 1 つの設定で扱う |
| 既定の `text_config` の `vocab_size`、`bos_token_id`、`eos_token_id` | 1、なし、なし | 50257、50256、50256(`GPT2Config`) | GPT-2 のトークンの表は static の表に置き換わる |

次の 5 つは以前は別の既定値でした。以前の動作が必要なら、以前の値を明示してください。`staticlm eval` の `--no_bf16` は既定値の変更でなくなったので、`--bf16 false` と書きます。

| 引数 | 以前 | 現在 | 元の引数 |
|---|---|---|---|
| `muon_learning_rate`(`staticlm train`) | 0.02 | 1e-3 | `torch.optim.Muon` の `lr` |
| `per_device_eval_batch_size`(`staticlm eval`) | 256 | 8 | `TrainingArguments` |
| `bf16`(`staticlm eval`) | true | false | `TrainingArguments` |
| `seed`(`staticlm eval`) | 0 | 42 | `TrainingArguments` |
| `logging_nan_inf_filter`(`staticlm train`) | false | true | `TrainingArguments` |

`seed` はノイズ、サンプリング、bootstrap の resample を決めます。そのため、`seed` を書いていない設定では信頼区間が変わり、生成(`evaluator_name_or_path`)を使うときはサンプリングした指標の値も変わります。`bf16` は CUDA での `ce` を変えます。`per_device_eval_batch_size` は評価にかかる時間を変えます。`backend` を使うときの `decode_step_ms` と、int8 のグラフ(`quantize`)の `ce` も変わります。int8 の `ce` は batch の大きさで変わるためです([generation.md](generation.md) を参照)。同梱の評価の設定は 3 つとも明示しているので、結果は変わりません。`logging_nan_inf_filter: true` では、毎 step で loss を確かめるために GPU を待ちます([training.md](training.md#gpu-を待つ-step) を参照)。同梱の学習設定と研究用の grid は false にしているので、学習は変わりません。

## 評価(`staticlm eval`)

`staticlm eval` は `staticlm train` と同じく `[CONFIG] [--flag value ...]` を受け取ります。省略できる平坦な YAML、JSON、TOML のファイルを読み、フラグがその値を上書きし、引数にないキーやフラグはエラーです。ログは `staticlm train` と同じく、INFO か `--log_level` で指定した level で出し、StaticLM のものは標準出力に、transformers のものは標準エラーに出します。

言語モデルは `examples/config/eval/lm.yaml`、生成の質は `examples/config/eval/lm_generation.yaml`、FineWeb で学習したモデルは `examples/config/eval/lm_fineweb.yaml` を参照してください。モデルの型は保存した `config.json` から読み、トークン化にはその隣に保存した tokenizer を使います。

`staticlm eval --help` は引数を 2 つのグループに分けて一覧にします。Eval(必須の `model_name_or_path` と `output_file`、batch の大きさ、bootstrap、生成、backend とその設定)と、Data(`staticlm train` のデータの引数から `train_file`、`train_blocks`、`max_train_samples`、`mlm`、`mlm_probability` を除いたもの)です。`staticlm schema eval` は同じものを JSON Schema で出力します。help に書いていないことは次のとおりです。

- `dataset_name`、`validation_file`、`validation_blocks` のどれかが必要です。
- `evaluator_name_or_path` に、続きを採点する保存した `static_lm` のモデルを指定すると、言語モデルは続きも生成します([training.md](training.md#生成の質) を参照)。これを指定せずに `prefix_length`、`max_new_tokens`、`temperatures` を指定するとエラーです。
- `packing` では `ce` が詰めた行ごとの平均の平均になり、ブロックの `ce` とは比べられません。`packing` は `streaming` とも生成とも併用できません([training.md](training.md#packing) を参照)。
- `temperatures` は 1 つのフラグのあとに値を並べ(`--temperatures 1.0 0.7`)、同じ値を 2 回書くことはできません。
- `prefix_length + max_new_tokens` は、ブロックの長さにも、評価に使うモデルの位置の数にも収まる必要があります。収まらないときは、評価に使うモデルを読んだあとで止まります(`prefix_length + max_new_tokens is <n>, but the blocks hold <block_size> tokens and the evaluator has max_position_embeddings=<m>`)。
- `backend` を指定すると、ブロックを生成の backend で採点します([generation.md](generation.md#コマンドラインで-backend-を測る) を参照)。`num_threads`、`quantize`、`file_name`、`provider`、`export` は `backend: onnx` の設定で、`backend` なしではエラーです。`backend: torch` に設定はありません。既定値と同じ値の設定は `backend` なしでも受け付けます。`backend` と一緒に `packing`、`evaluator_name_or_path` を指定するとエラーになり、既定値と同じ値でも同じです。`bf16` は CPU のときと同じく無視されます。

研究用のモデルの引数と指標(`noise_ratios`、`greedy`、`flow_steps`)は研究用の入口のものです([research/README_JA.md](https://github.com/iamtatsuki05/staticlm/blob/main/research/README_JA.md#設定) を参照)。

## トークンブロック(`staticlm tokenize`)

`staticlm tokenize [CONFIG] [--flag value ...]` は、`staticlm train` と同じように引数を読みます。`text_file`、`static_model_name_or_path`、`block_size`、`output_dir`、`cache_dir` が必須です。`add_special_tokens`、`append_eos_token`、`keep_linebreaks`、`preprocessing_num_workers` は `staticlm train` のものと同じで、ブロックを読む run は同じ `add_special_tokens`、`append_eos_token`、`block_size` を使う必要があります。`examples/config/tokenize/fineweb.yaml` と `staticlm tokenize --help` を参照してください。ディレクトリの中身と、`train_blocks` と `validation_blocks` による読み方は [training.md](training.md#トークンブロックのディレクトリ) にあります。

## 設定ファイルの schema(`staticlm schema`)

`staticlm schema tokenize`、`staticlm schema train`、`staticlm schema eval`、`staticlm schema serve` は、それぞれのコマンドの設定ファイルの JSON Schema を出力します。すべての引数の型、既定値、説明が入り、ほかのキーは許しません。残りはフラグで渡せるので、ファイルに必須の引数はありません。`staticlm schema result` は、`staticlm eval` が書く JSON の schema を出力します。JSON Schema を読めるエディタは、これで設定ファイルを補完し、検査します。たとえば VS Code の YAML の拡張機能は、ファイルの 1 行目のコメントで schema を指定します。

```bash
staticlm schema train > train.schema.json
```

```yaml
# yaml-language-server: $schema=train.schema.json
static_model_name_or_path: minishlab/potion-base-8M
```

schema は型を厳密に検査します。YAML の文字列 `1e-3` を float の引数に書くと、コマンドは変換して受け付けますが、エディタは誤りとして示します。`1.0e-3` と書いてください。逆に、`lr_scheduler_type` や `optim` のように名前か任意の文字列を受け取る引数は、schema ではどんな文字列も通り、知らない名前はコマンドが拒否します。schema が扱うのは StaticLM の引数だけで、研究用の入口に固有の引数は未知のキーになります。
