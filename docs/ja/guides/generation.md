# CPU での速い生成

`StaticLMGenerator` は、保存した `StaticLMForCausalLM` で、名前で選んだ backend を使って文を生成します。`onnx` の backend は ONNX に書き出したモデルを ONNX Runtime で動かすもので、CPU での decode の 1 step が PyTorch より速く、float32 の checkpoint なら greedy で同じトークン列を返します。

```python
import numpy as np
from transformers import AutoTokenizer

from staticlm import StaticLMGenerator
from staticlm.special_tokens import prompt_start_ids

tokenizer = AutoTokenizer.from_pretrained('path/to/model')
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx')
# 学習のテキストと同じ始まり方にする: モデルが記録した開始トークン(特殊トークン付きで学習した potion では [CLS]、
# 特殊トークンなしならなし)、続けて prompt。後ろに付く [SEP] は付けない。
start = prompt_start_ids(generator.config, tokenizer, add_start_token=None)
ids = np.array([[*start, *tokenizer('The weather is', add_special_tokens=False)['input_ids']]])
print(tokenizer.batch_decode(generator.generate(ids, max_new_tokens=64)))
```

`generate` は prompt と新しいトークンを numpy の配列で返します(`StaticLMForCausalLM.generate` は tensor で返します)。

[examples/generate_onnx.py](https://github.com/iamtatsuki05/staticlm/blob/main/examples/generate_onnx.py) は、保存したモデルを書き出し、同じ prompt から両方の backend で生成して、それぞれの時間とトークン列が一致するかを表示します。

## 前処理と後処理を入れた文字列の生成

`StaticLMTextGenerator` は文字列を受け取って文字列を返すクラスで、generator と tokenizer を持ち、指定があればその前後で自分で書いた関数を 2 つ呼びます。`preprocess(prompt)` は prompt ごとに呼ばれ、トークン化する文字列を返す関数です。`postprocess(prompt, completion)` は completion ごとに、渡したままの prompt と一緒に呼ばれ、返す文字列を返します。`staticlm serve` のリクエストも同じクラスを通ります([HTTP での提供](serving.md#前処理と後処理)を参照)。

このモデルの tokenizer は大文字と小文字を区別しない WordPiece なので、モデルが読む文字列は小文字になり、モデルも小文字で書きます。次の例では、`preprocess` で prompt をテンプレートに入れ、`postprocess` で各文の先頭を大文字に戻します。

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

処理の順は次のとおりです。prompt は `preprocess` を通り、特殊トークンなしで tokenizer にかけられます(tokenizer の normalizer が小文字にします)。その前に、学習の各テキストの先頭にあったトークンを置きます(`add_special_tokens: true` で学習した potion のモデルでは `[CLS]`、Llama の tokenizer では BOS、`add_special_tokens: false` で学習したモデルではなし。終了トークンは付けません)。モデルがその続きを生成し、終了トークンまでの新しいトークンを、decode した prompt に加わる文字列として `skip_special_tokens=True` で decode します。こうすると WordPiece の空白や単語の断片のつながりが正しくなります。その文字列が `postprocess` を通ります。返り値は prompt ごとに 1 つの completion で、prompt は含みません。`preprocess` と `postprocess` を渡さなければ、このページの冒頭の tokenizer と `generate` の呼び出しを同じ方法で decode した文字列と完全に同じです。どちらの関数も `str` を 1 つ受け取って 1 つ返します。ほかの型を返すと、その関数の名前を挙げた `TypeError` になります。呼び出しには `generate` の引数(`do_sample`、`temperature`、`top_k`、`top_p`、`eos_token_id`、`seed`)を渡せます。トークン数が同じ prompt は、サーバと同じく 1 つの batch で生成します。

どのトークンかは、`staticlm train` がモデルの `config.json` に `text_start_token_id` として記録します(特殊トークンなしで始まったテキストなら `null`)。`StaticLMTextGenerator` と `staticlm serve` はこの記録に従います。`add_start_token=True` か `False`(サーバでは `--add_start_token true` か `false`)を渡すと、記録より優先します。記録がないモデル(記録ができる前に学習したモデルや、別の trainer で学習したモデル。`python -m staticlm_research.train` は書きません)は、どちらかを渡すまで受け付けません。`add_special_tokens: true` で学習したモデル(このプロジェクトの FineWeb のモデルはこちら)なら `True`、`false` なら `False` です。id を渡す呼び出し(`StaticLMGenerator.generate`、`model.generate`)は、渡した id をそのまま使います。

この 2 つの関数は、次のものとは別です。

- tokenizer 自身の処理。モデルはこれで学習しているので、normalizer と decoder はそのまま使います。`preprocess` で大文字にした文字列も、tokenizer が小文字にします。
- 停止文字列。`postprocess` で文字列を切っても生成は止まらず、切った部分のトークンも生成されます。
- モデルと一緒に保存されるもの。読み込むたびに渡してください。
- `staticlm eval` で使うもの。`staticlm eval` は token id のまま採点し、生成した token を文に戻さないので、文を受け取る関数をかける場所がありません(文に戻して関数をかけ、もう一度 tokenize すると、また小文字になり、採点する token の数も変わります)。評価で `postprocess` を使うのは、外部のモデルが生成文を読む研究用の生成評価だけです。`python -m staticlm_research.gen_eval score ... --postprocess module:function` で指定し、`staticlm.truecasing:restore_case` も指定できます(`research/README_JA.md` を参照。規則による `sentence_case` ではそこで人の書いた参照文の点が下がり、`restore_case` はその判定モデルでは測っていません)。関数ありで計算した値は、関数なしの値と比べられません。

### 大文字を戻す

大文字を戻す方法は 2 つあり、費用が大きく違います。上の `sentence_case` のような規則(`i` を `I` にする 1 行を足したもの)は、何も追加せず、費用もかかりません。`staticlm.truecasing.restore_case` は、[truecase](https://pypi.org/project/truecase/) パッケージの統計的な truecaser を使い、人名や地名、略語の大文字も戻します(`pip install 'staticlm[truecase]'`。truecase 0.0.14 と nltk 3.10.4 で確認)。**メモリを約 520 MB 使い、読み込みに約 0.9 秒かかります。** このライブラリのたいていのモデルより大きな負担です。モデルは `staticlm.truecasing` を import した時点で読み込まれ、プロセスが終わるまで保持されます。

```python
from staticlm.truecasing import restore_case

text_generator = StaticLMTextGenerator.from_pretrained('path/to/model', backend='onnx', postprocess=restore_case)
```

計測の条件は次のとおりです。FineWeb の検証用ファイル(ファイル 007)のうち 300 文書、約 12 万語を使いました。各文書をこのモデル群の tokenizer(potion-base-8M のもの)に通して戻すと、小文字になり、アクセントが消え、WordPiece の空白が入ります。これはモデルの出力と同じ形です。語の大文字・小文字が元の文と一致したものを正解として数えました。時間は Apple M1 Max の 1 スレッドで、1,000 語あたりの値です。

| 処理 | 全体 | 文頭 (6,665語) | 名前など大文字で始まる語 (11,725語) | 略語 (1,293語) | I (982語) | 小文字のままにすべき語 (99,404語) | 1,000 語あたりの ms |
|---|---|---|---|---|---|---|---|
| なし | 82.9% | 9.2% | 0% | 0% | 0% | 100% | 0 |
| 規則: 文頭と `i` → `I` | 88.0% | 88.3% | 0% | 0% | 100% | 99.98% | 1.5 |
| `restore_case` | 90.9% | 89.6% | 34.0% | 27.1% | 100% | 98.9% | 16.8 |

`restore_case` は 1,000 語あたり 16.8 ms かかります。1 語は約 1.2〜1.4 トークンなので、1 トークンの decode を 1 ms とすると、生成時間は約 1.2〜1.7% 増えます。各文の最初の語は大文字にしますが、completion の最初の語を大文字にするのは、prompt が文を終えている(`.`、`!`、`?` で終わる)か空のときだけです。そうでなければ、prompt の最後の語を completion の最初の語の文脈に使います。変えるのは文字の大文字・小文字だけです。サーバはこの関数を複数のスレッドから同時に呼びますが、呼び出しはモデルを読むだけで何も書き込まない(`TrueCaser.get_true_case_from_tokens` は頻度を引くだけ)ので安全です。同時に呼ぶテストでも確かめています。

できないこと:

- 学習用の文章に出てこなかった語は、受け取った文字列で大文字が含まれていても、小文字で返します。見えている文脈では普通の語にも読める名前も、小文字のままになります。
- tokenizer が消したアクセントは戻りません(`Zürich` ではなく `zurich` のまま)。
- 略語の中の `.`(`e. g.` など)でも新しい文が始まったと扱います。数字に挟まれた `.`(`2. 0`)は文の終わりとして扱いません。
- 受け取る prompt は、`preprocess` を通す前のものです。
- 英語用です。ほかの言語の文には英語の統計が当てはめられるか、何も変わりません。
- 受け取る文字列には改行も見出しも残っていないので、句点のない見出しや箇条書きの先頭は文頭として扱われません。

モデルの出どころ: モデルは truecase パッケージが `truecase/data/english.dist` として同梱しているもので、パッケージと一緒に pip で入ります。StaticLM は再配布しておらず、実行時に何もダウンロードしません。コードのライセンスは、パッケージのメタデータでは MIT ですが、wheel に入っている `LICENSE` ファイルは Apache License 2.0 のひな形で、著作権者の行が埋まっていません。どちらも利用を認めるライセンスです。パッケージの説明には "A model trained on NLTK English corpus comes with the package by default" とあり、`Trainer.py` は `nltk.corpus.brown`、`reuters`、`semcor`、`conll2000`、`state_union` からモデルを作ります。これらのコーパスには、NLTK のデータ一覧に書かれた独自の条件があります。Brown は "May be used for non-commercial purposes."、Reuters-21578 は "Reuters Ltd. and Carnegie Group, Inc. have agreed to allow the free distribution of this data *for research purposes only*."、SemCor は Princeton の著作権表示を残すことを条件に "for any purpose" で利用でき、State of the Union は "public domain"、CoNLL 2000 は条件の記載がありません。研究以外で使う前に確認してください。

## backend の選び方

| `backend` | モデルを動かすもの | install | 用途 |
|---|---|---|---|
| `torch`(既定) | PyTorch。`StaticLMForCausalLM.from_pretrained` で読み、キャッシュ付きの forward を呼ぶ | 追加なし | `generate` と同じ greedy の列。PyTorch が使える device ならどこでも |
| `onnx` | ONNX Runtime。`onnx/model.onnx` を読む | `pip install 'staticlm[onnx]'` | CPU での速い生成 |

x86 の CPU(AMD EPYC 7313P、4 物理コア)での decode 1 step の ms です。条件は、学習済みの重み(FineWeb を 1 周、入力は `static_small`、幅 256 の GPT-2 の 4 層)、batch 1、greedy、prompt 16 トークン、新しいトークン 256、prompt の step を除外、7 回の中央値、onnxruntime 1.32.0、torch 2.15.0 です。計測中の node の load average は 5.4〜6.3 で、スレッドを増やした結果はこの影響を受けます。どの変種も `generate` と同じ列を出しました。

| 出力層 | `generate` 1 スレッド | `torch` 1 スレッド | `onnx` 1 スレッド | `onnx` 2 スレッド | `onnx` 4 スレッド |
|---|---|---|---|---|---|
| `learned` | 4.00 | 3.78 | 1.71 | 1.11 | 0.81 |
| `small_only`、学習する列 128 | 2.77 | 2.58 | 0.99 | 0.84 | 0.70 |
| `small_only`、学習する列 64 | 1.96 | 1.83 | 0.66 | 0.55 | 0.68 |
| `static`、potion-base-2M の行を長さ 1 にしたもの | 2.02 | 1.89 | 0.66 | 0.52 | 0.66 |

`onnx` は 1 スレッドで `generate` の 2.3〜3.1 倍、最良のスレッド数では 3.6〜4.9 倍の速さでした。PyTorch はスレッドを増やしても速くなりませんでした。数字に頼る前に、自分のモデルとマシンで測ってください。このページの `onnx` の時間と int8 の同じ列の数は、step のたびに cache 全体を写していた形式 1 の graph で測ったものです([ONNX への書き出し](#onnx-への書き出し)を参照)。形式 1 は prompt の全位置の activation をまとめて量子化していましたが、形式 2 は最後の位置だけを量子化します。そのため、prompt の後の int8 のトークンはこの数と変わることがあります。

どちらの backend もトークンを同じ方法で選びます。backend が次のトークンのスコアを出し、`StaticLMGenerator` が numpy で選びます。`torch` の greedy の列は `StaticLMForCausalLM.generate` と同じです。ただし、2 つのスコアの差が float の丸め誤差に収まる箇所では違うことがあります。`torch` は出力層を最後の位置だけに、`generate` は全位置にかけるためです。`onnx` の列が同じになるのは float32 の checkpoint のときです。書き出しは float32 で、`torch` は保存された dtype のまま動くので、bfloat16 の checkpoint では列が変わることがあります。

`do_sample`、`temperature`、`top_k`、`top_p` を渡さなければ、checkpoint の generation config の値を使い、そこにも無ければ transformers の既定を使います。`generate` と同じく、sampling しなければ greedy で、sampling するときの `top_k` は 50 です。sampling では、スコアを `temperature` で割り、上位 `top_k` 個(0 なら全部)と、確率の和が `top_p` 以上になる最少のトークンだけを残して、`numpy.random.default_rng(seed)` で引きます。残す最後のトークンと同点のトークンもすべて残します(transformers は sort で先に来たものを残します)。`top_k` で `top_k` 個に絞られる行は、その個数のトークンについて float64 で計算します。語彙全体を残す行(`top_k=0` か語彙数以上の場合と、`top_k` 番目のスコアに同点がある場合)は、transformers と同じく float32 で計算します。語彙全体を float64 で計算すると、1 ステップ分の推論と同じくらい時間がかかるためです。同じ backend なら同じ seed で同じ列になります。backend の間ではスコアが 1e-6 ほど違うので、確率がほぼ並ぶところで別のトークンを引くことがあり、torch で引く `generate` の列とも一致しません。

行は、checkpoint の `eos_token_id` か、渡した `eos_token_id` で終わります。終わった行は、`generate` と同じく、全部の行が終わるまで pad のトークンで埋めます。

次のものは扱いません。

- pad を含む batch。行の長さはそろえます。`attention_mask` に 0 があると `ValueError` です。
- prompt と新しいトークンが Transformer の `max_position_embeddings` より多くの位置を要るとき。生成の前に `ValueError` です。
- generation config のほかの設定のうち、`generate` の結果を変えるもの。`repetition_penalty`、`no_repeat_ngram_size`、`bad_words_ids`、`sequence_bias`、`min_length`、`min_new_tokens`、`forced_bos_token_id`、`forced_eos_token_id`、`suppress_tokens`、`begin_suppress_tokens`、`exponential_decay_length_penalty`、`remove_invalid_values`、`guidance_scale`、`watermarking_config`、`min_p`、`top_h`、`typical_p`、`epsilon_cutoff`、`eta_cutoff`、beam search などほかの decoding、`num_return_sequences`、`max_time`、`stop_strings` です(一覧は `UNSUPPORTED_GENERATION_SETTINGS`)。`generation_config.json` がこれを設定している checkpoint では、`from_pretrained` が `ValueError` を出します。file から外すか、`StaticLMForCausalLM.generate` を使ってください。
- masked 言語モデル。

## ONNX への書き出し

`export_onnx_model` は保存したモデルを書き出し、そのディレクトリに 2 つのファイルを書きます。

```python
from staticlm import export_onnx_model

export_onnx_model('path/to/model')
```

- `onnx/model.onnx`: モデルの 1 step。GPT-2、Llama、LFM2 の Transformer の module から書き下ろしたものです。新しいトークンとその位置、各 attention 層の key と value の cache、attention の bias 2 つを入力に取り、最後の位置の次トークンの score と、新しいトークンだけの key と value を返します。LFM2 の短い畳み込みの層は、直前 `conv_L_cache - 1` 位置で畳み込んだ値(gate を掛けた入力 `B * x`。`past.<layer>.conv`、`(batch, 幅, conv_L_cache - 1)`)を受け取り、新しいトークンまで進めた後の同じ長さの値(`new.<layer>.conv`)を返します。backend はこれを入れ替えて次の step に渡します。backend は cache を 64 位置ずつ伸ばす buffer に持ち、step のたびに新しい key と value をそこへ書き込んで、そのまま次の入力に渡します。そのため step は cache 全体を写さず、置かれた場所のまま読みます。key は転置との積で読みます。ONNX Runtime は既定の最適化レベルでこれを転置なしで読む 1 つの積に変えます。`graph_optimization_level` を `ORT_ENABLE_EXTENDED` より下げた `session_options` では転置が残り、step のたびに key を写します。batch の大きさ、入力の長さ、buffer の長さは動的なので、同じ graph に prompt 全体を 1 回で流し、その後 1 回に 1 トークンずつ流します。float32 で、dynamo の exporter(`torch.onnx.export(..., dynamo=True)`)、opset 20 で書き出します。ONNX Runtime 1.20 以降で動きます。`export_onnx_model` は、1 step を書けないモデルを `ValueError` で断ります。GPT-2、Llama、LFM2 以外の Transformer、attention の層を持たない LFM2(transformers が cache 付きで動かせず、書き出しの確認ができないため)、cross-attention 付きの GPT-2、両方向に attend するもの(`is_causal: false`)や窓の中だけに attend するもの(`sliding_window`、`full_attention` 以外を含む `layer_types`。LFM2 では `conv` も可)、入力の長さで周波数が変わる `rope_type` `'dynamic'` の rotary embedding です。こうしたモデルは `torch` backend で動かしてください。書き出しはファイルを書く前に、4 トークンの prompt とその後 1 トークンずつ 3 step を graph で動かし、モデル自身の forward の score と比べます。差が最大の score(1 未満なら 1)の 1e-3 倍を超えると `ValueError` になります。step が読まない Transformer の設定があっても、違う score を出す graph にはならず、書き出しが失敗します。モデルと同じ score を出す書き出しの差は、最大の score の 2e-6 倍以下でした。この確認は、Apple M1 Max で下の 4 層のモデルを書き出す 4.5 秒のうち 0.07 秒でした。
- `onnx/export_config.json`: graph の入出力の形式(2)、opset、torch・onnx・onnxscript・onnxruntime の版、入力と出力の名前、書き出し元の `model.safetensors` の SHA-256。

attention の bias は、行ごとに、attend してよい位置で 0、いけない位置で負の無限大を持ちます。cache の buffer に対するもの `(batch, buffer の長さ)` と、新しいトークンどうしのもの `(batch, 新しいトークン数, 新しいトークン数)` の 2 つです。そのため、batch の行ごとに履歴の長さが違ってもかまいません。`OnnxBackend.logits(input_ids, position_ids, attention_mask)` は新しいトークンの `attention_mask`(トークンが 1、padding が 0)を受け取ります。padding の位置もその行の cache に場所を取りますが、その行の後の位置はそこへ attend しません。短い畳み込みを持つモデル(LFM2)は、畳み込みが行のすべての位置を読むため、padding の位置を `ValueError` で断ります。そうした行は 1 行ずつ採点してください。`StaticLMGenerator` は行の長さがすべて同じなので、これを渡しません。

1 回の呼び出しで複数のトークンを扱う(下書きの検証や、mask した block の復元)には、`export_onnx_model('path/to/model', scores='chosen')` で書き出します。このグラフは `new_bias` の後に入力 `score_positions` `(batch, K)`(採点する新しいトークンの番号)を 1 つ多く受け取り、`(batch, K, V)` のスコアを返します。LFM2 の短い畳み込みはそれぞれ、畳み込んだ入力をすべて `(batch, 幅, conv_L_cache - 1 + 新しいトークン数)` で返すので、backend は任意の新しいトークンの後の状態を残せます。これを動かすのは `OnnxBackend.score(input_ids, position_ids, positions=..., new_bias=..., commit=...)` です。`positions` は採点するトークン、`new_bias` は自分で作る `(batch, 新しいトークン数, 新しいトークン数)` の bias(既定は causal。新しいトークンは cache に残したトークンすべてに attend します)、`commit` は先頭から何個の新しいトークンを cache に残すかで、残りについては cache を元のままにします(`commit=0` なら何も変わりません)。残すトークンが残さないトークンへ attend する bias は `ValueError` で断ります。このグラフは既定のグラフに代わって `onnx/model.onnx` に書かれます。既定のグラフ(`scores='last'`)では、`score` は最後のトークンしか採点できず、短い畳み込みを持つモデルでは新しいトークンを全部残すか何も残さないかしか選べません。それ以外は `ValueError` です。`logits`、`StaticLMGenerator`、`staticlm serve`(`--continuous_batching` の有無を問わず)はどちらのグラフでも動き、`export_dynamic_quantized_onnx_model` はどちらも量子化します。既定のグラフは変わりません。ノードと重みは `scores` を加える前の `export_onnx_model` が書いたものと同じです。

形式 1 と比べると、AMD EPYC 7313P の 4 CPU で(両者を交互に 3 回ずつ、中央値)、このページの表の学習済み 4 層 GPT-2 では、context 448〜510 トークンの decode step が 13〜24% 短くなりました。context 1〜64 トークンでの変化は -8%〜+6% で、回ごとのばらつきの範囲内でした。16 トークンの prompt から 256 トークンを生成したときの新しいトークン 1 つあたりの時間は、int8 の出力層で 1 スレッド 0.879 → 0.803 ms、4 スレッド 0.656 → 0.531 ms、float32 で 1.761 → 1.642 ms と 1.101 → 0.987 ms でした。6 層では int8 で 1.283 → 1.173 ms と 1.043 → 0.870 ms、float32 で 2.104 → 2.065 ms と 1.461 → 1.313 ms です。greedy のトークンは、float32 でも int8 でも両方の形式で同じでした。

`export_onnx_model('user/model', push_to_hub=True, create_pr=True)` は Hugging Face Hub のモデルを書き出し、そのリポジトリに `onnx/` を upload します。`create_pr` を付けると pull request になります。

`StaticLMGenerator.from_pretrained(..., backend='onnx')` は、sentence-transformers と同じく、ONNX のファイルをモデルの root、次に `onnx/` の下で探します。`model.onnx` が無ければメモリ上で書き出して warning を出し、次に読むときに書き出し直さないよう `export_onnx_model` で保存するよう案内します。それ以外の `file_name`(量子化したファイルなど)が見つからないときは、float のモデルを代わりに書き出さず、`FileNotFoundError` を出します。重みが 2 GiB 以上のモデルは書き出せません(ONNX の external data が要り、書き出しはそれを書きません)。

次の ONNX のファイルは `ValueError` で断ります。メッセージは、書き出し直すか `model_kwargs={'export': True}` を渡すよう案内します。

- 横に `export_config.json` が無いもの、または config の graph の形式か opset が違うもの。形式を記録する前に書き出したファイルには形式が無く、断ります。その graph は step のたびに cache 全体を受け取り、新しい key と value を足した cache 全体を返していました。
- モデルの `model.safetensors` が書き出し元と違うもの。たとえば同じディレクトリに学習を続けて保存したときです。ローカルのディレクトリではファイルの SHA-256 を比べます。Hub では、Hub がそのファイルに記録している hash を、ダウンロードせずに比べます。Hub に届かないとき(offline や、インターネットに出られない計算ノード)は比べません(cache の 1 つの revision のファイルは 1 つの commit のものです)。
- 入力と出力が `export_onnx_model` の書くものと違うもの。

インターネットに出られない計算機では `HF_HUB_OFFLINE=1` を立ててください。立てないと、huggingface_hub が cache を読む前に Hub への最初の問い合わせを retry し、cache にあるモデルの読み込みが 1 回の計測で約 23 秒待たされました。

extra `onnx` は onnxruntime、onnx、onnxscript を入れます。2026-12-02 の時点で onnxruntime には Python 3.15 の wheel がありません。この backend には Python 3.12〜3.14 を使ってください。

## int8 への量子化

`model_kwargs={'quantize': 'output'}` で出力層の重みを、`'linear'` ですべての線形層の重みを int8 にしたモデルを動かします。量子化の方式は ONNX Runtime の動的量子化(`onnxruntime.quantization.quantize_dynamic`)です。重みは符号付き int8 で scale は行列ごとに 1 つ、活性は実行時に量子化されます。backend が動かすのは `onnx/model_qint8_<quantize>.onnx` で、このファイルは `export_dynamic_quantized_onnx_model` がモデルのディレクトリに書きます(ディレクトリに `onnx/model.onnx` が無ければ先に書き出します)。

```python
from staticlm import StaticLMGenerator, export_dynamic_quantized_onnx_model

export_dynamic_quantized_onnx_model('path/to/model')  # onnx/model_qint8_output.onnx を書く
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'quantize': 'output'})
```

ファイルが無いとき、backend は一時ディレクトリで同じ方式でモデルを量子化し(`onnx/model.onnx` も無ければ先に書き出します)、ファイルを保存する `export_dynamic_quantized_onnx_model` の呼び出しを warning で示します。量子化したファイルも書き出したファイルも、モデルのディレクトリや Hub のキャッシュには書きません。`export=True` では、ファイルがあっても書き出しと量子化をやり直します。`quantize` と `model.onnx` 以外の `file_name` を一緒に渡すと `ValueError` です。別の方式で量子化したファイルなど、自分で用意した ONNX のファイルは `file_name` だけで指定してください。

`export_dynamic_quantized_onnx_model` の `layers` と `quantize` で、量子化する行列を選びます。

- `'output'`(既定): 出力層の行列だけ。積の後に層を挟まずに scores になる行列で、1 つ(`static_small` では 2 つ)です。`onnx/model_qint8_output.onnx` を書きます。
- `'linear'`: すべての線形層。入力の射影、Transformer の層、出力層です。`onnx/model_qint8_linear.onnx` を書きます。

どちらでも埋め込みの表は float32 のままです。下と同じ計測で表だけを量子化しても、step は変わりませんでした(`learned`、1 スレッドで 1.73 ms に対して 1.70 ms)。`push_to_hub=True` と `create_pr=True` は `export_onnx_model` と同じく upload します。リポジトリに `onnx/model.onnx` と `onnx/export_config.json` が無ければ、それらも一緒に upload します。

量子化したモデルは、loss がほとんど変わらなくても、PyTorch と同じ greedy のトークン列を出しません。計測は x86 の CPU 1 台(AMD EPYC 7313P、process を 4 コアに固定、load average 8〜12)、onnxruntime 1.32.0、上の方式で、学習済みの重み(FineWeb を 1 周、入力 `static_small`、幅 256 の GPT-2 の層 4 つ)を使いました。dev の交差エントロピーは 512 トークンの block 100 個(採点したトークン 51,100 個)を 20 block ずつの batch で測り、同じトークンでの PyTorch の forward からの変化で示します。「同じ列」は、200 個の prompt(16 トークン、新しいトークン 64 個)のうち `generate` の greedy の列とちょうど一致した数です。step は decode 1 step の ms で、prompt 16 トークン、256 step、交互に回した 5 回の中央値です。`num_threads` は 1 と 4 に設定しました(process が使える CPU は 4 つだったので、4 はそこでの既定値でもあります)。

| 出力層 | ファイル | MB | dev の交差エントロピーの変化 | 200 個中の同じ列 | step、1 スレッド | step、4 スレッド |
|---|---|---|---|---|---|---|
| `learned` | `model.onnx` | 82.2 | 0.0000 | 200 | 1.73 | 0.88 |
| | `layers='output'` | 59.4 | +0.0043 | 64 | 0.71 | 0.45 |
| | `layers='linear'` | 49.8 | +0.0238 | 26 | 0.46 | 0.40 |
| `small_only`、学習する列 128 | `model.onnx` | 67.2 | 0.0000 | 200 | 1.00 | 0.57 |
| | `layers='output'` | 55.8 | +0.0095 | 49 | 0.61 | 0.43 |
| | `layers='linear'` | 46.0 | +0.0361 | 19 | 0.42 | 0.39 |
| `small_only`、学習する列 64 | `model.onnx` | 59.6 | 0.0000 | 200 | 0.72 | 0.46 |
| | `layers='output'` | 53.8 | +0.0055 | 62 | 0.58 | 0.43 |
| | `layers='linear'` | 44.1 | +0.0261 | 21 | 0.41 | 0.39 |
| `static`、potion-base-2M の行を長さ 1 にしたもの | `model.onnx` | 59.6 | 0.0000 | 200 | 0.71 | 0.46 |
| | `layers='output'` | 53.8 | +0.0005 | 172 | 0.56 | 0.42 |
| | `layers='linear'` | 44.1 | +0.0156 | 80 | 0.40 | 0.39 |

この表はすべて seed 0 の run です。表の中では、`'output'` は loss を 0.0005〜0.0095 上げ、1 スレッドの step を 1.2〜2.4 倍速くしました。ただし、この範囲は上限ではありません。seed か層の数だけを変えて同じ手順で学習した run をさらに 6 本、同じ方法(process を 1 つの L3 group のコアに固定)で測ると、次のようになりました。

- 出力層 `learned`: `'output'` は、測った 5 本すべて(4 層の seed 0・1・2、6 層、8 層)で loss を 0.004〜0.006 上げました。1 スレッドの step は、4 層で 1.68〜1.72 → 0.73〜0.75 ms、6 層で 2.13 → 1.26 ms、8 層で 2.58 → 1.78 ms でした。
- 学習する列が 64 の `small_only`: `'output'` は seed 0 では loss を 0.0055 上げただけでしたが、seed 1 と 2 では 0.058 と 0.045 上げました。step は 0.69〜0.74 → 0.59 ms でした。
- `'linear'` は、これらのモデルで loss を 0.016〜0.16 上げ、step は 0.40〜0.85 ms でした。6 層のモデルでは、+0.16 のほぼすべてが 1 つの attention block の 2 つの行列から来ていました。行列を 1 つずつ量子化すると(40 block で採点)、その 2 つは +0.041 と +0.071、ほかはどれも +0.005 以下で、その 2 つ以外のすべての線形層を量子化すると +0.017 でした。4 層と 8 層のモデルには、そのような行列はありませんでした。

そのため、量子化したファイルを使う前に、下の snippet で自分のモデルの loss を測ってください。`'linear'` はモデルによって損失が大きく変わるので必ず測ります。`'output'` は既定のままですが、上のモデルのうち 2 本では +0.045 と +0.058 だったので、これも測ってください。

量子化した graph の loss は、いくつの text を一緒に採点するかでも変わります。ONNX Runtime の動的量子化は、batch を含む入力全体の活性に 1 つの scale を使うので、ある行のスコアは隣の行に左右されます。上の loss はどれも 20 block ずつの batch で採点した値です。1 つの text の生成と同じく 1 block ずつ採点すると、同じ 10 本のモデルで次のようになりました(`staticlm eval --backend onnx --quantize ... --per_device_eval_batch_size 1` と 20 の比較、同じ 100 block、AMD EPYC 7313P、`num_threads` 4。float の graph はどちらの batch でも PyTorch と同じ値でした)。

| モデル | `'output'`、batch 1 | `'output'`、batch 20 | `'linear'`、batch 1 | `'linear'`、batch 20 |
|---|---|---|---|---|
| `learned`、4 層、seed 0 | +0.0028 | +0.0043 | +0.0773 | +0.0238 |
| `learned`、4 層、seed 1 | +0.0050 | +0.0061 | +0.0356 | +0.0391 |
| `learned`、4 層、seed 2 | +0.0042 | +0.0046 | +0.0141 | +0.0164 |
| `learned`、6 層 | +0.0029 | +0.0042 | +0.1657 | +0.1607 |
| `learned`、8 層 | +0.0051 | +0.0058 | +0.0156 | +0.0179 |
| `small_only`、学習する列 128 | +0.0084 | +0.0095 | +0.0333 | +0.0361 |
| `small_only`、学習する列 64、seed 0 | +0.0052 | +0.0055 | +0.0206 | +0.0261 |
| `small_only`、学習する列 64、seed 1 | +0.0548 | +0.0579 | +0.0849 | +0.0929 |
| `small_only`、学習する列 64、seed 2 | +0.0436 | +0.0451 | +0.0611 | +0.0633 |
| `static`、長さ 1 に揃えた potion-base-2M の行 | +0.0006 | +0.0005 | +0.0140 | +0.0156 |

`'output'` は、2 つの batch の差が最大でも 0.0031 で、出力層 `learned` の loss の増加は batch 1 で 0.003〜0.005 でした。`'linear'` は、10 本のうち 9 本では差が 0.008 以内でしたが、1 本では 1 block ずつのほうが 3 倍 loss が上がりました(+0.077 と +0.024)。実際に使う batch の大きさで測ってください。大きな損失は batch ではなくモデルのものです。学習する列が 64 の `small_only` の seed 1 と 2、6 層のモデルの `'linear'` は、1 block ずつでも同じだけ loss が上がりました。下の snippet は 1 block ずつ採点します。

これらは x86 の CPU と 1 つの量子化の方式での値です。古い x86(Intel Xeon E5-2620 v4、node 全体、process を 4 コアに固定)でも、試した seed 0 の 2 本は上と同じ loss と greedy の一致数で、1 スレッドの step は 4.40 → 2.07 ms(`learned`)と 2.08 → 1.43 ms(学習する列 64)でした。Apple M1 Max(Arm)でも、同じ学習済みの重みと指標で測りました。ただしスレッドは固定しておらず、machine にほかの負荷もあったので、step の時間は同じ回の中での比として読んでください。`'output'` は loss を 0.0043(`learned`)と 0.0055(`small_only`、学習する列 64)上げ、1 スレッドの step は 1.44 → 0.89 ms と 0.83 → 0.74 ms でした。`'linear'` は loss を 0.021 と 0.023 上げ、step は 0.65 ms と 0.47 ms でした。per-channel の量子化(列ごとに scale を持つもの)は、これらのモデルの 1 つで loss を 0.76 上げたので、選べるようにしていません。

手元の held-out のテキストを float のファイルと量子化したファイルで採点し、比べます。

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

# 学習に使っていない held-out のテキスト。512 トークンの block が 100 個以上あれば比較が安定します。
tokenizer = AutoTokenizer.from_pretrained('path/to/model')
ids = tokenizer(Path('held_out.txt').read_text(), add_special_tokens=False, return_tensors='np')['input_ids']
blocks = [ids[:, i : i + 512] for i in range(0, ids.shape[1] - 511, 512)]
export_dynamic_quantized_onnx_model('path/to/model', layers='linear')
for quantize in (None, 'output', 'linear'):
    print(quantize, cross_entropy('path/to/model', quantize, blocks))
```

量子化したファイルも `onnx/model.onnx` と同じく確かめます。横の `export_config.json` を共有し、さらに量子化元の重みの SHA-256 を自身の metadata に記録します。それが `export_config.json` の記録と違えば `ValueError` で断ります。学習を続けて `onnx/model.onnx` を書き出し直したときがそうです。そのときは量子化し直してください。量子化元の graph の形式も記録し、今の形式と違えば断ります。float の graph だけを書き出し直し、形式 1 の int8 ファイルが横に残ったときがそうです。

## onnx の backend の設定

`model_kwargs` で渡します。名前は、sentence-transformers にあるものはそれに合わせています。

| key | 既定 | 意味 |
|---|---|---|
| `file_name` | `model.onnx` | ONNX のファイル。root か `onnx/` の下。`onnx/other.onnx` のような path でも書ける |
| `quantize` | `None` | `'output'` か `'linear'`。`onnx/model_qint8_<quantize>.onnx` を動かし、無ければメモリ上で量子化する。ほかの `file_name` とは併用できない。[int8 への量子化](#int8-への量子化) を参照 |
| `provider` | `CPUExecutionProvider` | ONNX Runtime の execution provider |
| `provider_options` | `None` | `provider` の設定の dict。provider と一緒に ONNX Runtime に渡す |
| `session_options` | `None` | `onnxruntime.SessionOptions`。そのまま使い、ONNX Runtime のすべての設定をここで指定できる。`num_threads` とは併用できず、既定のスレッド数は適用されない |
| `export` | `False` | ONNX のファイルがあっても PyTorch の重みから書き出す。書き出したグラフを動かすので、ほかの `file_name` とは併用できない |
| `num_threads` | 4 と、プロセスが使える CPU の数の小さいほう | ONNX Runtime の `intra_op_num_threads`。`0` で ONNX Runtime の既定になる。[スレッド数](#スレッド数) を参照 |

```python
generator = StaticLMGenerator.from_pretrained('path/to/model', backend='onnx', model_kwargs={'num_threads': 2})
```

`torch` の backend では、`model_kwargs` は `StaticLMForCausalLM.from_pretrained` の引数(`dtype` など)です。

## スレッド数

`onnx` の backend は、既定では ONNX Runtime を 4 と、プロセスが使える CPU の数の小さいほうのスレッド数で動かします。使える CPU は、プラットフォームに CPU affinity があればそれ(Linux)、なければマシンの全 CPU です。`num_threads=0` で選べる ONNX Runtime 自身の既定は、マシンの物理コアごとにスレッドを 1 つ立て、それぞれをコアに固定します。Slurm のジョブ、CPU セットを指定したコンテナ、`taskset` の下のように、プロセスが CPU の一部しか使えないとき、この既定は遅く、ONNX Runtime は固定できなかったスレッドごとに `pthread_setaffinity_np failed` を出力します。スレッド数を明示すると、どのスレッドも固定しません。`session_options` を渡すと backend はスレッド数を設定しないので、options に `intra_op_num_threads` を設定してください。設定しなければ、セッションは ONNX Runtime 自身の既定になり、上の遅さが出ます。

学習済みの重み(float32)、batch 1、prompt 16 トークン、新しいトークン 256、5 回の中央値、onnxruntime 1.32.0、呼び出し側でのスレッド固定なしで測った decode の 1 step の時間(ms)です。AMD の行は 2 回の計測の範囲です。

| マシン | 出力層 | ONNX Runtime の既定 | 1 スレッド | 4 スレッド | 8 スレッド |
|---|---|---|---|---|---|
| AMD EPYC 7313P、論理 CPU 32 のうち 16 を使用可 | `learned` | 4.53〜7.65 | 1.72〜1.74 | 0.79〜0.90 | 0.78〜0.84 |
| 同上 | `small_only`、学習する列 64 | 1.12〜1.31 | 0.76〜0.77 | 0.56〜0.70 | 0.75〜0.78 |
| Intel Xeon E5-2620 v4、論理 CPU 16 をすべて使用可 | `learned` | 2.08 | 4.42 | 2.21 | 2.07 |
| 同上 | `small_only`、学習する列 64 | 1.57 | 2.01 | 1.28 | 1.24 |
| Apple M1 Max、論理 CPU 10 をすべて使用可 | `learned` | 0.96 | 1.41 | 1.02 | 1.09 |
| 同上 | `small_only`、学習する列 64 | 0.69 | 0.78 | 0.72 | 0.67 |

各計測で最速の設定と比べると、ONNX Runtime の既定は、CPU を制限した環境で 1.6〜9.7 倍、マシン全体を使える環境で 1.0〜1.3 倍の時間がかかりました。4 スレッドはどの環境でも 1.0〜1.2 倍、1 スレッドは最大 2.2 倍です。batch 1 では、スレッドを増やすほど速いとは限りません。decode の 1 step は小さな行列とベクトルの積がいくつかで、スレッドにはそれ自体の負担があります。最速のスレッド数はマシンとモデルで変わります。このページの最初の計測では、学習する列 64 の `small_only` と potion-base-2M を読む `static` は 2 スレッドが最速でした。`num_threads` を 1、2、4、8 と `0` にして、自分の環境で測ってください。

## コマンドラインで backend を測る

`staticlm eval --backend` は、生成と同じ方法でモデルを動かして held-out のブロックを採点し、decode の 1 step の時間を測ります。

```bash
staticlm eval --model_name_or_path outputs/causal_lm --output_file eval.json --validation_file dev.parquet \
    --backend onnx --num_threads 4 --quantize output --per_device_eval_batch_size 1 --max_eval_samples 100
```

モデルは `StaticLMGenerator.from_pretrained(..., backend=...)` で読み込みます。各ブロックは CPU 上で cache を使いながら 1 トークンずつ backend に入力します。`generate` と同じ入れ方ですが、生成したトークンの代わりにブロック自身の次のトークンを入れます。入力と cache はホスト上の numpy の配列のままなので、結果の `device` は `cpu` です。`--provider` に `CPUExecutionProvider` 以外を指定すると、step ごとにそれらをその device との間で往復させ、`decode_step_ms` にはその転送の時間も含まれます。`onnx` の設定は同じ名前の引数で指定できます(`num_threads`、`quantize`、`file_name`、`provider`、`export`)。`session_options` と `provider_options` はオブジェクトなので、Python からしか指定できません。`torch` に設定はありません。torch のスレッド数はプロセス全体の設定(`torch.set_num_threads`)で、引数にすると `evaluate` を呼んだ側のスレッド数まで変わってしまうためです。変えたいときは環境変数 `OMP_NUM_THREADS` を設定してください。設定は、`--backend` なしや別の backend と一緒に指定するとエラーです。ただし既定値と同じ値(`--export false` など)は受け付けます。`packing` と `evaluator_name_or_path` は測る対象を変えるので、`--backend` と一緒に指定するとエラーになります。`bf16` は CPU のときと同じく無視されます。結果には `backend`、指定した設定(`backend_settings`)、数値が依存するもの(`backend_batch_size` と、backend が実際に使ったスレッド数 `backend_num_threads`)が記録されます。スレッド数は、`torch` では `torch.get_num_threads()`、`onnx` ではセッションの `intra_op_num_threads` です。`onnx` の既定値はマシンで変わり、0 は ONNX Runtime 自身の既定を表します。指標は次の 2 つです。

- `ce`: 各ブロックの次トークンの cross-entropy の平均で、ブロックの最初のトークンは採点しません。`--backend` なしと同じ定義です。`--backend torch` で float32 のモデルなら、full forward の `ce` と浮動小数点の丸めの範囲で一致します。
- `decode_step_ms`: batch の 1 step の時間です。batch のブロックについて、最初を除く各 step での backend の 1 回の呼び出しにかかった実時間を平均します。context は 2〜`block_size - 1` トークンです。cache が空の最初の step は含めません。ブロック全体を teacher forcing で進めるので、512 トークンのブロックなら context は 511 トークンまで伸びます。上の表の step の時間は prompt 16 トークンと新しいトークン 256 で測ったもので、これとは比べられません。値は batch ごとに 1 つなので、平均と区間はブロックではなく batch についてのものです。ほかより小さい最後の batch は、それしか batch がない場合を除いて含めません。`--per_device_eval_batch_size 1` なら 1 テキストあたりの時間です。

int8 のグラフで増える損失は、同じブロックでの 2 回の実行の差で読みます。`--quantize output` の `ce` から、`--backend onnx` だけの `ce` を引きます。この差は batch の大きさで変わります。ONNX Runtime の動的量子化は、batch 全体の activation に 1 つの scale を使うためです。上の表の `learned` のモデルを Apple M1 Max で、512 トークンのブロック 100 個(上の計測と同じく `--add_special_tokens false`)で測ると、`--backend onnx` は full forward の `ce` と同じ 4.2028、`--quantize output` は `--per_device_eval_batch_size 1` で 4.2056(+0.0028)、20 で 4.2070(+0.0043)でした。20 は上の Apple M1 Max の計測の batch の大きさで、その値を再現しています。1 テキストを生成するときに当たるのは batch 1 です。step の時間はマシンの負荷で変わるので、続けて実行した結果どうしを比で読んでください。

## backend を足す

[extending.md](extending.md#生成の-backend-を足す) を見てください。
