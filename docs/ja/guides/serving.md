# HTTP での公開

`staticlm serve` は、因果言語モデルを 1 つ `StaticLMGenerator` で読み込み、OpenAI の completions API に HTTP で答えます。transformers のモデルに対する `transformers serve` と同じ役割です。FastAPI と Uvicorn が必要です。

```bash
pip install 'staticlm[serve] @ git+https://github.com/iamtatsuki05/staticlm.git'
```

学習したモデルで起動し、completion を 1 つ求める例です。ここでは出力層を int8 にした `onnx` の backend を使います([CPU での速い生成](generation.md) を参照)。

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

OpenAI の Python クライアントは、`base_url='http://localhost:8000/v1'` と任意の `api_key` で使えます。引数は `staticlm serve --help` が一覧にします。`staticlm train` と同じく設定ファイルでも渡せます(`staticlm schema serve` がその JSON Schema を出力します)。backend の引数は `staticlm eval --backend` と同じです。

## API

- `POST /v1/completions` は prompt の続きを生成します。リクエストとレスポンスは FastAPI が `/docs` に載せます。
- `GET /v1/models` は、起動時の `model_name_or_path` を id としてモデル 1 つを返します。リクエストの `model` を指定するなら、この id と一致させます(違えば 404)。
- `GET /health` は `{"status": "ok"}` を返します。

chat の endpoint はありません。対象は chat template を持たないベースの言語モデルだからです。streaming もありません。数百トークンの completion は 1 秒もかからずに返ります。

リクエストは、OpenAI の completions API の次の field と `top_k` を受け付けます。

| field | 既定値 | 意味 |
|---|---|---|
| `prompt` | 必須 | 文字列、または文字列のリスト。[CPU での速い生成](generation.md) と同じく、特殊トークンを付けずにトークン化します。トークン id は受け付けません。 |
| `max_tokens` | 16 | 追加するトークン数の上限。prompt のトークン数に `max_tokens` を足して 1 を引いた数が、モデルの `max_position_embeddings` に収まる必要があります。収まらなければ数値を添えて 400 を返します。 |
| `temperature` | なし | 0 は greedy、0.01〜2 は sampling です。0 と 0.01 の間の値は、greedy とみなさずに 400 を返します。 |
| `top_p`、`top_k` | なし | `StaticLMGenerator.generate` と同じ意味です。`temperature` なしで指定すると、checkpoint の temperature(generation config が指定しなければ 1)で sampling します。 |
| `seed` | なし | sampling の seed。同じリクエストを同じ seed で送れば同じ文が返ります。 |
| `n` | 1 | prompt ごとの completion の数。 |

`temperature`、`top_p`、`top_k` をどれも指定しなければ、`generate` と同じく checkpoint の generation config に従います。`do_sample` を指定していなければ greedy です。既定で temperature 1 の sampling をする OpenAI の API とはここが違います。

各 choice の `text` は、新しいトークンが decode した prompt に加える文字列です。特殊トークンを除くので、終了トークンも含みません。prompt を decode した文字列に `text` を続けると全体を decode した文字列になり、WordPiece の tokenizer でも空白や単語の断片のつながりが保たれます。`finish_reason` は、終了トークン(`generation_config.eos_token_id`)が出たら `stop`、`max_tokens` に達したら `length` です。モデルは各 prompt を、学習の各テキストの先頭にあったトークン(特殊トークン付きで学習した potion のモデルでは `[CLS]`)に続けて読みます。どのトークンかはモデルの `config.json` の記録に従います。記録がないモデルには `--add_start_token true` か `false` を指定してください([生成のガイド](generation.md#前処理と後処理を入れた文字列の生成)を参照)。`usage` は prompt のトークンをそのトークンも含めて prompt ごとに 1 回数え、新しいトークンは全 choice の分を終了トークンも含めて数えます。prompt のリストや 2 以上の `n` では、`choices[i * n + j]` が `i` 番目の prompt の `j` 番目の completion です。トークン数が同じ行は 1 つの batch として `generate` に渡します。

サーバが実装していない field は、無視せず、名前を挙げて 400 で拒否します。`stream`、`logprobs`、`stop`、`echo`、`suffix`、`best_of`、`logit_bias`、`presence_penalty`、`frequency_penalty`、`stream_options`、`user` と、OpenAI にない field です。ただし、何も変えない値(`null`、`false`、`0`、`best_of` の `1`、`logit_bias` の `{}`)なら受け付けます。すべての field を送るクライアントがあるからです。エラーは OpenAI と同じ形 `{"error": {"message": ..., "type": ...}}` です。

## 前処理と後処理

`--preprocess` と `--postprocess` には、サーバが tokenizer の前後で呼ぶ自分の関数を指定します。Python の `StaticLMTextGenerator` と同じ処理です([CPU での速い生成](generation.md#前処理と後処理を入れた文字列の生成)を参照)。`preprocess(prompt)` はリクエストの各 prompt に対してトークン化の前に、`postprocess(prompt, completion)` は各 choice の文字列に対して decode の後に、リクエストの prompt と一緒に呼ばれます。関数はモジュールに書きます。

```python
# my_processors.py
import re


def as_question(prompt: str) -> str:
    return f'question: {prompt} answer:'


def sentence_case(prompt: str, completion: str) -> str:
    text = re.sub(r'(^|[.!?]\s+)([a-z])', lambda match: match[1] + match[2].upper(), prompt + completion)
    return text[len(prompt) :]
```

そして、コマンドラインか設定ファイルで、それぞれを `module:function` の形で指定します。

```bash
export PYTHONPATH=.
staticlm serve outputs/lm_static --preprocess my_processors:as_question --postprocess my_processors:sentence_case
```

サーバは引数を読む時点で、モデルを読み込む前に、これらを import します。値が `module:function` の形でない(function はモジュール直下の名前で、モジュール内のクラスの属性は指定できません)、モジュールが見つからないか import の途中で失敗する、指定した名前が関数でない、のいずれかなら、その引数の名前を挙げたエラーで止まります。モジュールが見つからないときは、そのディレクトリを `PYTHONPATH` に入れてください(サーバは作業ディレクトリを自分では探しません)。関数は、既定の `max_running_requests` でも複数のスレッドから同時に呼ばれるので、そうした呼び方に耐える作りにしてください。

import したモジュールのコードは、サーバのプロセスでサーバと同じ権限で動くので、ほかのプログラムを起動するときと同じく、信頼できるコードだけを指定してください。リクエストから関数を指定したり変えたりはできません。`usage.prompt_tokens` が数えるのは、前処理した prompt のトークンと、その前に置くトークンです。関数が例外を出すか `str` 以外を返すと、そのリクエストは 500 になり、原因はサーバのログに出ます。指定しなければ(既定)、トークン化と返す文字列は上で説明したとおりです。

ライブラリには、大文字を戻す後処理 `staticlm.truecasing:restore_case` が 1 つ付いています(費用と戻せるものは[大文字を戻す](generation.md#大文字を戻す)を参照)。サーバは引数を読むときにこれを import し、その時点で、言語モデルより先に、最初のリクエストが来る前にモデル(約 0.9 秒、520 MB)を読み込みます。`truecase` の extra がなければ、`postprocess` の名前と入れるべきパッケージを示すエラーで起動が止まります。

```bash
staticlm serve outputs/lm_static --postprocess staticlm.truecasing:restore_case
```

## 同時のリクエスト

読み込んだモデル 1 つがすべてのリクエストに答えます。`continuous_batching`(後述)を使わない場合、同時に動かすリクエストは最大 `max_running_requests` 個(既定 1)で、それぞれが自分のスレッドで共有の重みを読み、キャッシュだけを自分で持つ形です。それを超えるリクエストは到着順に待ちます。動いているものと待っているものを合わせて `max_concurrent_requests` 個(既定 512。text-embeddings-inference の名前と既定値)を超えると、503 を返します。1 つのリクエストが求められる completion は、prompt の数と `n` の積で最大 `max_client_batch_size` 個(既定 32)で、超えれば 400 です。

`onnx` の backend のスレッド数は `num_threads` で、既定は 4 とプロセスが使える CPU 数の小さい方です。意味のある設定は 2 つです。

- 利用者が 1 人ずつ: 既定のままにします。各リクエストがすべてのスレッドを使い、遅延が最も小さくなります。
- 利用者が多い: `--num_threads 1 --max_running_requests <コア数>` にして、動いているリクエストごとに 1 スレッドを割り当てます。1 つのリクエストは遅くなりますが、CPU 全体でこなす量が増えます。

Intel Xeon Gold 6226R(4 コア、論理 CPU 8)で `StaticLMGenerator` だけを測った結果です。条件は、学習済みのモデル(幅 256 の GPT-2 の 4 層、出力層は int8)、greedy、生成ごとに新しいトークン 256 で、値は全生成を合わせた 1 秒あたりのトークン数です。

| | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 つずつ生成、4 スレッド | 857 | | | | |
| 1 つずつ生成、1 スレッド | 543 | | | | |
| 同時に生成。それぞれ自分のスレッドとキャッシュを持ち、1 スレッドの session 1 つを共有 | | 938 | 1,533 | 2,232 | 2,314 |

8 個の生成を 1 スレッドの session 1 つで並べて動かすと、4 スレッドで 1 つずつ生成するときの 2.6 倍のトークン数を 1 秒あたりに出しました。サーバそのものを Apple M1 Max(性能コア 8、効率コア 2)で測った結果が次の表です。条件は、同じ種類のモデル、`--backend onnx --quantize output`、greedy、リクエストごとに新しいトークン 64、クライアントごとに 32 リクエストを順に送るもので、値は全クライアントを合わせた 1 秒あたりのリクエスト数とトークン数です。

| クライアント数 | 既定(4 スレッド、同時実行 1) | `--num_threads 1 --max_running_requests 8` |
|---|---|---|
| 1 | 2.9 リクエスト/秒、188 トークン/秒 | 7.6 リクエスト/秒、485 トークン/秒 |
| 4 | 3.8 リクエスト/秒、245 トークン/秒 | 17.6 リクエスト/秒、1,126 トークン/秒 |
| 16 | 4.2 リクエスト/秒、268 トークン/秒 | 26.5 リクエスト/秒、1,698 トークン/秒 |

計測中はほかの作業でマシンの load average が 150〜270 あり、4 スレッドはそれと競合して、クライアント 1 つでも 1 スレッドより遅くなりました。空いたマシンでは、上の Xeon と同じく、クライアント 1 つの遅延は既定の設定が最も小さくなります。モデルのディレクトリに `onnx/model_qint8_output.onnx` を保存した状態で、コマンドの開始から `/health` が答えるまでは 8.3 秒と 12.7 秒でした。

ONNX Runtime は 1 つの session を複数のスレッドから同時に動かせます。各スレッドは自分の key と value を持つので、同時のリクエストも 1 つだけのリクエストと同じトークン列を受け取ります。`torch` の backend も同じ仕組みで、共有のモジュールの forward を inference mode で動かします。そのスレッド数は `num_threads` ではなく PyTorch のもの(`torch.set_num_threads`、`OMP_NUM_THREADS`)なので、2 つ以上のリクエストを同時に動かすなら 1 にします。

### Continuous batching

`--backend onnx --continuous_batching` にすると、リクエストごとのスレッドの代わりに 1 つのスレッドが、動いているすべてのリクエストの行を 1 つの batch にまとめ、1 step に 1 トークンずつ decode します。リクエストの prompt は、同じスレッドで step と step の間にそれだけで計算します。そのため長い prompt は、動いている行の次の step を遅らせます。その後、行は batch に加わり、終わった行から抜けます。短いリクエストが長いリクエストの終わりを待つことはありません。同時に動かす行は最大 `max_batch_size` 個(既定 32。`max_client_batch_size` 以上)で、入りきらないリクエストは到着順に待ちます。何も動いていないとき、最初のリクエストはほかのリクエストと一緒に始めるために最大 `max_batch_wait_ms` ミリ秒(既定 0)待ちます。`max_running_requests` は使わないので 1 のままにします。`torch` の backend と、`--continuous_batching` なしでの `max_batch_size`・`max_batch_wait_ms` の指定はエラーです。長いリクエストが抜けるとキャッシュの領域は縮むので、長い prompt が 1 つ来ても、以後の step がずっと広くなることはありません。

各行は自分の履歴だけを、自分の位置で参照します。そのため float の graph では、score は単独のときと丸め誤差の分しか違わず、候補の score がそこまで近くない限り、同じトークンを受け取ります。テストでは、prompt の長さ・`n`・seed つきの sampling の設定が異なるリクエストを同時に送り、すべての行が入る場合と行が待つ場合の両方で、batch にしない engine とすべての choice を比べています。`--quantize` では ONNX Runtime が batch 全体の活性値に 1 つの scale を使うので、リクエストの score は、まれにトークンも、同じ batch のほかのリクエストに左右されます。

計測の条件: Apple M1 Max(10 CPU)。HTTP を通さず engine を直接動かしました。モデルは `lfm2` の本体(4 層、幅 256)、入力 `static_small`、29,528 トークンの learned 出力の形で、重みは乱数です(1 step の時間は形で決まります)。float の graph、prompt 16 トークン、新しいトークン 32 個、greedy、1 回の run は 96 リクエスト(1 行目は 1 つずつ 12 リクエスト)、到着はポアソン過程、`max_batch_size` は 32 です。2 回、engine を順に回しました(ほかの作業で load average は 7〜100)。

| 1 秒あたりの到着 | 既定(4 スレッド、同時 1 リクエスト) | `--num_threads 1 --max_running_requests 4` | `--continuous_batching`(4 スレッド) |
|---|---|---|---|
| 1 つずつ | 796 / 1,061 トークン/秒, 40 / 30 ms | 684 / 706, 46 / 45 ms | 978 / 1,050, 32 / 30 ms |
| 8 | 229 / 258, 33 / 32 ms | 229 / 258, 48 / 46 ms | 228 / 257, 35 / 34 ms |
| 32 | 955 / 1,045, 85 / 137 ms | 958 / 1,065, 55 / 54 ms | 961 / 1,065, 37 / 38 ms |
| 128 | 1,036 / 947, 1,030 / 1,161 ms | 1,982 / 1,851, 350 / 408 ms | 3,591 / 3,164, 102 / 155 ms |
| 512 | 1,025 / 1,076, 1,359 / 1,314 ms | 1,900 / 1,996, 704 / 665 ms | 4,522 / 4,603, 322 / 345 ms |

各セルは、run 全体での 1 秒あたりの新しいトークン数と、リクエストの遅延の中央値です(2 回分)。8 と 32 では、どの engine も到着に追いつき、32 では遅延の中央値が batching で最も小さくなりました。512 では、batching は既定の 4.3 倍、リクエストごとに 1 スレッドの設定の 2.3 倍のトークン数を出し、遅延の中央値はそれらの 0.24〜0.52 倍でした。単独のリクエストは batching でも遅くなりませんでした(`max_batch_wait_ms` 0)。`--quantize output`(同じ条件)では、512 で batching が 4,738 / 5,847 トークン/秒、既定が 1,257 / 1,583、リクエストごとに 1 スレッドが 2,739 / 3,081 で、単独のリクエストは 20 ms と 21 ms でした。

## 運用

サーバには認証も TLS もなく、既定では `127.0.0.1` で待ち受けます。ほかのマシンに公開するなら、この 2 つを加える reverse proxy(nginx、Caddy、クラウドの load balancer など)を前に置き、`--host` には proxy からしか届かないアドレスを指定します。loopback のアドレスで待ち受けるとき、サーバは `Host` ヘッダが `localhost` か、`127.0.0.1` や `[::1]` のような loopback のアドレス(port は任意)のリクエストにだけ答えるので、Web ページが DNS rebinding で届くことはありません。ほかのアドレスでは、利用者が意図して公開したものとみなし、`Host` を検査しません。`0.0.0.0` もこれに当たります。コンテナの port をホストの loopback だけに公開した場合も同じで、同じマシンの Web ページが DNS rebinding でサーバに届くので、proxy で `Host` を検査してください。`Content-Type` が `application/json` でない `POST` には 415 を返します。Web ページは、そういう body なら確認なしで別のサイトに送れますが、JSON の body は preflight のリクエストの後でしか送れず、サーバは preflight に答えないためです。

それでも、認証のないクライアントはサーバに仕事をさせられます。リクエストの body が `payload_limit` バイト(既定 2,000,000。text-embeddings-inference の名前と既定値)を超えると、解析する前に 413 を返します。`Content-Length` があればそれで判定し、なければ上限を超えて届いた時点で読むのをやめます。これで、1 つのリクエストがトークン化に使わせる時間とメモリが抑えられます。既定値のままだと、その大きさのリクエスト 1 つが、モデルに対して長すぎると断られるまでに数秒と数百 MB を使うことがあります。`payload_limit` は、使う prompt に必要な大きさまで下げてください。1 つのリクエストが使う CPU は、prompt の数と `n` と `max_tokens` の積に比例し、`max_client_batch_size` とモデルの位置数がこれを抑えます。メモリに保持するリクエストの数は `max_concurrent_requests` が抑えます。クライアントが切断しても、リクエストは最後まで実行されます。
