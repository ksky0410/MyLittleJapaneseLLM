# 実験119：未使用FineWeb2日本語shard 5・6による追加事前学習

## 実施前の計画

### 目的

Exp114ではFineWeb2のshard 3・4から約20M tokensを50Mモデルへ追加事前学習し、FineWeb validation lossは2.796272から2.777802へ改善した。しかし、FineWeb文書だけを続けて学習すると会話・医療の形式を忘れ、raw checkpointは自然な会話モデルとして使えなかった。Exp117・118のSFT比較でも、会話データ比率や長文samplingだけでは一般会話の自然さが安定して改善しなかった。

今回はExp114 raw bestを初期値に戻し、同じFineWeb2 Edu Japaneseの未使用shard 5・6から新たに約20M tokensを追加する。まず一般日本語の語彙・文体・知識側の基盤を増やし、その後にExp117で検証した会話SFTを再適用する二段階構成を用意する。raw checkpoint単体を会話モデルとして採用せず、SFT後の自然さを最終判定とする。

### 仮説

新しいFineWeb2文書を約20M tokens追加すれば、未使用FineWeb validation lossがExp114 rawの2.777802を下回り、自然な日本語の文脈・語彙・文章の続き方が改善する可能性がある。ただし、FineWebだけの追加事前学習は会話marker・EOS・医療QA形式を壊す可能性が高い。したがってraw評価では会話の改善を期待せず、後続SFTで一般会話と医療回答を戻せるかを確認する。

Exp114から同じ20M規模をもう一度追加することで、50Mモデルに対して累積FineWeb追加量を約40M tokensまで増やす。改善が飽和する場合は、今後はFineWebだけを増やすのではなく、一般文書・会話・医療を混ぜた継続事前学習へ切り替える。

### データ取得と前処理

Hugging Faceの`hotchpotch/fineweb-2-edu-japanese`、dataset commit `180ca004c6a89b590daaad86cb062a07a5353c69`、subset `small_tokens_cleaned`を固定する。次のURLからshard 5・6をRunpodへ取得する。

```text
https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese/resolve/180ca004c6a89b590daaad86cb062a07a5353c69/small_tokens_cleaned/train-00005-of-00283.parquet?download=true
https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese/resolve/180ca004c6a89b590daaad86cb062a07a5353c69/small_tokens_cleaned/train-00006-of-00283.parquet?download=true
```

各shardの先頭20,000行を除外し、現在のTokenizerで各10M tokensを上限として本文を抽出する。本文完全一致を除外してから、seed 11901でshard 5・6を同じ重みで混ぜ、合計約20M tokensを作る。既存のshard 1〜4、Wikipedia、会話、医療コーパスは新しいtrain列へ混ぜない。元parquetと`medilink_analysis`の原本は変更せず、URL、サイズ、SHA-256、抽出条件、混合条件、Token列のSHA-256を記録する。

### モデルと学習条件

- 初期checkpoint：Exp114 raw best、step 10,000、重みSHA-256 `4f6f9f4ddad1f717dbf170de8b1d5e704e1ef3975c1b4ab4e5e905abc5c3eca6`
- モデル：50,207,616 parameters、12 layers、dimension 576、9 heads、context 256、RoPE、LayerNorm、SwiGLU、vocab 4096
- 学習：batch size 8、10,000 step、約20.48M提示tokens、AdamW、learning rate 5e-6から5e-7、warmup 500、weight decay 0.1、seed 119
- validation：`artifacts/tokens/fineweb2-edu-japanese-v1-test.bin`、20 evaluation batches
- Tokenizer：`artifacts/tokenizer/mixed-ja-80-10-10-v2-unigram.model`、SHA-256 `5bde054fb91da54cbf56673a6d25b630399d95ec331049e5fa2af1a8d60731e4`
- 設定：`configs/issue1-50m-pretrain-fineweb-new-shards56-runpod-10k.toml`

設定ファイルのSHA-256は`22b9d5d47cfdb3c1f847ff7e2f84550ebf17c4a234215ed6bf5e92bb6d5f0cbd`である。

### 設定変更：容量不足からの再開

再開設定`configs/issue1-50m-pretrain-fineweb-new-shards56-runpod-10k-retry-from4500.toml`のSHA-256は`52ee12ad3741ae91f6d0567bc35f8404c5a397db756123dbdcc4eea321f29bf7`である。

初回実験のmetadata、metrics、samples、学習ログをローカルへ回収してGitHubへ保存した後、初回出力ディレクトリに残っていた周期checkpoint `step_001000.pt`〜`step_004000.pt`と、保存に失敗したpartial `step_005000.pt`を容量整理のため削除した。best.ptは削除せず、削除前後のSHA-256 `1b7bf1ea31b8b50b17db5d7a667c1f51727de3f0e8e68ae2e94fecba96d94e81`が一致することを確認した。Runpodの空き容量は2.1M bytesから884M bytesへ回復した。周期metadataと生成文は残しており、削除した重みは初回実験のbestではない。

再開用ディレクトリへ初回best step 4,500の重みだけを読み込み、`--start-step 4500`で学習を再開した。optimizer状態は初期化されるため、初回のstep 5,000と完全には同じ経路にならない。再開step 5,000のvalidation lossは2.768997、learning rateは2.937e-6、経過時間は32.59秒だった。checkpoint intervalは5,000へ変更しており、周期checkpointの過剰保存を避ける。

再開step 5,500のvalidation lossは2.768434、step 6,000は2.767739だった。step 6,000時点で再開直後から0.001258改善し、Exp114 raw bestの2.777802からは0.010063改善している。step 6,000のlearning rateは2.198e-6、再開後経過時間は97.72秒だった。空き容量は501M bytesで、checkpoint保存は正常に続いている。NaN、OOM、shape errorは発生していない。

再開step 6,500のvalidation lossは2.767056、step 7,000は2.766685だった。step 7,000時点でExp114 raw bestから0.011117改善し、learning rateは1.520e-6、再開後経過時間は160.79秒だった。checkpoint保存は正常で、NaN、OOM、shape errorは発生していない。

step 5,000のvalidation loss計算は2.768849まで完了し、生成文とmetricsも保存された。しかし、周期checkpoint `step_005000.pt`を書き込む際に`PytorchStreamWriter failed writing file`が発生した。Runpodの20GB overlay diskが過去実験のcheckpointで満杯になっており、step 5,000のpartial fileは116M bytes、SHA-256 `8f169a3cbccb5026093766b9165ae512cc52214161ccdd86c9ac315833b5f1fb`である。summaryは未作成で、学習プロセスは停止した。best checkpointはstep 4,500、SHA-256 `1b7bf1ea31b8b50b17db5d7a667c1f51727de3f0e8e68ae2e94fecba96d94e81`として正常に残っている。

### 2026-09-07：再開処理の中断とPod消失

容量整理後、再開用ディレクトリへbest checkpointをコピーし、`--start-step 4500`で再実行した。再開側ではstep 5,000のvalidation loss 2.768997、step 5,500は2.768434、step 6,000は2.767739、step 6,500は2.767056、step 7,000は2.766685、step 7,500は2.766239、step 8,000は2.765992、step 8,500は2.765720まで確認できた。再開側のperiodic checkpointは容量を考慮してstep 5,000間隔とし、best.ptとmetrics、500 stepごとの生成サンプルを保存していた。

step 8,500の記録直後、SSH接続が拒否されるようになった。`runpodctl pod list --all`と`runpodctl pod get j9c46julmtbcb4`を確認した結果、対象Pod `j9c46julmtbcb4`は一覧から消えており、Runpod APIでも`not_found`となった。したがって、単なるSSHの一時切断ではなくPod自体が終了または削除されたと判断した。再開側のcheckpoint本体をPodから回収する前にPodが消えたため、step 8,500までの再開側重みは失われた。一方、初回側のstep 4,500 bestのメタデータ、metrics、step 0〜4,500の生成サンプル、学習ログはローカルへ回収済みであり、初回側の失敗と再開側の進捗数値はGit管理下に残っている。再開側の重みが回収できなかったことは成功扱いにせず、原因は「Pod消失のため不明」と記録する。

次の実行では、Podのローカルoverlayだけに唯一のcheckpointを置かない。開始前に初期checkpointをPodへ転送した後、学習開始前のSHA-256を確認し、周期checkpointを保存するたびにローカルへ回収する。さらに、checkpoint保存をstep 5,000間隔にする場合でも、step 500ごとのmetadataと生成サンプル、学習ログを先に回収する。再作成したPodでExp119をそのまま再現できない場合は、ローカルに残る同じ50M構造のcheckpointを初期値とする復旧実験を新しい実験番号で分離し、Exp119の結果と混同しない。

失敗した初回出力のmetadata、metrics、生成サンプル、ログはそのまま保存し、partial checkpointの存在と失敗理由を消さない。ローカルへ回収した後、初回出力ディレクトリの周期`.pt`だけを容量整理のために削除し、best.json、各step metadata、metrics、生成文、ログは残す。再開用設定は`configs/issue1-50m-pretrain-fineweb-new-shards56-runpod-10k-retry-from4500.toml`とし、checkpoint intervalを5,000へ広げ、best step4,500から`--start-step 4500`でstep10,000まで続ける。再開設定のSHA-256と実際の空き容量を、開始前に追記する。

### 成功・失敗の判定

新しい2 shardから約20M tokensを再現可能に抽出し、入力・本文・混合・Token列のmanifestを保存する。学習はNaN、OOM、shape errorなく10,000 stepを完走し、500 stepごとのvalidation lossと固定prompt生成を残す。FineWeb validation lossがExp114 rawの2.777802を下回ることを知識側の第一目標とする。ただし、raw lossの改善だけで自然な日本語の達成とは判定しない。後続SFTの初期値として有用かどうかを、会話・医療評価と生成本文で確認する。

### 実行コマンド

```bash
cd /workspace/exp100
PYTHONUNBUFFERED=1 PYTHONPATH=scripts uv run python scripts/train_torch.py \
  --config configs/issue1-50m-pretrain-fineweb-new-shards56-runpod-10k.toml \
  --initial-checkpoint artifacts/checkpoints/issue1-50m-pretrain-fineweb-new-shards34-runpod-10k/best.pt \
  --device cuda
```

## データ準備中の記録

データ取得、抽出、混合、Token化の各段階で、失敗した試行も含めて入力サイズ、hash、コマンド、生成物を追記する。完了後にRunpod上で入力hashを再確認してから学習を開始する。

## データ準備の結果

2026-09-07、shard 5・6のparquetをRunpodへ取得した。shard 5は269,589,405 bytes、入力SHA-256 `239a4cee8b8e87644d7e8376e3dd616281810bffc97047fae307bb7cda4b6411`、shard 6は268,992,270 bytes、入力SHA-256 `5b1f7206117b5c9e4d50498e3788b0943991c6468cc64560728d6c43c9f034f1`だった。HTTP 200で取得でき、途中停止や再試行による破損は確認されなかった。

先頭20,000行を除外して現在のTokenizerで抽出した結果、shard 5は19,585文書、9,999,758 tokens、本文SHA-256 `03808507303850d4626a6ac3a4e0d9db6a8587989f2fb001d3398032ab5bb444`、shard 6は19,552文書、9,999,909 tokens、本文SHA-256 `3ec0be4c354c3ef9a8823f888a5729e3421cbbca8759767e9e7334ee4870f916`となった。空行はなく、各shard内の本文完全一致重複は0件だった。

seed 11901、shard 5・6のweight 1:1、target 20,000,000 tokensで決定的に混合した。混合本文は39,137単位、19,999,667 tokens、本文SHA-256 `817deeccf8119ad999f900afac907a23039bd21ed35a81e0d83e94e7a8f96915`、mix manifest SHA-256 `6d9ff50f07e7c174a02c6794458503fde2a07d36224cb56e26bfe5884c57891d`となった。実測token比率はshard 5が49.9996%、shard 6が50.0004%である。Token化後のbinaryは19,999,667 tokens、SHA-256 `fd0917a05519c64e9f24b2c86d924ab4260da0342b2c2e558783357812eee741`、metadata SHA-256 `88673d9e0eb33171a846fb96c2919875b8f3a82abaf182422c41c457a929e99b`となった。

学習開始前のRunpod照合では、設定SHA-256 `22b9d5d47cfdb3c1f847ff7e2f84550ebf17c4a234215ed6bf5e92bb6d5f0cbd`、初期checkpoint SHA-256 `4f6f9f4ddad1f717dbf170de8b1d5e704e1ef3975c1b4ab4e5e905abc5c3eca6`、Tokenizer SHA-256 `5bde054fb91da54cbf56673a6d25b630399d95ec331049e5fa2af1a8d60731e4`が計画値と一致した。抽出・混合・Token化のログは`experiments/results/exp119/`へ保存した。

## 学習中の記録

### 2026-09-07：step 1〜1,000

Exp114 raw bestからRunpod A40上で追加事前学習を開始した。step 1のFineWeb validation lossは2.777793、step 500は2.777494、step 1,000は2.777021だった。step 1,000時点で初期値から0.000771改善し、learning rateは4.969e-6、経過時間は67.14秒である。初期checkpointを読み込んだ直後のlossはExp114 bestの2.777802とほぼ一致しており、NaN、OOM、shape errorは発生していない。

### 2026-09-07：step 1,500〜2,000

step 1,500のFineWeb validation lossは2.775514、step 2,000は2.774617だった。step 2,000時点で初期値から0.003175改善し、learning rateは4.729e-6、経過時間は134.28秒である。改善幅はExp114の初期段階より小さいが、validation lossは継続して低下している。NaN、OOM、shape errorは発生していない。

### 2026-09-07：step 2,500〜3,500

step 2,500のFineWeb validation lossは2.773718、step 3,000は2.772658、step 3,500は2.771256だった。step 3,500時点で初期値から0.006537改善し、learning rateは3.981e-6、経過時間は235.94秒である。改善は緩やかだが、学習率が十分に高い段階で安定した低下が続いている。NaN、OOM、shape errorは発生していない。

### 2026-09-07：step 4,000〜5,000

step 4,000のFineWeb validation lossは2.770698、step 4,500は2.769839、step 5,000は2.768849だった。step 5,000時点で初期値から0.008944、Exp114 raw bestの2.777802から0.008953改善している。step 5,000のlearning rateは2.937e-6、経過時間は335.99秒だった。学習は安定しており、NaN、OOM、shape errorは発生していない。

学習開始後は少なくとも1,000 step以内ごとにvalidation loss、perplexity、learning rate、経過時間、GPUメモリ、固定prompt生成、警告、設定変更を追記する。崩れた生成も含め、すべてのsample TXTをGitHubへ保存する。
