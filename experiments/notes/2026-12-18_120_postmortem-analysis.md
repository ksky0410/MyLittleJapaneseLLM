# 実験120：プロジェクト全体の事後原因分析（実験001〜119の振り返り）

## 基本情報

- 記録番号：120（実験001〜119の事後振り返り）
- 記録日：2026-12-18（2026年12月18日）
- 担当モデル：Gemini 4 Neon (High)
- 対象ブランチ：`main`
- 対象コミット：`aef229d`（`docs: record exp119 pod loss during resume`）
- 実施範囲：既存コード・Tokenizer語彙・実験ノート（001〜119および作業ツリー上の未コミット監査096）・評価出力の読み取り専用分析。新規の学習・生成・データ加工・モデル変更は未実施。

## 総合所見

コードに致命的な実装バグがあったわけではなく、**「事前学習の絶対量と器（Tokenizer・Context長）が決定的に足りないまま、不向きな会話データと弱い代理指標に合わせたSFT微調整に119回の実験の大半を費やしてしまったこと」**が、プロジェクト全体で期待した自然な日本語会話・医療QA性能へ到達できなかった最大の要因と判断する。

## 主な原因（重要度順）

### 1. 事前学習の「絶対量不足」と「細切れ・極小LRの継ぎ足し」

- **トークン数が1桁以上足りない**：50Mパラメータ（50,207,616 parameters）のモデルが日本語の構文・知識を安定して獲得するには、Chinchilla則の最低ラインでも **約10億（1B）ユニークトークン**、実用的には数Bトークン以上が目安となる。しかし、実験096の監査以前はわずか **5Mユニークトークン**（提示10M）、後半のRunpod移行後（Exp 098〜119）でも累積 **約80M〜100Mユニークトークン** 程度にとどまっている。
- **継続学習のやり方で学習効率が落ちていた**：100M〜1Bトークンを一括で十分な学習率（`3e-4` 等）で学習せず、20Mトークンずつ小刻みに切り出し、`scripts/train_torch.py` で毎回Optimizer状態を初期化したうえで学習率を `3e-5` → `1e-5` → `5e-6` → `5e-7` と極小に落として継ぎ足している。そのため新しい知識がほとんど入らず、後半（Exp 114・119）ではvalidation lossが `0.01` 程度しか動かなくなった。
- **バッチサイズが極端に小さい**：`batch_size=8 × context_length=256 = 2,048 tokens/step`（gradient accumulationなし）で固定されており、一般的なLLM事前学習（64k〜512k tokens/step）の **30〜250分の1** である。Runpod A40（46GB VRAM）を使いながら実測 **約1.5GB**（Exp 101でallocated約1.53GB、Exp 115〜118でallocated約1.49GB）しか使っておらず、GPU性能を活かせないまま勾配ノイズの大きい学習を続けていた。

### 2. 初期実験の制約（Tokenizer・Context長）を最後まで引きずった

- **青空文庫ベース・語彙4,096のTokenizerを使い回した**：最後まで主力だった `artifacts/tokenizer/mixed-ja-80-10-10-v2-unigram.model`（`.vocab`）は、実験012（`experiments/notes/2026-09-05_012_expanded-mixed-corpus.md`）で夏目漱石4作品中心のわずか約200万文字（7,000単位・2,037,962文字）から作った **語彙4,096** のまま固定された。日本語では漢字・かなだけで枠の大半が埋まるため、現代語や医療用語が細切れの文字単位に近く分割され、モデルが文脈を圧縮して理解する負担が非常に重くなる。
- **特殊トークン未登録＋Context 256の圧迫**：`<|startofconversation|>` や `<|speaker:DA|>` が専用トークンとして登録されておらず、実際に語彙ファイル上位には `▁<|`・`|>`・`er`・`ak`・`spe`・`e` などの断片が居座り、毎ターン7〜8トークンも消費している（実験096監査）。**Context長が256トークン**（日本語で150〜200文字程度）しかない中で会話マーカーが枠を食い潰すため、実際の複数ターン履歴（`artifacts/evaluations/exp117-best/general-chat.txt`）や長い医療問題文のほとんどを保持できていない。

### 3. データの性質と目標タスクのミスマッチ（＋50Mへの過大な要求）

- **会話SFTデータ（RPC・MRMP）が「自然な対話」に向いていない**：
  - RPCの2発話目の **84%**（10,851会話中9,163件）、MRMPの **98%**（784会話中765件）が「こんにちは・こんばんは・おはよう・よろしく・はじめまして」等の挨拶で始まり（実験096監査）、MRMPは3人以上の雑談で短い相槌が大半を占める（Exp 117の最終SFTデータでも平均応答長14.48トークン）。
  - その結果、「今日は天気がいいですね。」に対して **「こんばんは!」「こちらこそ、こんばんは!」** と返すのが学習分布上の最適解になってしまった（Exp 117・Exp 118）。
  - さらに、学習時の話者IDは `しらたき`・`HZ` 等バラバラなのに推論時（`src/my_little_japanese_llm/chat.py`）は `DA`/`DC` に固定されており、一貫した応答役を学べていない。
- **50M・非蒸留モデルに「医師国家試験」と「日常雑談」を同時に求めた**：
  - 50Mパラメータは蒸留なしだと日本語の文法と表層的な繋がりを維持するだけで手一杯の容量である。専門知識と推論が必要な医師国家試験は荷が重く、実際 `artifacts/evaluations/exp117-best/medical-chat.txt` を確認しても正答率は **16〜20%**（Exp 115で26/162=16.05%、Exp 116で33/162=20.37%、Exp 117で31/162=19.14%、Exp 118で27/162=16.67%と5択のランダム20%と同等）にとどまり、しかもテキストだけでは解けない `[図表あり]` 問題（X線・心電図など）までそのまま評価・学習に混ざっている。

### 4. 「SFTの局所調整」と「弱い代理指標（F1）」への偏重

- **根本原因を据え置いたままSFT微調整を繰り返した**：119回の実験の大半がrehearsal比率・EOS loss重み・長文サンプリング比率・RPC/MRMP比率・answer-focus比率といった局所パラメータの探索に費やされた。さらに後半は `Pretrain → SFT → Pretrain → SFT → SFT → SFT` と上書きを何往復もしたため、**破滅的忘却と形式回復のシーソーゲーム**に陥っている。
- **ノイズ範囲の指標を追ってしまった**：実験096監査で確認された通り、主力指標だった Token overlap F1 は語順を無視し、SentencePieceの空白境界トークンだけでも加点されるため、**常に「こんにちは」と返すだけの固定モデルでも F1 = 0.1923** が出る。48件のテストに対する0.24〜0.26の差は統計的にほぼノイズの範囲内（085と093の差の平均+0.0067、95%区間 `[-0.0243, 0.0392]`）であり、さらにgeneral validationも最後まで夏目漱石『吾輩は猫である』ベースだったため、「本当に自然になったか」を正しく測れていなかった。

### 5. 運用・実装の細かな摩擦と「作り直しに踏み切れなかった」構造

- 実装面では、`scripts/train_torch.py` に gradient clipping がない、LayerNorm/biasにも一律 `weight_decay=0.1` が掛かる、A40で `bfloat16` ではなく `float16 + GradScaler` を使っている、Optimizer状態を保存せず重みだけで再開している、といった細かな非効率が積み重なっていた。
- また、ColabのGPU割当制限や、Runpodの20GBディスク枯渇・Pod消失によるExp 119の再開重みロストなどインフラ面のロスも発生した。
- 何より、実験記録やハッシュ照合を厳格に守った（これ自体は大きな資産である）反面、**「既存のcheckpointとTokenizerを活かしたまま少しずつ足す」方向へ慣性が働き、Tokenizer・Context長・データ・バッチサイズを一気に刷新して最初から1Bトークン回す判断ができなかった**点が大きく影響している。

## 逆に「原因ではなかった」こと

- **Transformer本体の実装**：`src/my_little_japanese_llm/torch_model.py` は RoPE・SwiGLU・Weight Tying を備えたクリーンな実装で、Causal Mask漏れ等の明白な構造バグは見当たらない。
- **実験の再現性と検証姿勢**：悪い生成結果や失敗（Exp 119のPod消失や、監査096による自己批判）を隠さずすべて残したおかげで、後からここまで明確にボトルネックを切り分けられている。

## 次にやり直す場合の設計指針

もし今後リベンジ・再設計を行う場合は、既存checkpointの継ぎ足しを止め、次の3点を最初から刷新することを推奨する。

1. **Tokenizerの刷新**：現代日本語コーパス（FineWeb2等）で語彙 **16k〜32k**＋専用の会話特殊トークン（`<|startofconversation|>`, `<|speaker:DA|>`, `<|speaker:DC|>` 等を1トークンとして登録）を含むTokenizerを新規作成する。
2. **事前学習の設計刷新**：Context長 **512〜1024**・大バッチ（勾配累積込み・`bfloat16`・gradient clipping・Optimizer状態保存あり）で、最初からFineWeb2等を **1Bトークン規模** で一気に事前学習する。
3. **SFTデータとタスクの再整理**：雑談ログ（RPC/MRMP）の続き予測ではなく、「1問1答・指示応答」として質の高い対話データで一度だけSFTする。医師国家試験など高度な専門知識・推論タスクは50M非蒸留の会話モデルから切り離して別枠で扱う。

## 参照した主なファイル

- `AGENTS.md`
- `README.md`
- `experiments/notes/2026-09-05_008_mix-corpora-80-10-10.md`
- `experiments/notes/2026-09-05_012_expanded-mixed-corpus.md`
- `experiments/notes/2026-09-06_096_supervisor-audit.md`（作業ツリー上の未コミット文書）
- `experiments/notes/2026-09-06_097_audit-correction-and-evaluation-batching.md`
- `experiments/notes/2026-09-06_098_pretrain-20m-40k.md`
- `experiments/notes/2026-09-07_101_pretrain-continuation-lr3e-5.md`
- `experiments/notes/2026-09-07_114_new-fineweb-pretrain-20m.md`
- `experiments/notes/2026-09-07_115_shards34-answer-focus-sft.md`
- `experiments/notes/2026-09-07_117_conversation-rebalance-sft.md`
- `experiments/notes/2026-09-07_118_long-response-sampler-sft.md`
- `experiments/notes/2026-09-07_119_fineweb-shards56-continuation-pretrain.md`
- `artifacts/tokenizer/mixed-ja-80-10-10-v2-unigram.vocab`
- `artifacts/evaluations/exp117-best/general-chat.txt`
- `artifacts/evaluations/exp117-best/medical-chat.txt`
- `src/my_little_japanese_llm/torch_model.py`
- `src/my_little_japanese_llm/chat.py`
- `scripts/train_torch.py`
- `scripts/train_sft_torch.py`
- `scripts/prepare_chat_sft.py`
