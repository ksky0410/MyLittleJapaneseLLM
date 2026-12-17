# AI_HANDOVER.md

## プロジェクト概要

Apple Silicon Mac / GPU環境上で、日本語の小型decoder-only Transformer（主軸は50Mパラメータモデル）をゼロから作成し、Tokenizer・事前学習・SFT・評価・実験記録を一貫して行う研究リポジトリです。実験計画と結果の記録ルールは `AGENTS.md` に定められています。

## 現在のステータス（2026-12-18時点）

- **実験119（FineWeb2 shard 5・6追加事前学習）**：Runpod上で容量不足による停止後、`--start-step 4500` で再開したものの step 8,500 時点でPodが消失（`not_found`）し、再開側重みは未回収のまま中断しています（詳細は `experiments/notes/2026-09-07_119_fineweb-shards56-continuation-pretrain.md`）。
- **実験120（プロジェクト全体の事後原因分析）**：2026-12-18に Gemini 4 Neon (High) により、実験001〜119全体がうまく伸びなかった原因分析を実施し、`experiments/notes/2026-12-18_120_postmortem-analysis.md` に記録しました。
- **未コミットの作業ツリー変更**：本引き継ぎ資料およびExp 120の記録以前から、ローカルチャットアプリ関連（`web/`, `launchd/`, `scripts/serve_chat.py`, `scripts/start_little_talk.sh`, `src/my_little_japanese_llm/chat.py`, `tests/test_chat.py`, `.gitignore`, `README.md`, `experiments/notes/2026-09-06_086_local-chat-app.md`）、スーパーバイザー監査ノート（`experiments/notes/2026-09-06_096_supervisor-audit.md`）、および `experiments/results/exp101/`, `exp102/` のログが未コミットのまま残っています（意図的に未ステージ・未変更で保持）。

## 申し送り

1. **次の方針検討時は Exp 120 を起点にする**：既存checkpoint（50M・語彙4,096・Context 256）の細切れ継ぎ足しとSFT微調整の往復は頭打ちが確認されているため、続行する場合は `experiments/notes/2026-12-18_120_postmortem-analysis.md` の「次にやり直す場合の設計指針」を参照し、Tokenizer・Context長・大バッチ1B規模事前学習・SFTデータの抜本的な再設計を検討してください。
2. **未コミット変更の取り扱い**：作業ツリーに残っているローカルチャットアプリ関連ファイルおよび監査096・各種ログは別作業の未コミット資産です。編集・コミットを行う際は、ユーザーの意図を確認した上で混在させないように注意してください。
3. **実験ルールの遵守**：コード変更や学習・評価を行う場合は、事前に `experiments/notes/` へ計画を記載し、作業完了時は本ファイル（`docs/AI_HANDOVER.md`）を更新してください。
