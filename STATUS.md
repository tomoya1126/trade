# STATUS: trade_ranking 現状ダッシュボード

## 1. 現在のフェーズ

- [x] **Phase 1: 初期構築 & 垂直スライス** (Mock Data, Skeleton)
- [x] **Phase 1 Extension: 実データ対応 & セクター機能** (Moomoo Loader, Panel Features)
- [x] **Phase 2: バックテスト & 評価** (Engine, Metrics, `backtest` command)
- [x] **Phase 3: GUI フロントエンド** (Streamlit App)
- [ ] **Phase 4: ニュース/AI 分析統合** (LLM-based News Features)
- [ ] **Phase 5: 運用化 & 高度な最適化** (Hyperopt, Live Trading)

## 2. できていること（実装済）

### コマンドライン機能 (CLI)
- `fetch_data`: Moomoo API (Real) / Mock データ取得
- `features`: テクニカル指標、セクター相対強度、ラベル生成 (Panel Data 対応)
- `train`: LightGBM (Regression Objective) によるランキングモデル学習
- `rank`: 日次ランキングスコア出力
- `backtest`: Top-K 戦略による簡易バックテストと指標（Sharpe, Drawdown）計算

### GUI (Streamlit)
- パイプライン操作（上記全コマンドの実行）
- 設定変更（Mode, Start Date）
- Pytest 実行とログ確認

### データ基盤
- `data/raw`: CSV (増分更新対応)
- `data/processed`: Parquet (学習用データセット)
- `config.yaml`: 統合設定管理

## 3. 仕様はあるが未実装 / スタブ状態

- **News Feature Extraction**:
  - `StubNewsFeatureExtractor` (Zero Vectors) のみ実装済。
  - LLM を用いたニュース感情分析・埋め込みは未実装。
- **Hyperparameter Tuning**:
  - `task.md` の Task F (Optuna 等による最適化) はスキップ中。
- **Visualization**:
  - エクイティカーブのグラフ保存などは未実装（CSV 出力のみ）。
- **Real Mode Validation**:
  - コードは実装済みだが、`futu-api` 環境での実動作確認はこれから。

## 4. 当面の「次の3ステップ」

1. **実データ疎通確認 (Real Mode Dry Run)**
   - `futu-api` をインストールし、`config.yaml` を `mode: real` にしてパイプライン全体を通す。
2. **ニュース機能の実装 (News/AI Integration)**
   - `StubNewsFeatureExtractor` を実機能に置き換え、ニュースデータをモデルに組み込む。
3. **モデルチューニング (Hyperopt)**
   - LightGBM のハイパーパラメータ探索を実装し、AUC/IC などの精度を向上させる。

## 5. よく使うコマンド一覧（メモ）

```bash
# GUI 起動
streamlit run ui/app.py

# データ取得 (Mock)
python -m trade_ranking.pipeline fetch_data --mock

# 特徴量生成 -> 学習 -> ランキング
python -m trade_ranking.pipeline features
python -m trade_ranking.pipeline train
python -m trade_ranking.pipeline rank --date 2023-01-01

# バックテスト
python -m trade_ranking.pipeline backtest

# 全テスト実行
pytest tests/
```
