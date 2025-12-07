# トレードランキングシステム

本プロジェクトは、スイングトレード向けに「5営業日後の期待リターン」が高い銘柄をランキング化するシステムです。Moomoo (Futu) API から取得したヒストリカルデータを使用し、LightGBM (Learning to Rank) によるランキングモデルを構築します。増分データ更新、特徴量エンジニアリング（価格、出来高、セクター）、および日次ランキング生成機能を備えています。

**注意**: 仕様の詳細は `PROJECT_SPEC.md` に記載されています（プロジェクトの唯一の正解ソースです）。

## 必須要件

- **Python**: 3.10 以上
- **Moomoo OpenD**: データ取得のためにローカル（またはネットワーク経由）で稼働している必要があります。

## インストール手順

1. **リポジトリのクローン**:
   ```bash
   git clone <repository_url>
   cd trade
   ```

2. **依存ライブラリのインストール**:
   `pip` と `pyproject.toml` を使用します：
   ```bash
   pip install .
   # 開発用ライブラリ（テスト、Lint等）を含む場合
   pip install .[dev]
   ```

## 設定 (Configuration)

設定は `config.yaml` で管理されます。
**重要**: APIパスワードなどの秘密情報はバージョン管理に含めないでください。

`config.yaml` の主な設定項目:
- `moomoo_host`: OpenD のホストアドレス (デフォルト: 127.0.0.1)
- `moomoo_port`: OpenD のポート番号 (デフォルト: 11111)
- `market`: 対象市場 (例: 'US', 'HK')
- `data_dir`: データ保存ディレクトリ

## 使い方 (Usage)

### 1. 初回データ取得
定義されたユニバースのヒストリカルデータを取得します。
```bash
python -m trade_ranking.pipeline fetch_data --mode fetch_data --start_date 2018-01-01
```

### 2. 特徴量生成
Rawデータから特徴量と学習用ラベルを生成します。
```bash
python -m trade_ranking.pipeline --mode features
```

### 3. モデル学習
ランキングモデルを学習します。
```bash
python -m trade_ranking.pipeline --mode train
```

### 4. 日次ランキング生成
最新の日付に対するランキングを生成します。
```bash
python -m trade_ranking.pipeline --mode rank
```

## テスト

ユニットテストの実行:
```bash
pytest tests/
```
