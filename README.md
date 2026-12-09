# Mitsuke（ミツケ）バックエンド — スクショで、服が見つかるフリマ

Pinterest や Instagram で見つけた「いいな」の服。スクショを置くだけで、AI が服を 1 着ずつ読み取り、見た目の近い服をフリマの出品から探します。

UTokyo Tech Club ハッカソン 2026（テーマ「次世代フリマアプリ」、AI コース）の提出物です。

- 公開先（フロントエンド・Vercel）：https://mitsuke-eight.vercel.app
- バックエンド（Cloud Run）：https://mitsuke-api-461363489025.asia-northeast1.run.app
- API の仕様書：https://mitsuke-api-461363489025.asia-northeast1.run.app/docs
- フロントエンドのリポジトリ：https://github.com/ayumi1745-arch/mitsuke-frontend
- 設計（画面遷移・ER 図・API・AI の仕組み）：[docs/design.md](docs/design.md)

## できること

| 機能 | 内容 |
|---|---|
| あなたへのおすすめ | いいね・購入した服の埋め込みから好みを推定し、近い服をレコメンド。商品ページには「似ている服」 |
| スクショ検索 | 画像を置くと、Gemini が服を 1 着ずつ読み取り、似ている服を「似ている度」つきで並べる |
| AI 出品 | 服の写真を置くと、商品名・説明・カテゴリ・色・スタイルを AI が下書き。価格予測モデルが値段を提案 |
| スタイルの地図 | 出品された服を、ラベルなしで自動的にスタイルごとにまとめ（k-means）、写真の地図にする |
| 言葉で探す | 「くすみカラーのゆるニット」のような言葉を、意味で探す |
| フリマの基本 | 登録・ログイン（JWT）、出品、購入（決済なし）、いいね、マイページ |

## 技術

- フロントエンド：React + TypeScript + Vite（Vercel）
- バックエンド：Python + FastAPI + SQLAlchemy（Cloud Run）
- DB：PostgreSQL（Cloud SQL）。手元では SQLite
- AI：Gemini API（gemini-2.5-flash で画像理解、gemini-embedding-001 で埋め込み）
- 機械学習：scikit-learn（価格予測の Ridge 回帰、k-means、PCA）
- テスト：pytest（Gemini を偽物に差し替えて API を確かめる）、GitHub Actions で自動実行

## 手元で動かす

```bash
echo "GEMINI_API_KEY=..." > .env
uv sync
uv run uvicorn app.main:app --reload     # http://localhost:8000/docs
```

フロントエンドは [mitsuke-frontend](https://github.com/ayumi1745-arch/mitsuke-frontend) を見てください。

## データとモデルを作り直す

```bash
uv run python ml/prepare_data.py   # Amazon Fashion のデータから学習用・デモ用を選ぶ
uv run python ml/train_price.py    # 価格予測モデルを学習
uv run python ml/build_index.py    # Gemini で説明・埋め込み、k-means、PCA
```

`data/meta_fashion_head.jsonl` は [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) の `meta_Amazon_Fashion.jsonl` の先頭 2 万行です（大きいのでリポジトリには入れていません）。

## 公開（Cloud Run）

```bash
gcloud run deploy mitsuke-api --source . --region asia-northeast1 --allow-unauthenticated \
  --add-cloudsql-instances <PROJECT>:asia-northeast1:mitsuke-db \
  --set-secrets DATABASE_URL=database-url:latest,JWT_SECRET=jwt-secret:latest,GEMINI_API_KEY=gemini-api-key:latest
```

## テスト

```bash
uv run pytest
```
