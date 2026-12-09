# 設計

## 1. 解きたい困りごと

Pinterest や Instagram で「この服いいな」と思ってスクショしても、同じような服を買える場所が見つからず、結局買わずに終わることが多い。
既存のフリマアプリは「商品名やカテゴリで探す」前提なので、**画像はあるのに言葉にできない**人には探しにくい。

Wornly は、好きな服のスクショを「好きの棚」に置いておくだけで、裏で好みを覚え、フリマの出品から好きそうな服を選ぶ。
読み取った好みは画面に出さず、画面には服だけを並べる。好みの持ち方の詳しい設計と、6 人のレビュー・議論の記録は、設計の作業フォルダ（design-debate/taste-model-design.md）にある。

## 2. 画面遷移

```mermaid
flowchart LR
  Top[トップ<br/>スクショを置く・おすすめ・新着・スタイル] -->|スクショ| Shelf[好きの棚<br/>スクショを何枚でも置く・外す]
  Shelf -->|おすすめを見る| Top
  Top -.->|スクショ検索| ImgSearch[スクショ検索の結果<br/>服ごとのタブ]
  Top -->|言葉で検索| TextSearch[言葉で探す]
  Top --> Map[スタイルの地図]
  Map --> Style[スタイル別の一覧]
  ImgSearch --> Detail[商品詳細<br/>購入・いいね・似ている服]
  TextSearch --> Detail
  Style --> Detail
  Top --> Detail
  Detail -->|未ログイン| Login[ログイン / 登録]
  Detail -->|購入手続き| Confirm[購入の確認] --> Done[購入完了]
  Top --> Sell[出品<br/>写真 → AI の下書き → 直して出品]
  Top --> MyPage[マイページ<br/>出品・購入・いいね]
```

## 3. 全体の構成

```mermaid
flowchart LR
  U[ブラウザ] --> FE[フロントエンド<br/>React + Vite<br/>Vercel]
  FE -->|REST / JSON| BE[バックエンド<br/>FastAPI（Python）<br/>Cloud Run]
  BE --> DB[(Cloud SQL<br/>PostgreSQL)]
  BE -->|画像理解・埋め込み| G[Gemini API]
  BE --> ML[学習済みモデル<br/>価格予測（Ridge）<br/>PCA・クラスタの重心]
```

バックエンドの中は、役割ごとに分けている。

| 層 | ファイル | 役割 |
|---|---|---|
| ルーター | `app/routers/*.py` | HTTP の入口。入力の確認と、権限の確認 |
| サービス | `app/services/*.py` | 似た服の検索、画像の縮小、出力の組み立て |
| AI | `app/ai.py` | Gemini を呼ぶ処理をここに集める。テストでは偽物に差し替える |
| ML | `app/ml/price.py` | 学習済みの価格予測モデルを読み、予測する |
| データ | `app/models.py`, `app/db.py` | テーブル定義と DB 接続 |

## 4. ER 図

```mermaid
erDiagram
  users ||--o{ items : "出品する"
  users ||--o{ purchases : "買う"
  users ||--o{ likes : "いいねする"
  users ||--o{ images : "アップロードする"
  items ||--o| purchases : "売れる"
  items ||--o{ likes : ""
  style_clusters ||--o{ items : "属する"
  users ||--o{ shelf_shots : "棚に置く"
  shelf_shots ||--o{ shelf_pieces : "写っている服"

  users { int id PK; string email UK; string name; string password_hash; datetime created_at }
  items { int id PK; int seller_id FK; string title; text description; string category; int price; json colors; json style_tags; string image_url; string status; text search_text; json embedding; json attrs; int cluster_id FK; float map_x; float map_y; datetime created_at }
  purchases { int id PK; int item_id FK,UK; int buyer_id FK; datetime created_at }
  likes { int id PK; int user_id FK; int item_id FK; datetime created_at }
  images { int id PK; string content_type; bytes data; int uploaded_by FK; datetime created_at }
  style_clusters { int id PK; string name; text description; json centroid; float x; float y }
  shelf_shots { int id PK; int user_id FK; bytes thumb; string status; datetime created_at }
  shelf_pieces { int id PK; int shot_id FK; int user_id FK; string category; string visibility; json attrs; text search_text; json embedding; float weight }
```

- `purchases.item_id` を一意にして、同じ商品が 2 回売れないようにしている。さらに購入時は `status = 'on_sale'` の行だけを更新し、同時に 2 人が押しても 1 人だけが買えるようにしている
- `items(status, created_at)`、`items.category`、`items.cluster_id` にインデックスを張り、一覧と絞り込みを速くしている
- 棚のスクショには人が写っているので、誰でも見られる `/images` には置かず、`GET /shelf` で本人にだけ小さな画像を返す
- 埋め込みは 768 次元。出品数が数千件までなら、全件との内積を numpy で計算しても数ミリ秒で終わるため、専用のベクトル DB は使っていない

## 5. API

FastAPI が OpenAPI の仕様書を自動で作る（公開先の `/docs`）。主なものは次のとおり。

| メソッド | パス | 認証 | 内容 |
|---|---|---|---|
| POST | `/auth/signup` | | 登録。JWT を返す |
| POST | `/auth/login` | | ログイン。JWT を返す |
| GET | `/auth/me` | 要 | 自分の情報 |
| GET | `/items` | | 一覧（`q`, `category`, `style`, `include_sold`） |
| GET | `/items/{id}` | | 詳細 |
| GET | `/items/{id}/similar` | | 見た目の近い服 |
| GET | `/recommendations` | 任意 | あなたへのおすすめ（好きの棚・いいね・購入から。何もなければ、スタイルごとの代表） |
| GET | `/shelf` | 要 | 自分の好きの棚 |
| POST | `/shelf` | 要 | スクショを棚に置く（1 回 1 枚。AI が服ごとの要素を読み取る） |
| DELETE | `/shelf/{id}` | 要 | 棚から外す |
| POST | `/items/draft` | 要 | 写真から AI が下書き（タイトル・説明・カテゴリ・スタイル・価格の提案） |
| POST | `/items` | 要 | 出品 |
| DELETE | `/items/{id}` | 要 | 取り下げ（自分の出品だけ） |
| POST | `/items/{id}/purchase` | 要 | 購入（決済はしない） |
| POST | `/items/{id}/like` | 要 | いいねの切り替え |
| GET | `/me/listings` `/me/purchases` `/me/likes` | 要 | マイページ |
| POST | `/search/image` | | スクショ検索 |
| GET | `/search/text` | | 言葉で探す（意味で検索） |
| GET | `/styles` | | スタイル（クラスタ）の一覧 |
| GET | `/styles/map` | | スタイルの地図の座標 |
| GET | `/styles/model-info` | | モデルの精度など |

## 6. AI と機械学習

### スクショ検索（Gemini ＋ 埋め込み）
1. スクショを Gemini（gemini-3.5-flash-lite）に渡し、写っている服を 1 着ずつ、カテゴリ・色・スタイル・英語の見た目の説明として JSON で返させる（構造化出力）
2. 英語の説明を `gemini-embedding-001` で 768 次元のベクトルにする（検索する側は `RETRIEVAL_QUERY`）
3. 出品された服も、出品時に同じ方法でベクトルにしてある（`RETRIEVAL_DOCUMENT`）。コサイン類似度の高い順に並べる。カテゴリが同じものは少しだけ上げる

画像を直接ベクトルにするのではなく、一度「言葉の説明」を挟んでいるのは、スクショには背景や人物が写っていて、服 1 着ずつに分ける必要があるため。

### 必須：レコメンド（好みモデル）
画面には服だけを出し、好みは裏で「要素」に分けて持つ。粒度（どの要素をどれだけ細かく持つか）は人が決めず、**棚の服の間で偶然以上にそろっている要素だけを重くする**。

1. **読み取り**（`app/ai.py` の `read_shelf` / `read_item`）：Gemini の構造化出力で、服 1 着ごとに 10 個の要素（色の鮮やかさ・明るさ・柄の強さ・素材感・甘辛・きちんと度・肌の見え方・古着っぽさ・ゆとり・丈）を、決めた選択肢（Enum）から選ばせる。揺れやすい要素は、先に手がかり（甘い要素・辛い要素など）を書かせてから選ばせる。温度 0。要素では持たない細部（色の名前・柄の種類・えりなど）は英文にして埋め込む。要素の一覧は `app/taste/attributes.py` にまとめ、スキーマも点の付け方もここから作る
2. **要素の重み**（`app/taste/engine.py` の `attr_weights`）：順番のない要素は KL ダイバージェンス（分布のずれ）、順番のある要素は「1 − 棚の分散 ／ ふつうの分散」で、棚がどれだけそろっているかを測る。ふつうの服から同じ枚数を 200 回引いたときの 90 パーセンタイルを「偶然のそろい方」として差し引く。棚が少ないうちは重みがほぼ 0 になり、埋め込みの近さが主になる。写真の種類（着用スクショと商品写真）でずれが残る要素は重みの上限を 0.5 にする
3. **点**（`score`）：出品と棚の服 1 着ずつの近さ ＝ 埋め込みの近さ（出品どうしの平均とばらつきで標準化）＋ β ×「重みつきの要素の一致」。上位 2 つの平均を点にする。1 着ずつ比べるので、好みが 2 つある人（甘めの日と辛めの日）でも、棚にない組み合わせには点が入らない
4. **並べ方**（`rank`）：棚の服の種類の割合で枠を作り、点の高い順に入れる。似すぎた服（コサイン類似度 0.92 以上）は飛ばす。1 枠は「棚のどれか 1 着に一番近い服」（1 点だけの外しも好みとして拾う）
5. いいねした服（重み 0.5）と買った服（重み 1.0）も棚の服に足す。何もない人には、各クラスタの重心に近い代表の服を出す（コールドスタート対策）
6. おすすめを出すときは Gemini を呼ばない（numpy だけで数ミリ秒）。無料枠や混み合いの影響を受けない

- **似ている服**：商品詳細で、その服の埋め込みとコサイン類似度が高い服を出す
- **確かめ方**：`ml/eval_taste.py`。性格のはっきりした服 10 着で棚を作り、同じ性格の残りの服が上位 8 件に何件入るかを、今までの方法（埋め込みの平均）・埋め込みだけ・要素だけ・両方で比べる

### 予測（価格の提案）
- 教師あり学習の回帰。Amazon Reviews 2023（Amazon Fashion）の価格つきの服 371 件で学習
- 特徴量：英語の説明文の TF-IDF（単語 1〜2 個の組）＋カテゴリの one-hot。目的変数は log(価格)
- モデル：Ridge 回帰（正則化の強さは 5 分割の交差検証で選ぶ）
- 精度：`backend/app/ml/price_metrics.json` に記録（交差検証の平均誤差。比べる基準として「全部中央値で答えた場合」の誤差も出している）
- 出品の下書きで、提案価格と目安の幅を見せる

### ラベルなしデータから構造を見つける（スタイルのクラスタリング）
- デモ用の服の埋め込みを k-means でまとめる（服ではないもの・子ども服などは Gemini の読み取りで外してある。`ml/rebuild_taste.py`）。k は 6〜10 を試し、シルエット係数（まとまりがよく分かれているかの指標）が最も高いものを選ぶ
- まとまりごとに、重心に近い服 12 件を Gemini に見せて、スタイルの名前を付けてもらう
- PCA で 2 次元に縮め、「スタイルの地図」として服の写真を並べる
- 新しく出品された服は、いちばん近い重心のスタイルに入り、同じ PCA で地図に置かれる

## 7. 使ったデータ

- Amazon Reviews 2023（McAuley Lab, UCSD）の `meta_Amazon_Fashion` の先頭 2 万件。Notion の推奨データセットの 1 つ
- ここから女性向けの服 300 件をデモの出品に、価格つきの 371 件を価格予測の学習に使った（`ml/prepare_data.py`）
