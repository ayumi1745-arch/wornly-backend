"""Gemini API を呼ぶ部分をここに集める。

- describe_item: 出品写真から、タイトル・説明・カテゴリ・色・スタイルを作る（出品の補助）
- analyze_outfit: Pinterest やインスタのスクショから、写っている服を 1 着ずつ読み取る（スクショ検索）
- embed: 文章を埋め込み（ベクトル）に変える。似た服を探すのに使う
- read_item / read_shelf: 好みモデル用に、服 1 着ずつの要素（taste/attributes.py）と英文を読み取る

ルーターからは get_ai() で受け取るので、テストでは偽物に差し替えられる。
"""
from enum import Enum
from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field

from .config import get_settings

CATEGORIES = ["ワンピース", "トップス", "ニット・スウェット", "アウター", "パンツ", "スカート"]
STYLE_TAGS = ["カジュアル", "きれいめ", "ガーリー", "フェミニン", "ストリート", "モード", "ナチュラル",
              "スポーティ", "ヴィンテージ", "ミニマル", "エレガント", "韓国風"]

Category = Enum("Category", {c: c for c in CATEGORIES}, type=str)


class ItemDescription(BaseModel):
    title_ja: str = Field(description="フリマの商品名。20〜30文字。ブランド名は書かない")
    description_ja: str = Field(description="商品説明。素材感・シルエット・合わせ方を2〜3文で")
    category: Category
    colors_ja: list[str] = Field(description="主な色を1〜3個（例：ブラック、アイボリー）")
    style_tags_ja: list[str] = Field(description=f"次から1〜3個: {'、'.join(STYLE_TAGS)}")
    search_text_en: str = Field(
        description="Detailed visual description in English for similarity search: garment type, color, "
        "pattern, silhouette, length, neckline, sleeves, fabric, and overall style. 30-60 words."
    )


class OutfitPiece(BaseModel):
    category: Category
    name_ja: str = Field(description="服の呼び名（例：白いパフスリーブのブラウス）")
    colors_ja: list[str]
    style_tags_ja: list[str] = Field(description=f"次から1〜3個: {'、'.join(STYLE_TAGS)}")
    search_text_en: str = Field(
        description="Detailed visual description of this one garment in English: garment type, color, "
        "pattern, silhouette, length, neckline, sleeves, fabric, and overall style. 30-60 words."
    )


class OutfitAnalysis(BaseModel):
    summary_ja: str = Field(description="画像の服の雰囲気を一言で（30文字以内）")
    pieces: list[OutfitPiece] = Field(description="写っている服（バッグ・靴・アクセサリーは除く）。最大3着")


class ClusterName(BaseModel):
    name_ja: str = Field(description="スタイルの名前。8文字以内（例：甘めガーリー）")
    description_ja: str = Field(description="どんな服が集まっているかを1文で")


# ---------- 好みモデル用の読み取り（設計 v3 の 5 章）。要素は taste/attributes.py から作る ----------

class Usable(str, Enum):
    ok = "ok"
    not_clothing = "not_clothing"   # 腕時計・バッグ・靴・小物
    kids = "kids"                   # 子ども服
    special = "special"             # マタニティ・サウナスーツ・コスプレ・水着など


class Visibility(str, Enum):
    full = "full"        # 服の全体が見える
    partial = "partial"  # 一部が隠れている・切れている
    little = "little"    # 少ししか見えない


class Evidence(BaseModel):
    """値を選ぶ前に書かせる手がかり（画面には出さない）。揺れやすい要素だけ。"""
    sweet_edgy_ja: str = Field(description="この服に見える甘い要素（フリル・リボン・レース・パフ袖・花柄）と"
                               "辛い要素（レザー・金具・黒の硬い生地・メンズっぽい仕立て）を、見えたものだけ列挙。なければ「なし」")
    texture_ja: str = Field(description="生地の表面の見た目を 1 句で（例：細かい編み目のなめらかなニット、光沢のある合皮）")
    fit_ja: str = Field(description="ゆとりと丈の手がかりを 1 句で（肩の縫い目の位置・身幅・裾の広がり・裾の位置）。"
                        "平置きで体との関係が見えなければ「平置き」、裾が写っていなければ「裾なし」")


def _attrs_model() -> type[BaseModel]:
    from pydantic import create_model

    from .taste.attributes import ATTRS, UNKNOWN

    fields = {}
    for a in ATTRS:
        enum = Enum(f"Attr_{a.key}", {v: v for v in (*a.values, UNKNOWN)}, type=str)
        fields[a.key] = (enum, Field(description=f"{a.label}。{a.hint}。写真からどうしても判断できないときだけ unknown"))
    return create_model("Attrs", **fields)


Attrs = _attrs_model()
EN_TEXT_DESC = (
    "English for embedding, 15-30 words, comma-separated phrases. Describe only what the attributes above do NOT "
    "capture: exact color names, pattern type, fabric name, silhouette shape, neckline and sleeves, one notable "
    "detail, mood. Do not name the garment type. Do not write filler like 'basic', 'regular fit', 'covered skin'. "
    "No marketing words.")


class PieceRead(BaseModel):
    """出品 1 着を読む形。フィールドの順＝Gemini が書く順（先に書いた手がかりで後の値を決めさせる）。"""
    usable: Usable = Field(description="大人の服として推薦に使えるか")
    category: Category
    evidence: Evidence
    attrs: Attrs  # type: ignore[valid-type]
    search_text_en: str = Field(description=EN_TEXT_DESC)


class ShelfPieceRead(BaseModel):
    """棚のスクショに写る服 1 着。"""
    usable: Usable = Field(description="大人の服として推薦に使えるか")
    category: Category
    visibility: Visibility = Field(description="この服がどれだけ見えているか")
    evidence: Evidence
    attrs: Attrs  # type: ignore[valid-type]
    search_text_en: str = Field(description=EN_TEXT_DESC)


class ShelfRead(BaseModel):
    pieces: list[ShelfPieceRead] = Field(description=(
        "主役の 1 人（いちばん大きく、ピントが合っていて、中央に近い人。コラージュならいちばん大きい 1 枚）が着ている服だけ。"
        "上・下・アウター、またはワンピース＋アウターで最大 3 着。バッグ・靴・アクセサリーは除く"))


READ_RULES = ("服の作りで読み、着方（サイズを上げて着る・前を開ける・裾をイン）や体型、写真の加工は数えない。"
              "甘辛ときちんと度は、この服だけを見て、合わせている服や背景は考えない。")


class AIClient(Protocol):
    def describe_item(self, image: bytes, mime_type: str) -> ItemDescription: ...
    def analyze_outfit(self, image: bytes, mime_type: str) -> OutfitAnalysis: ...
    def embed(self, texts: list[str], for_query: bool = False) -> np.ndarray: ...
    def read_item(self, image: bytes, mime_type: str, title: str = "", description: str = "") -> "PieceRead": ...
    def read_shelf(self, image: bytes, mime_type: str) -> "ShelfRead": ...


class GeminiClient:
    def __init__(self) -> None:
        from google import genai

        s = get_settings()
        if s.use_vertex:
            creds = None
            if s.vertex_access_token:
                from google.oauth2.credentials import Credentials
                creds = Credentials(s.vertex_access_token)
            self._client = genai.Client(vertexai=True, project=s.gcp_project, location=s.vertex_location,
                                        credentials=creds)
            self._embed_client = genai.Client(vertexai=True, project=s.gcp_project,
                                              location=s.vertex_embed_location, credentials=creds)
        else:
            if not s.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY が設定されていません")
            self._client = genai.Client(api_key=s.gemini_api_key)
            self._embed_client = self._client
        self._model = s.gemini_model
        self._embedding_model = s.embedding_model
        self._dim = s.embedding_dim

    def _generate(self, image: bytes, mime_type: str, prompt: str, schema: type[BaseModel],
                  temperature: float = 0.2, retries: int = 2) -> BaseModel:
        import time

        from google.genai import types

        for attempt in range(retries + 1):
            try:
                resp = self._client.models.generate_content(
                    model=self._model,
                    contents=[types.Part.from_bytes(data=image, mime_type=mime_type), prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=temperature,
                    ),
                )
                return schema.model_validate_json(resp.text)
            except Exception as e:  # noqa: BLE001
                busy = any(code in str(e) for code in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if not busy or attempt == retries:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def describe_item(self, image: bytes, mime_type: str) -> ItemDescription:
        prompt = ("これはフリマアプリに出品する服の写真です。写っている服1着について、"
                  "出品ページに載せる情報を作ってください。写っていないことは書かないでください。")
        return self._generate(image, mime_type, prompt, ItemDescription)

    def analyze_outfit(self, image: bytes, mime_type: str) -> OutfitAnalysis:
        prompt = ("これは、ユーザーが Pinterest や Instagram で見つけて「こんな服がほしい」と思った画像のスクショです。"
                  "写っている服を1着ずつ読み取ってください。似た服を探すのに使います。")
        return self._generate(image, mime_type, prompt, OutfitAnalysis)

    def read_item(self, image: bytes, mime_type: str, title: str = "", description: str = "") -> PieceRead:
        prompt = "これはフリマに出品された服の写真です。服 1 着の要素を読み取ってください。" + READ_RULES
        if title or description:
            prompt += ("\n商品名と説明文も参考にしてください。丈・ゆとり・素材が文に書いてあれば、写真より文を優先します。"
                       f"\n商品名：{title}\n説明文：{description[:600]}")
        return self._generate(image, mime_type, prompt, PieceRead, temperature=0.0)

    def read_shelf(self, image: bytes, mime_type: str) -> ShelfRead:
        prompt = ("これは、ユーザーが Pinterest や Instagram で見つけて「こういう服が好き」と思った画像のスクショです。"
                  "主役の 1 人が着ている服を 1 着ずつ、要素を読み取ってください。" + READ_RULES)
        return self._generate(image, mime_type, prompt, ShelfRead, temperature=0.0)

    def embed(self, texts: list[str], for_query: bool = False) -> np.ndarray:
        from google.genai import types

        import time

        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY" if for_query else "RETRIEVAL_DOCUMENT",
            output_dimensionality=self._dim,
        )
        vectors: list[list[float]] = []
        # 無料枠は「1 分に 100 件」まで（文 1 つが 1 件）。上限に当たったら待って送り直す
        for start in range(0, len(texts), 50):
            for attempt in range(8):
                try:
                    resp = self._embed_client.models.embed_content(
                        model=self._embedding_model, contents=texts[start:start + 50], config=config)
                    break
                except Exception as e:  # noqa: BLE001
                    if "429" not in str(e) or attempt == 7:
                        raise
                    time.sleep(20)
            vectors += [e.values for e in resp.embeddings]
        return normalize(np.array(vectors, dtype=np.float32))

    def name_cluster(self, samples: list[str], avoid: list[str] | None = None) -> ClusterName:
        from google.genai import types

        prompt = ("次の服は、見た目の近さで自動的にまとめた1つのグループです。"
                  "このグループのスタイルに、日本のファッション好きが見てすぐ分かる名前を付けてください。\n\n"
                  + "\n".join(f"- {s}" for s in samples)
                  + (f"\n\n次の名前はほかのグループで使っているので、重ならない名前にしてください：{'、'.join(avoid)}" if avoid else ""))
        resp = self._client.models.generate_content(
            model=self._model, contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=ClusterName,
                                               temperature=0.4),
        )
        return ClusterName.model_validate_json(resp.text)


def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norm == 0, 1, norm)


_ai: AIClient | None = None


def get_ai() -> AIClient:
    global _ai
    if _ai is None:
        _ai = GeminiClient()
    return _ai
