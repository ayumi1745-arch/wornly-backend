"""Gemini API を呼ぶ部分をここに集める。

- describe_item: 出品写真から、タイトル・説明・カテゴリ・色・スタイルを作る（出品の補助）
- analyze_outfit: Pinterest やインスタのスクショから、写っている服を 1 着ずつ読み取る（スクショ検索）
- embed: 文章を埋め込み（ベクトル）に変える。似た服を探すのに使う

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


class AIClient(Protocol):
    def describe_item(self, image: bytes, mime_type: str) -> ItemDescription: ...
    def analyze_outfit(self, image: bytes, mime_type: str) -> OutfitAnalysis: ...
    def embed(self, texts: list[str], for_query: bool = False) -> np.ndarray: ...


class GeminiClient:
    def __init__(self) -> None:
        from google import genai

        s = get_settings()
        if not s.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY が設定されていません")
        self._client = genai.Client(api_key=s.gemini_api_key)
        self._model = s.gemini_model
        self._embedding_model = s.embedding_model
        self._dim = s.embedding_dim

    def _generate(self, image: bytes, mime_type: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        from google.genai import types

        resp = self._client.models.generate_content(
            model=self._model,
            contents=[types.Part.from_bytes(data=image, mime_type=mime_type), prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.2,
            ),
        )
        return schema.model_validate_json(resp.text)

    def describe_item(self, image: bytes, mime_type: str) -> ItemDescription:
        prompt = ("これはフリマアプリに出品する服の写真です。写っている服1着について、"
                  "出品ページに載せる情報を作ってください。写っていないことは書かないでください。")
        return self._generate(image, mime_type, prompt, ItemDescription)

    def analyze_outfit(self, image: bytes, mime_type: str) -> OutfitAnalysis:
        prompt = ("これは、ユーザーが Pinterest や Instagram で見つけて「こんな服がほしい」と思った画像のスクショです。"
                  "写っている服を1着ずつ読み取ってください。似た服を探すのに使います。")
        return self._generate(image, mime_type, prompt, OutfitAnalysis)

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
                    resp = self._client.models.embed_content(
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
