"""API の入出力の形（OpenAPI の仕様書は /docs に自動で出る）。"""
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field

from .ai import Category


class SignupIn(BaseModel):
    email: EmailStr
    name: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=8, max_length=100)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    name: str


class MeOut(UserOut):
    email: str


class TokenOut(BaseModel):
    token: str
    user: MeOut


class ClusterRef(BaseModel):
    id: int
    name: str


class ItemOut(BaseModel):
    id: int
    title: str
    description: str
    category: str
    price: int
    colors: list[str]
    style_tags: list[str]
    image_url: str
    status: str
    seller: UserOut
    cluster: ClusterRef | None
    like_count: int = 0
    liked: bool = False
    created_at: datetime


class ItemCreateIn(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=2000)
    category: Category
    price: int = Field(ge=300, le=1_000_000)
    colors: list[str] = []
    style_tags: list[str] = []
    image_id: int
    search_text: str = Field(min_length=1, max_length=2000, description="下書きで AI が作った英語の見た目の説明")


class PriceSuggestion(BaseModel):
    price: int
    low: int
    high: int
    model_mae: int


class DraftOut(BaseModel):
    """出品写真から AI が作った下書き。利用者が直してから出品する。"""

    image_id: int
    image_url: str
    title: str
    description: str
    category: str
    colors: list[str]
    style_tags: list[str]
    search_text: str
    price: PriceSuggestion
    style: ClusterRef | None


class PurchaseOut(BaseModel):
    id: int
    item: ItemOut
    created_at: datetime


class ScoredItem(BaseModel):
    item: ItemOut
    score: float


class PieceResult(BaseModel):
    category: str
    name: str
    colors: list[str]
    style_tags: list[str]
    results: list[ScoredItem]


class ImageSearchOut(BaseModel):
    summary: str
    pieces: list[PieceResult]


class StyleOut(BaseModel):
    id: int
    name: str
    description: str
    x: float
    y: float
    item_count: int
    sample_images: list[str]


class MapPoint(BaseModel):
    id: int
    x: float
    y: float
    cluster_id: int | None
    image_url: str
    title: str
    price: int


class RecommendOut(BaseModel):
    reason: str
    personalized: bool
    items: list[ScoredItem]


class ShelfPieceOut(BaseModel):
    category: str


class ShelfShotOut(BaseModel):
    id: int
    thumb: str          # data:image/jpeg;base64,...（本人にだけ返す）
    status: str         # ok / no_clothes / failed
    pieces: list[ShelfPieceOut]
    created_at: datetime
