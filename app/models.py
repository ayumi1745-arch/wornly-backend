"""テーブルの定義（ER 図は docs/design.md）。"""
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, LargeBinary, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(50))
    password_hash: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    items: Mapped[list["Item"]] = relationship(back_populates="seller")


class Image(Base):
    """出品写真。デモ用に Cloud SQL にそのまま入れる（小さく縮めてから保存）。"""

    __tablename__ = "images"

    id: Mapped[int] = mapped_column(primary_key=True)
    content_type: Mapped[str] = mapped_column(String(50))
    data: Mapped[bytes] = mapped_column(LargeBinary)
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class StyleCluster(Base):
    """教師なし学習（k-means）で見つけたスタイルのまとまり。"""

    __tablename__ = "style_clusters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(50))
    description: Mapped[str] = mapped_column(Text)
    centroid: Mapped[list[float]] = mapped_column(JSON)
    x: Mapped[float]
    y: Mapped[float]


class Item(Base):
    __tablename__ = "items"
    __table_args__ = (Index("ix_items_status_created", "status", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    seller_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(100))
    description: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(30), index=True)
    price: Mapped[int]
    colors: Mapped[list[str]] = mapped_column(JSON, default=list)
    style_tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    image_url: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="on_sale")  # on_sale / sold

    # AI 用：見た目を英語で書いた文と、その埋め込み（ベクトル）
    search_text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(JSON)
    # 好みモデル用：要素 10 個（app/taste/attributes.py のキー → 値）。古いデータは None
    attrs: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    cluster_id: Mapped[int | None] = mapped_column(ForeignKey("style_clusters.id"), index=True)
    map_x: Mapped[float | None]
    map_y: Mapped[float | None]

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    seller: Mapped[User] = relationship(back_populates="items")
    cluster: Mapped[StyleCluster | None] = relationship()


class Purchase(Base):
    __tablename__ = "purchases"

    id: Mapped[int] = mapped_column(primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), unique=True)
    buyer_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    item: Mapped[Item] = relationship()


class Like(Base):
    __tablename__ = "likes"
    __table_args__ = (UniqueConstraint("user_id", "item_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ShelfShot(Base):
    """好きの棚に置いたスクショ。人が写っているので、本人だけが取れる（/images には置かない）。"""

    __tablename__ = "shelf_shots"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    thumb: Mapped[bytes] = mapped_column(LargeBinary)  # 棚の一覧に出す小さな JPEG
    status: Mapped[str] = mapped_column(String(20))    # ok / no_clothes / failed
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    pieces: Mapped[list["ShelfPiece"]] = relationship(back_populates="shot", cascade="all, delete-orphan")


class ShelfPiece(Base):
    """棚のスクショに写っていた服 1 着（好みモデルの「棚の服」）。"""

    __tablename__ = "shelf_pieces"

    id: Mapped[int] = mapped_column(primary_key=True)
    shot_id: Mapped[int] = mapped_column(ForeignKey("shelf_shots.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    category: Mapped[str] = mapped_column(String(30))
    visibility: Mapped[str] = mapped_column(String(20))
    attrs: Mapped[dict] = mapped_column(JSON)
    search_text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(JSON)
    weight: Mapped[float]

    shot: Mapped[ShelfShot] = relationship(back_populates="pieces")
