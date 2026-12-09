"""DB の行を API の出力に変える。いいねの数はまとめて 1 回で数える。"""
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Item, Like, User
from ..schemas import ClusterRef, ItemOut, UserOut


def items_out(db: Session, items: list[Item], user: User | None) -> list[ItemOut]:
    ids = [i.id for i in items]
    counts: dict[int, int] = {}
    liked: set[int] = set()
    if ids:
        counts = dict(db.execute(
            select(Like.item_id, func.count()).where(Like.item_id.in_(ids)).group_by(Like.item_id)
        ).all())
        if user:
            liked = set(db.scalars(select(Like.item_id).where(Like.user_id == user.id, Like.item_id.in_(ids))))
    return [
        ItemOut(
            id=i.id, title=i.title, description=i.description, category=i.category, price=i.price,
            colors=i.colors, style_tags=i.style_tags, image_url=i.image_url, status=i.status,
            seller=UserOut(id=i.seller.id, name=i.seller.name),
            cluster=ClusterRef(id=i.cluster.id, name=i.cluster.name) if i.cluster else None,
            like_count=counts.get(i.id, 0), liked=i.id in liked, created_at=i.created_at,
        )
        for i in items
    ]


def item_out(db: Session, item: Item, user: User | None) -> ItemOut:
    return items_out(db, [item], user)[0]
