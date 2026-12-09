import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..ai import AIClient, get_ai
from ..db import get_db
from ..ml.price import suggest_price
from ..models import Image, Item, Like, Purchase, StyleCluster, User
from ..schemas import ClusterRef, DraftOut, RecommendOut, ItemCreateIn, ItemOut, PriceSuggestion, PurchaseOut, ScoredItem
from ..security import current_user, optional_user
from ..services.images import read_upload, save_image, to_jpeg
from ..services.presenter import item_out, items_out
from ..services.recommend import PERSONAL_REASON, recommend
from ..services.vectors import nearest_cluster, project_2d, similar_items

router = APIRouter(tags=["items"])


@router.get("/items", response_model=list[ItemOut])
def list_items(
    q: str | None = None,
    category: str | None = None,
    style: int | None = Query(None, description="スタイル（クラスタ）の ID"),
    include_sold: bool = True,
    limit: int = Query(60, le=200),
    offset: int = 0,
    db: Session = Depends(get_db),
    user: User | None = Depends(optional_user),
) -> list[ItemOut]:
    stmt = select(Item).order_by(Item.status.desc(), Item.created_at.desc(), Item.id.desc())
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Item.title.ilike(like), Item.description.ilike(like)))
    if category:
        stmt = stmt.where(Item.category == category)
    if style is not None:
        stmt = stmt.where(Item.cluster_id == style)
    if not include_sold:
        stmt = stmt.where(Item.status == "on_sale")
    items = db.scalars(stmt.limit(limit).offset(offset)).all()
    return items_out(db, list(items), user)


def _get_item(db: Session, item_id: int) -> Item:
    item = db.get(Item, item_id)
    if not item:
        raise HTTPException(404, "商品が見つかりません")
    return item


@router.get("/recommendations", response_model=RecommendOut)
def recommendations(db: Session = Depends(get_db), user: User | None = Depends(optional_user)) -> RecommendOut:
    """あなたへのおすすめ。好きの棚・いいね・購入から好みモデルを作り、近い服を出す（services/recommend.py）。"""
    reason, pairs = recommend(db, user)
    outs = items_out(db, [i for i, _ in pairs], user)
    return RecommendOut(reason=reason, personalized=reason == PERSONAL_REASON,
                        items=[ScoredItem(item=o, score=s) for o, (_, s) in zip(outs, pairs)])


@router.get("/items/{item_id}", response_model=ItemOut)
def get_item(item_id: int, db: Session = Depends(get_db), user: User | None = Depends(optional_user)) -> ItemOut:
    return item_out(db, _get_item(db, item_id), user)


@router.get("/items/{item_id}/similar", response_model=list[ScoredItem])
def similar(item_id: int, db: Session = Depends(get_db), user: User | None = Depends(optional_user)):
    item = _get_item(db, item_id)
    pairs = similar_items(db, np.array(item.embedding, dtype=np.float32), item.category, limit=8, exclude_id=item.id)
    outs = items_out(db, [i for i, _ in pairs], user)
    return [ScoredItem(item=o, score=s) for o, (_, s) in zip(outs, pairs)]


@router.post("/items/draft", response_model=DraftOut)
def create_draft(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
    ai: AIClient = Depends(get_ai),
) -> DraftOut:
    """出品写真を送ると、AI がタイトル・説明・カテゴリ・スタイル・価格の下書きを作る。"""
    jpeg = to_jpeg(read_upload(file))
    desc = ai.describe_item(jpeg, "image/jpeg")
    image = save_image(db, jpeg, user.id)
    vec = ai.embed([desc.search_text_en])[0]
    cluster = db.get(StyleCluster, nearest_cluster(db, vec)) if db.scalar(select(StyleCluster.id).limit(1)) else None
    return DraftOut(
        image_id=image.id, image_url=f"/images/{image.id}",
        title=desc.title_ja, description=desc.description_ja, category=desc.category.value,
        colors=desc.colors_ja, style_tags=desc.style_tags_ja, search_text=desc.search_text_en,
        price=PriceSuggestion(**suggest_price(desc.search_text_en, desc.category.value)),
        style=ClusterRef(id=cluster.id, name=cluster.name) if cluster else None,
    )


@router.post("/items", response_model=ItemOut, status_code=201)
def create_item(
    body: ItemCreateIn,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
    ai: AIClient = Depends(get_ai),
) -> ItemOut:
    image = db.get(Image, body.image_id)
    if not image or image.uploaded_by != user.id:
        raise HTTPException(400, "写真をもう一度アップロードしてください")
    vec = ai.embed([body.search_text])[0]
    x, y = project_2d(vec)
    item = Item(
        seller_id=user.id, title=body.title, description=body.description, category=body.category.value,
        price=body.price, colors=body.colors, style_tags=body.style_tags, image_url=f"/images/{image.id}",
        search_text=body.search_text, embedding=vec.tolist(), cluster_id=nearest_cluster(db, vec),
        map_x=x, map_y=y,
    )
    db.add(item)
    db.commit()
    return item_out(db, item, user)


@router.delete("/items/{item_id}", status_code=204)
def delete_item(item_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    item = _get_item(db, item_id)
    if item.seller_id != user.id:
        raise HTTPException(403, "自分の出品だけ取り下げられます")
    if item.status == "sold":
        raise HTTPException(409, "売れた商品は取り下げられません")
    db.query(Like).filter(Like.item_id == item.id).delete()
    db.delete(item)
    db.commit()


@router.post("/items/{item_id}/purchase", response_model=PurchaseOut, status_code=201)
def purchase(item_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)) -> PurchaseOut:
    """決済は行わず、購入の記録と「売り切れ」への変更だけをする。"""
    item = _get_item(db, item_id)
    if item.seller_id == user.id:
        raise HTTPException(400, "自分の出品は買えません")
    # 同時に 2 人が買おうとしても、status が on_sale のときだけ更新されるようにする
    updated = db.query(Item).filter(Item.id == item.id, Item.status == "on_sale").update({"status": "sold"})
    if updated == 0:
        db.rollback()
        raise HTTPException(409, "この商品は売り切れました")
    p = Purchase(item_id=item.id, buyer_id=user.id)
    db.add(p)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "この商品は売り切れました")
    db.refresh(item)
    return PurchaseOut(id=p.id, item=item_out(db, item, user), created_at=p.created_at)


@router.post("/items/{item_id}/like", response_model=ItemOut)
def toggle_like(item_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)) -> ItemOut:
    item = _get_item(db, item_id)
    existing = db.scalar(select(Like).where(Like.user_id == user.id, Like.item_id == item.id))
    if existing:
        db.delete(existing)
    else:
        db.add(Like(user_id=user.id, item_id=item.id))
    db.commit()
    return item_out(db, item, user)


@router.get("/me/listings", response_model=list[ItemOut])
def my_listings(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[ItemOut]:
    items = db.scalars(select(Item).where(Item.seller_id == user.id).order_by(Item.created_at.desc())).all()
    return items_out(db, list(items), user)


@router.get("/me/purchases", response_model=list[PurchaseOut])
def my_purchases(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[PurchaseOut]:
    ps = db.scalars(select(Purchase).where(Purchase.buyer_id == user.id).order_by(Purchase.created_at.desc())).all()
    outs = items_out(db, [p.item for p in ps], user)
    return [PurchaseOut(id=p.id, item=o, created_at=p.created_at) for p, o in zip(ps, outs)]


@router.get("/me/likes", response_model=list[ItemOut])
def my_likes(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[ItemOut]:
    items = db.scalars(
        select(Item).join(Like, Like.item_id == Item.id).where(Like.user_id == user.id).order_by(Like.created_at.desc())
    ).all()
    return items_out(db, list(items), user)


@router.get("/images/{image_id}")
def get_image(image_id: int, db: Session = Depends(get_db)) -> Response:
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "画像が見つかりません")
    return Response(image.data, media_type=image.content_type,
                    headers={"Cache-Control": "public, max-age=31536000, immutable"})
