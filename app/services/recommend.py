"""あなたへのおすすめ（好みモデル。設計は design-debate/taste-model-design.md）。

1. 「棚の服」を集める：好きの棚のスクショに写っていた服、いいねした服（重み 0.5）、買った服（重み 1.0）
2. 棚の服の間で偶然以上にそろっている要素ほど重くする（app/taste/engine.py）
3. 出品ごとに、棚の服 1 着ずつとの近さ（埋め込みの近さ＋重みつきの要素の一致）の上位 2 つの平均で点を付ける
4. 棚の服の種類の割合で枠を作って並べ、1 枠は「棚のどれか 1 着に一番近い服」（外し枠）にする

棚の服がない人には、スタイルごとに重心に近い代表の服を出す（コールドスタート対策）。
Gemini は呼ばない（無料枠や混み合いの影響を受けない）。
"""
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import Item, Like, Purchase, ShelfPiece, StyleCluster, User
from ..taste.engine import Piece, Prior, attr_weights, build_prior, rank, score

WEIGHT_LIKE = 0.5
WEIGHT_PURCHASE = 1.0
PERSONAL_REASON = "あなたの好きに近い服"

_prior_cache: dict[tuple, Prior] = {}


def get_prior(db: Session) -> Prior:
    """出品全体の分布と、埋め込みの近さの基準。出品が増減したときだけ作り直す。"""
    key = (db.scalar(select(func.count(Item.id))), db.scalar(select(func.max(Item.id))))
    if key not in _prior_cache:
        items = [i for i in db.scalars(select(Item)).all() if i.attrs]
        emb = np.array([i.embedding for i in items], dtype=np.float32) if items else np.zeros((0, 1))
        _prior_cache.clear()
        _prior_cache[key] = build_prior([i.category for i in items], [i.attrs for i in items], emb)
    return _prior_cache[key]


def shelf_pieces(db: Session, user: User) -> list[Piece]:
    pieces = [Piece(p.category, p.attrs, np.array(p.embedding, dtype=np.float32), p.weight)
              for p in db.scalars(select(ShelfPiece).where(ShelfPiece.user_id == user.id))]
    liked = db.scalars(select(Item).join(Like, Like.item_id == Item.id).where(Like.user_id == user.id)).all()
    bought = db.scalars(select(Item).join(Purchase, Purchase.item_id == Item.id)
                        .where(Purchase.buyer_id == user.id)).all()
    for items, w in ((liked, WEIGHT_LIKE), (bought, WEIGHT_PURCHASE)):
        pieces += [Piece(i.category, i.attrs or {}, np.array(i.embedding, dtype=np.float32), w) for i in items]
    return pieces


def recommend(db: Session, user: User | None, limit: int = 12) -> tuple[str, list[tuple[Item, float]]]:
    candidates = db.scalars(select(Item).where(Item.status == "on_sale")).all()
    if user:
        seen = set(db.scalars(select(Like.item_id).where(Like.user_id == user.id)))
        candidates = [i for i in candidates if i.seller_id != user.id and i.id not in seen]
    if not candidates:
        return "おすすめできる服がまだありません", []

    pieces = shelf_pieces(db, user) if user else []
    dim = len(candidates[0].embedding)
    pieces = [p for p in pieces if p.embedding.shape[0] == dim]
    if pieces:
        prior = get_prior(db)
        cats = [i.category for i in candidates]
        emb = np.array([i.embedding for i in candidates], dtype=np.float32)
        attrs = [i.attrs or {} for i in candidates]
        weights = attr_weights(pieces, prior)
        s, best = score(cats, attrs, emb, pieces, prior, weights)
        picked = rank(cats, emb, s, best, pieces, limit=limit)
        return PERSONAL_REASON, [(candidates[i], float(s[i])) for i in picked]

    # コールドスタート：各スタイルの重心に近い服を順番に 1 着ずつ取る
    clusters = db.scalars(select(StyleCluster).order_by(StyleCluster.id)).all()
    by_cluster: dict[int, list[tuple[Item, float]]] = {}
    for c in clusters:
        centroid = np.array(c.centroid, dtype=np.float32)
        members = [i for i in candidates if i.cluster_id == c.id]
        by_cluster[c.id] = sorted(((i, float(np.array(i.embedding) @ centroid)) for i in members),
                                  key=lambda t: -t[1])
    picked_items: list[tuple[Item, float]] = []
    r = 0
    while len(picked_items) < limit and any(r < len(v) for v in by_cluster.values()):
        for v in by_cluster.values():
            if r < len(v) and len(picked_items) < limit:
                picked_items.append(v[r])
        r += 1
    return "いろいろなスタイルから選んだ服（好きの棚にスクショを置くと、あなた向けに変わります）", picked_items
