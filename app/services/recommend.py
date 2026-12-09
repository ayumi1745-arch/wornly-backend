"""あなたへのおすすめ（コンテンツベースのレコメンド）。

1. いいねした服（重み 1）と買った服（重み 2）の埋め込みを重みつきで平均し、その人の「好みのベクトル」にする
2. 好みのベクトルとのコサイン類似度が高い順に、販売中の服を並べる（自分の出品・いいね済み・購入済みは除く）
3. 同じスタイル（k-means のクラスタ）ばかりにならないよう、1 つのスタイルから MAX_PER_STYLE 着までにする

履歴がない人には、スタイルごとに重心に近い代表の服を出す（コールドスタート対策）。
"""
from collections import Counter

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..ai import normalize
from ..models import Item, Like, Purchase, StyleCluster, User

MAX_PER_STYLE = 4
WEIGHT_LIKE = 1.0
WEIGHT_PURCHASE = 2.0


def _diversify(ranked: list[tuple[Item, float]], limit: int) -> list[tuple[Item, float]]:
    per_style: Counter = Counter()
    out = []
    for item, score in ranked:
        if per_style[item.cluster_id] >= MAX_PER_STYLE:
            continue
        per_style[item.cluster_id] += 1
        out.append((item, score))
        if len(out) == limit:
            break
    return out


def taste_vector(db: Session, user: User) -> tuple[np.ndarray | None, int]:
    liked = db.scalars(select(Item).join(Like, Like.item_id == Item.id).where(Like.user_id == user.id)).all()
    bought = db.scalars(select(Item).join(Purchase, Purchase.item_id == Item.id)
                        .where(Purchase.buyer_id == user.id)).all()
    vecs = [np.array(i.embedding) * WEIGHT_LIKE for i in liked] + [np.array(i.embedding) * WEIGHT_PURCHASE for i in bought]
    if not vecs:
        return None, 0
    return normalize(np.sum(vecs, axis=0).astype(np.float32)), len(liked) + len(bought)


def recommend(db: Session, user: User | None, limit: int = 12) -> tuple[str, list[tuple[Item, float]]]:
    candidates = db.scalars(select(Item).where(Item.status == "on_sale")).all()
    if user:
        seen = set(db.scalars(select(Like.item_id).where(Like.user_id == user.id)))
        candidates = [i for i in candidates if i.seller_id != user.id and i.id not in seen]
    if not candidates:
        return "おすすめできる服がまだありません", []

    taste, n = taste_vector(db, user) if user else (None, 0)
    if taste is not None:
        matrix = np.array([i.embedding for i in candidates], dtype=np.float32)
        scores = matrix @ taste
        order = np.argsort(-scores)
        ranked = [(candidates[k], float(scores[k])) for k in order]
        return f"いいね・購入した {n} 着から、あなたの好みに近い服", _diversify(ranked, limit)

    # コールドスタート：各スタイルの重心に近い服を順番に 1 着ずつ取る
    clusters = db.scalars(select(StyleCluster).order_by(StyleCluster.id)).all()
    by_cluster: dict[int, list[tuple[Item, float]]] = {}
    for c in clusters:
        centroid = np.array(c.centroid, dtype=np.float32)
        members = [i for i in candidates if i.cluster_id == c.id]
        by_cluster[c.id] = sorted(((i, float(np.array(i.embedding) @ centroid)) for i in members),
                                  key=lambda t: -t[1])
    picked: list[tuple[Item, float]] = []
    rank = 0
    while len(picked) < limit and any(rank < len(v) for v in by_cluster.values()):
        for v in by_cluster.values():
            if rank < len(v) and len(picked) < limit:
                picked.append(v[rank])
        rank += 1
    return "いろいろなスタイルから選んだ服（いいねすると、あなた向けに変わります）", picked
