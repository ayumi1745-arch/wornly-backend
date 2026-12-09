"""埋め込み（ベクトル）を使う処理：似た服の検索と、スタイルの地図への位置づけ。"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Item, StyleCluster

_MAP_FILE = Path(__file__).resolve().parent.parent / "ml" / "style_map.json"


@lru_cache
def _projection() -> tuple[np.ndarray, np.ndarray]:
    """ml/build_index.py で学習した PCA（2 次元への縮め方）を読む。"""
    p = json.loads(_MAP_FILE.read_text())
    return np.array(p["mean"], dtype=np.float32), np.array(p["components"], dtype=np.float32)


def project_2d(vec: np.ndarray) -> tuple[float, float]:
    mean, comps = _projection()
    x, y = (vec - mean) @ comps.T
    return float(x), float(y)


def nearest_cluster(db: Session, vec: np.ndarray) -> int | None:
    clusters = db.scalars(select(StyleCluster)).all()
    if not clusters:
        return None
    centroids = np.array([c.centroid for c in clusters], dtype=np.float32)
    return clusters[int(np.argmax(centroids @ vec))].id


def similar_items(db: Session, query: np.ndarray, category: str | None = None, limit: int = 12,
                  exclude_id: int | None = None) -> list[tuple[Item, float]]:
    """コサイン類似度の高い順に、販売中の服を返す。カテゴリが合うものを優先する。"""
    stmt = select(Item).where(Item.status == "on_sale")
    if exclude_id is not None:
        stmt = stmt.where(Item.id != exclude_id)
    items = db.scalars(stmt).all()
    if not items:
        return []
    matrix = np.array([i.embedding for i in items], dtype=np.float32)
    scores = matrix @ query
    if category:
        scores = scores + np.array([0.03 if i.category == category else 0.0 for i in items], dtype=np.float32)
    order = np.argsort(-scores)[:limit]
    return [(items[k], float(matrix[k] @ query)) for k in order]
