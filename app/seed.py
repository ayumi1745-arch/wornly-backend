"""デモ用の出品とスタイルを DB に入れる。データは ml/rebuild_taste.py が作る app/seed/seed_items.json。

- seed_if_empty: DB が空のとき入れる
- migrate: 足した列（items.attrs）を、すでにある DB にも足す
- resync_seed: すでにある DB のデモの出品を、新しいデータ（要素つき）に入れ替える。何度動かしても同じ結果
"""
import json
import secrets
from pathlib import Path

import numpy as np
from sqlalchemy import Engine, delete, inspect, select, text, update
from sqlalchemy.orm import Session

from .models import Item, Like, Purchase, StyleCluster, User
from .security import hash_password

SEED_FILE = Path(__file__).resolve().parent / "seed" / "seed_items.json"
DEMO_SELLERS = [("ゆい", "demo-seller-1@wornly.test"), ("はると", "demo-seller-2@wornly.test"),
                ("みお", "demo-seller-3@wornly.test")]


def seed_if_empty(db: Session) -> int:
    if not SEED_FILE.exists() or db.scalar(select(Item.id).limit(1)) is not None:
        return 0
    data = json.loads(SEED_FILE.read_text())
    for c in data["clusters"]:
        db.merge(StyleCluster(**c))
    sellers = []
    for name, email in DEMO_SELLERS:
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            # デモの出品者はログインに使わないので、パスワードは使い捨て
            user = User(email=email, name=name, password_hash=hash_password(secrets.token_urlsafe(16)))
            db.add(user)
        sellers.append(user)
    db.flush()
    for n, it in enumerate(data["items"]):
        db.add(Item(
            seller_id=sellers[n % len(sellers)].id, title=it["title"], description=it["description"],
            category=it["category"], price=it["price"], colors=it["colors"], style_tags=it["style_tags"],
            image_url=it["image_url"], search_text=it["search_text"], embedding=it["embedding"],
            cluster_id=it["cluster_id"], map_x=it["x"], map_y=it["y"], attrs=it.get("attrs"),
        ))
    db.commit()
    return len(data["items"])


def migrate(engine: Engine) -> None:
    cols = {c["name"] for c in inspect(engine).get_columns("items")}
    if "attrs" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE items ADD COLUMN attrs JSON"))


def resync_seed(db: Session) -> dict | None:
    if not SEED_FILE.exists():
        return None
    data = json.loads(SEED_FILE.read_text())
    if data.get("version") != "taste-v3":
        return None
    by_url = {it["image_url"]: it for it in data["items"]}
    # デモの出品＝写真が外部の URL のもの（利用者の出品は /images/{id}）。出品者のメールは名前を変える前のものもあるので使わない
    demo = [i for i in db.scalars(select(Item)).all() if i.image_url.startswith("http")]
    sold_ids = set(db.scalars(select(Purchase.item_id)))
    done = all(i.attrs for i in demo if i.image_url in by_url) and \
        not any(i.image_url not in by_url and i.id not in sold_ids for i in demo)
    if demo and done:
        return None  # 入れ替え済み

    db.execute(update(Item).values(cluster_id=None))
    db.execute(delete(StyleCluster))
    db.flush()
    for c in data["clusters"]:
        db.add(StyleCluster(**c))
    db.flush()

    updated = removed = 0
    for item in demo:
        it = by_url.get(item.image_url)
        if it is None:  # 新しいデータで外した服（服ではない・子ども服など）
            if item.id not in sold_ids:
                db.execute(delete(Like).where(Like.item_id == item.id))
                db.delete(item)
                removed += 1
            continue
        item.category, item.search_text, item.embedding = it["category"], it["search_text"], it["embedding"]
        item.attrs, item.cluster_id, item.map_x, item.map_y = it["attrs"], it["cluster_id"], it["x"], it["y"]
        updated += 1

    # 利用者の出品は、いちばん近いスタイルに付け直す
    centroids = np.array([c["centroid"] for c in data["clusters"]], dtype=np.float32)
    for item in db.scalars(select(Item)).all():
        if item.image_url.startswith("http"):
            continue
        if item.embedding and len(item.embedding) == centroids.shape[1]:
            item.cluster_id = data["clusters"][int(np.argmax(centroids @ np.array(item.embedding)))]["id"]
    db.commit()
    return {"updated": updated, "removed": removed, "clusters": len(data["clusters"])}
