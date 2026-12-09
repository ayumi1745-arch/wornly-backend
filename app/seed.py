"""DB が空のとき、デモ用の出品とスタイルを入れる。データは ml/build_index.py が作る app/seed/seed_items.json。"""
import json
import secrets
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Item, StyleCluster, User
from .security import hash_password

SEED_FILE = Path(__file__).resolve().parent / "seed" / "seed_items.json"
DEMO_SELLERS = [("ゆい", "demo-seller-1@mitsuke.test"), ("はると", "demo-seller-2@mitsuke.test"),
                ("みお", "demo-seller-3@mitsuke.test")]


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
            cluster_id=it["cluster_id"], map_x=it["x"], map_y=it["y"],
        ))
    db.commit()
    return len(data["items"])
