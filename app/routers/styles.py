"""スタイルの地図：教師なし学習（k-means）で見つけたスタイルのまとまりと、服の位置。"""
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..ml.price import metrics
from ..models import Item, StyleCluster
from ..schemas import MapPoint, StyleOut

router = APIRouter(prefix="/styles", tags=["styles"])


@router.get("", response_model=list[StyleOut])
def list_styles(db: Session = Depends(get_db)) -> list[StyleOut]:
    counts = dict(db.execute(
        select(Item.cluster_id, func.count()).where(Item.status == "on_sale").group_by(Item.cluster_id)
    ).all())
    out = []
    for c in db.scalars(select(StyleCluster).order_by(StyleCluster.id)).all():
        samples = db.scalars(
            select(Item.image_url).where(Item.cluster_id == c.id, Item.status == "on_sale").limit(4)
        ).all()
        out.append(StyleOut(id=c.id, name=c.name, description=c.description, x=c.x, y=c.y,
                            item_count=counts.get(c.id, 0), sample_images=list(samples)))
    return out


@router.get("/map", response_model=list[MapPoint])
def style_map(db: Session = Depends(get_db)) -> list[MapPoint]:
    rows = db.execute(
        select(Item.id, Item.map_x, Item.map_y, Item.cluster_id, Item.image_url, Item.title, Item.price)
        .where(Item.status == "on_sale", Item.map_x.is_not(None))
    ).all()
    return [MapPoint(id=r[0], x=r[1], y=r[2], cluster_id=r[3], image_url=r[4], title=r[5], price=r[6]) for r in rows]


@router.get("/model-info")
def model_info() -> dict:
    """発表で見せる、モデルの精度などの情報。"""
    import json
    from pathlib import Path

    info = json.loads((Path(__file__).resolve().parent.parent / "ml" / "style_map.json").read_text())
    return {"price_model": metrics(), "style_clusters": info.get("metrics", {})}
