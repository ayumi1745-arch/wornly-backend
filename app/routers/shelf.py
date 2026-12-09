"""好きの棚：好きな服のスクショを置いておくと、裏で好みを読み取っておすすめに使う。

- POST /shelf: スクショを置く（1 回に 1 枚。画面からは 1 枚ずつ順に送る）。Gemini を呼ぶのはここだけ
- GET /shelf: 自分の棚（スクショは本人にだけ小さな画像で返す）
- DELETE /shelf/{id}: 棚から外す

読み取った要素は画面には出さない（設計 v3 の 0 章）。
"""
import base64
import io

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image as PILImage
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..ai import AIClient, get_ai
from ..db import get_db
from ..models import ShelfPiece, ShelfShot, User
from ..schemas import ShelfPieceOut, ShelfShotOut
from ..security import current_user
from ..services.images import read_upload, to_jpeg
from ..taste.attributes import finalize
from ..taste.text import strip_garment_words

router = APIRouter(prefix="/shelf", tags=["shelf"])

MAX_SHOTS = 40
VISIBILITY_SHARE = {"full": 0.5, "partial": 0.3}  # 少ししか見えない服は棚に入れない
THUMB_SIDE = 360


def _thumb(jpeg: bytes) -> bytes:
    img = PILImage.open(io.BytesIO(jpeg)).convert("RGB")
    img.thumbnail((THUMB_SIDE, THUMB_SIDE))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=80)
    return out.getvalue()


def _out(shot: ShelfShot) -> ShelfShotOut:
    return ShelfShotOut(
        id=shot.id, thumb="data:image/jpeg;base64," + base64.b64encode(shot.thumb).decode(),
        status=shot.status, pieces=[ShelfPieceOut(category=p.category) for p in shot.pieces],
        created_at=shot.created_at,
    )


@router.get("", response_model=list[ShelfShotOut])
def list_shelf(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[ShelfShotOut]:
    shots = db.scalars(select(ShelfShot).where(ShelfShot.user_id == user.id)
                       .order_by(ShelfShot.created_at.desc(), ShelfShot.id.desc())).all()
    return [_out(s) for s in shots]


@router.post("", response_model=ShelfShotOut, status_code=201)
def add_to_shelf(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
    ai: AIClient = Depends(get_ai),
) -> ShelfShotOut:
    if db.scalar(select(func.count(ShelfShot.id)).where(ShelfShot.user_id == user.id)) >= MAX_SHOTS:
        raise HTTPException(409, f"棚に置けるのは {MAX_SHOTS} 枚までです。いくつか外してください")
    jpeg = to_jpeg(read_upload(file))
    shot = ShelfShot(user_id=user.id, thumb=_thumb(jpeg), status="ok")
    try:
        read = ai.read_shelf(jpeg, "image/jpeg")
        pieces = [p for p in read.pieces if p.usable.value == "ok" and p.visibility.value in VISIBILITY_SHARE][:3]
        if not pieces:
            shot.status = "no_clothes"
        else:
            texts = [strip_garment_words(p.search_text_en) or p.search_text_en for p in pieces]
            vecs = ai.embed(texts)
            total = sum(VISIBILITY_SHARE[p.visibility.value] for p in pieces)
            for p, text, vec in zip(pieces, texts, vecs):
                category = p.category.value
                shot.pieces.append(ShelfPiece(
                    user_id=user.id, category=category, visibility=p.visibility.value,
                    attrs=finalize(category, {k: v.value for k, v in p.attrs}),
                    search_text=text, embedding=[round(float(x), 5) for x in vec],
                    weight=VISIBILITY_SHARE[p.visibility.value] / total,
                ))
    except Exception:  # noqa: BLE001  Gemini が混み合っていても棚には置き、あとで外せるようにする
        shot.status = "failed"
    db.add(shot)
    db.commit()
    db.refresh(shot)
    return _out(shot)


@router.delete("/{shot_id}", status_code=204)
def remove_from_shelf(shot_id: int, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    shot = db.get(ShelfShot, shot_id)
    if shot is None or shot.user_id != user.id:
        raise HTTPException(404, "見つかりません")
    db.delete(shot)
    db.commit()
