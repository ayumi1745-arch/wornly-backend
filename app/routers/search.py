"""スクショ検索：Pinterest やインスタで見つけた服の画像から、似た服を探す。"""
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from ..ai import AIClient, get_ai
from ..db import get_db
from ..models import User
from ..schemas import ImageSearchOut, PieceResult, ScoredItem
from ..security import optional_user
from ..services.images import read_upload, to_jpeg
from ..services.presenter import items_out
from ..services.vectors import similar_items

router = APIRouter(prefix="/search", tags=["search"])


@router.post("/image", response_model=ImageSearchOut)
async def search_by_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User | None = Depends(optional_user),
    ai: AIClient = Depends(get_ai),
) -> ImageSearchOut:
    jpeg = to_jpeg(await read_upload(file))
    analysis = ai.analyze_outfit(jpeg, "image/jpeg")
    if not analysis.pieces:
        raise HTTPException(422, "服が写っている画像を選んでください")
    vectors = ai.embed([p.search_text_en for p in analysis.pieces], for_query=True)
    pieces = []
    for piece, vec in zip(analysis.pieces, vectors):
        pairs = similar_items(db, vec, piece.category.value, limit=12)
        outs = items_out(db, [i for i, _ in pairs], user)
        pieces.append(PieceResult(
            category=piece.category.value, name=piece.name_ja, colors=piece.colors_ja,
            style_tags=piece.style_tags_ja,
            results=[ScoredItem(item=o, score=s) for o, (_, s) in zip(outs, pairs)],
        ))
    return ImageSearchOut(summary=analysis.summary_ja, pieces=pieces)


@router.get("/text", response_model=list[ScoredItem])
def search_by_text(
    q: str = Query(..., min_length=1, max_length=200, description="例：くすみカラーのゆるいニット"),
    db: Session = Depends(get_db),
    user: User | None = Depends(optional_user),
    ai: AIClient = Depends(get_ai),
) -> list[ScoredItem]:
    """言葉で探す。埋め込みは多言語に対応しているので、日本語の言葉でも英語の説明文と比べられる。"""
    vec = ai.embed([q], for_query=True)[0]
    pairs = similar_items(db, vec, limit=24)
    outs = items_out(db, [i for i, _ in pairs], user)
    return [ScoredItem(item=o, score=s) for o, (_, s) in zip(outs, pairs)]
