"""Wornly（ウォーンリー）：好きな雰囲気を、AI が覚えておくフリマ。"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .db import Base, SessionLocal, engine
from .routers import auth, items, search, shelf, styles
from .seed import migrate, resync_seed, seed_if_empty

logger = logging.getLogger("wornly")


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    migrate(engine)
    with SessionLocal() as db:
        n = seed_if_empty(db)
        if n:
            logger.warning("デモ用の出品を %d 件入れました", n)
        changed = resync_seed(db)
        if changed:
            logger.warning("デモ用の出品を新しいデータに入れ替えました：%s", changed)
    yield


app = FastAPI(title="Wornly API", description="好きな雰囲気を、AI が覚えておくフリマ", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    # 自分の Vercel プロジェクト（本番と、プレビューの wornly-xxxx.vercel.app）だけを許す
    allow_origin_regex=r"https://wornly(-[a-z0-9-]+)?\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)
for r in (auth.router, items.router, search.router, shelf.router, styles.router):
    app.include_router(r)


@app.get("/health")
def health() -> dict:
    return {"ok": True}
