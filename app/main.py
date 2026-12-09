"""Mitsuke（ミツケ）：スクショから好きなスタイルの服が見つかるフリマ。"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .db import Base, SessionLocal, engine
from .routers import auth, items, search, styles
from .seed import seed_if_empty

logger = logging.getLogger("mitsuke")


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        n = seed_if_empty(db)
        if n:
            logger.warning("デモ用の出品を %d 件入れました", n)
    yield


app = FastAPI(title="Mitsuke API", description="スクショから好きなスタイルの服が見つかるフリマ", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)
for r in (auth.router, items.router, search.router, styles.router):
    app.include_router(r)


@app.get("/health")
def health() -> dict:
    return {"ok": True}
