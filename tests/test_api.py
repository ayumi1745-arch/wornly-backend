"""API の単体テスト。Gemini は偽物に差し替え、DB は一時的な SQLite を使う。"""
import io
import json
import os
import tempfile

import numpy as np
import pytest

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["GEMINI_API_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

from app import seed  # noqa: E402
from app.ai import (Attrs, Category, Evidence, ItemDescription, OutfitAnalysis, OutfitPiece,  # noqa: E402
                    ShelfPieceRead, ShelfRead, Usable, Visibility, get_ai, normalize)
from app.main import app  # noqa: E402
from app.routers import items as items_router  # noqa: E402


class FakeAI:
    """文章の中の単語で決まるベクトルを返す。同じ単語を含む文ほど近くなる。"""

    words = ["white", "black", "dress", "shirt", "knit", "denim", "floral", "jacket"]

    def embed(self, texts, for_query=False):
        v = np.array([[t.lower().count(w) for w in self.words] for t in texts], dtype=np.float32) + 0.01
        return normalize(v)

    def describe_item(self, image, mime_type):
        return ItemDescription(title_ja="白いシャツ", description_ja="さらっとした白シャツです。",
                               category=Category("トップス"), colors_ja=["ホワイト"], style_tags_ja=["きれいめ"],
                               search_text_en="white cotton shirt with long sleeves")

    def analyze_outfit(self, image, mime_type):
        return OutfitAnalysis(summary_ja="黒のワンピース", pieces=[OutfitPiece(
            category=Category("ワンピース"), name_ja="黒いワンピース", colors_ja=["ブラック"],
            style_tags_ja=["モード"], search_text_en="black dress")])

    def read_shelf(self, image, mime_type):
        attrs = Attrs(vividness="achromatic", brightness="dark", pattern="solid", texture="smooth",
                      sweet_edgy="edgy", formality="casual", skin="some", retro="basic", fit="tight", length="short")
        ev = Evidence(sweet_edgy_ja="黒の硬い生地", texture_ja="なめらか", fit_ja="体に沿う")
        return ShelfRead(pieces=[
            ShelfPieceRead(usable=Usable.ok, category=Category("ワンピース"), visibility=Visibility.full,
                           evidence=ev, attrs=attrs, search_text_en="black sleek dress"),
            ShelfPieceRead(usable=Usable.not_clothing, category=Category("トップス"), visibility=Visibility.full,
                           evidence=ev, attrs=attrs, search_text_en="black leather bag"),
        ])


def _seed_file(path):
    dim = len(FakeAI.words)
    items = []
    for n, (text, cat) in enumerate([("black dress", "ワンピース"), ("white shirt", "トップス"),
                                     ("floral dress", "ワンピース"), ("denim jacket", "アウター")]):
        items.append({"title": f"商品{n}", "description": "説明", "category": cat, "price": 2000 + n * 1000,
                      "colors": [], "style_tags": [], "image_url": f"https://example.com/{n}.jpg",
                      "search_text": text, "embedding": FakeAI().embed([text])[0].tolist(),
                      "cluster_id": 0, "x": 0.0, "y": 0.0})
    path.write_text(json.dumps({"clusters": [{"id": 0, "name": "テスト", "description": "テスト用",
                                              "centroid": [1 / np.sqrt(dim)] * dim, "x": 0, "y": 0}],
                                "items": items}))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    f = tmp_path_factory.mktemp("seed") / "seed.json"
    _seed_file(f)
    seed.SEED_FILE = f
    items_router.project_2d = lambda vec: (0.0, 0.0)  # 本番の PCA は 768 次元なので差し替える
    app.dependency_overrides[get_ai] = lambda: FakeAI()
    with TestClient(app) as c:
        yield c


def _signup(client, email, name="テスト"):
    r = client.post("/auth/signup", json={"email": email, "name": name, "password": "password123"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _jpeg() -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (20, 20), "white").save(buf, "JPEG")
    return buf.getvalue()


def test_seeded_items_are_listed(client):
    r = client.get("/items")
    assert r.status_code == 200
    assert len(r.json()) == 4


def test_signup_login_and_me(client):
    _signup(client, "a@example.com")
    assert client.post("/auth/signup", json={"email": "a@example.com", "name": "x", "password": "password123"}
                       ).status_code == 409
    assert client.post("/auth/login", json={"email": "a@example.com", "password": "wrong-pass"}).status_code == 401
    r = client.post("/auth/login", json={"email": "A@example.com", "password": "password123"})
    token = r.json()["token"]
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).json()["email"] == "a@example.com"
    assert client.get("/auth/me").status_code == 401


def test_draft_then_list_item(client, monkeypatch):
    h = _signup(client, "seller@example.com")
    r = client.post("/items/draft", headers=h, files={"file": ("s.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    draft = r.json()
    assert draft["category"] == "トップス" and draft["price"]["price"] >= 300
    body = {k: draft[k] for k in ("title", "description", "category", "colors", "style_tags", "search_text")}
    r = client.post("/items", headers=h, json={**body, "price": 3000, "image_id": draft["image_id"]})
    assert r.status_code == 201, r.text
    assert r.json()["cluster"]["name"] == "テスト"
    assert client.get(r.json()["image_url"]).headers["content-type"] == "image/jpeg"


def test_purchase_rules(client):
    seller = _signup(client, "s2@example.com")
    buyer = _signup(client, "b2@example.com")
    other = _signup(client, "o2@example.com")
    draft = client.post("/items/draft", headers=seller, files={"file": ("s.jpg", _jpeg(), "image/jpeg")}).json()
    body = {k: draft[k] for k in ("title", "description", "category", "colors", "style_tags", "search_text")}
    item = client.post("/items", headers=seller, json={**body, "price": 1500, "image_id": draft["image_id"]}).json()

    assert client.post(f"/items/{item['id']}/purchase", headers=seller).status_code == 400
    assert client.post(f"/items/{item['id']}/purchase").status_code == 401
    r = client.post(f"/items/{item['id']}/purchase", headers=buyer)
    assert r.status_code == 201 and r.json()["item"]["status"] == "sold"
    assert client.post(f"/items/{item['id']}/purchase", headers=other).status_code == 409
    assert [p["item"]["id"] for p in client.get("/me/purchases", headers=buyer).json()] == [item["id"]]


def test_image_search_finds_similar_dress(client):
    r = client.post("/search/image", files={"file": ("x.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    top = r.json()["pieces"][0]["results"][0]["item"]
    assert top["title"] == "商品0"  # black dress


def test_like_toggle(client):
    h = _signup(client, "liker@example.com")
    assert client.post("/items/1/like", headers=h).json()["liked"] is True
    assert client.post("/items/1/like", headers=h).json()["like_count"] == 0


def test_rejects_non_image(client):
    h = _signup(client, "bad@example.com")
    r = client.post("/items/draft", headers=h, files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_recommendations_follow_likes(client):
    h = _signup(client, "rec@example.com")
    cold = client.get("/recommendations", headers=h).json()
    assert cold["personalized"] is False and len(cold["items"]) > 0
    # 黒いワンピース（商品0）にいいねすると、ワンピースが上に来る
    dress = next(i for i in client.get("/items").json() if i["title"] == "商品0")
    client.post(f"/items/{dress['id']}/like", headers=h)
    rec = client.get("/recommendations", headers=h).json()
    assert rec["personalized"] is True
    assert dress["id"] not in [r["item"]["id"] for r in rec["items"]]
    assert rec["items"][0]["item"]["category"] == "ワンピース"


def test_shelf_drives_recommendations(client):
    h = _signup(client, "shelf@example.com")
    before = client.get("/recommendations", headers=h).json()
    assert before["personalized"] is False
    r = client.post("/shelf", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}, headers=h)
    assert r.status_code == 201, r.text
    shot = r.json()
    assert shot["status"] == "ok" and [p["category"] for p in shot["pieces"]] == ["ワンピース"]  # バッグは外れる
    assert shot["thumb"].startswith("data:image/jpeg;base64,")
    rec = client.get("/recommendations", headers=h).json()
    assert rec["personalized"] is True
    assert rec["items"][0]["item"]["title"] == "商品0"  # black dress
    # 棚は本人にしか見えない
    other = _signup(client, "other-shelf@example.com")
    assert client.get("/shelf", headers=other).json() == []
    assert client.delete(f"/shelf/{shot['id']}", headers=other).status_code == 404
    assert client.delete(f"/shelf/{shot['id']}", headers=h).status_code == 204
    assert client.get("/recommendations", headers=h).json()["personalized"] is False
