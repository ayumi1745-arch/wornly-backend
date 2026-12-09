"""デモ用の出品データと、スタイルの地図を作る。

1. デモ用の服の写真を Gemini に見せて、日本語のタイトル・説明と、英語の見た目の説明を作る
2. 英語の説明を埋め込み（ベクトル）にする
3. 教師なし学習：k-means でスタイルのまとまりを見つける（k はシルエット係数で選ぶ）
   PCA で 2 次元に縮めて「スタイルの地図」の座標にする
4. まとまりごとに、Gemini に名前を付けてもらう

使い方（backend の環境で動かす）:
  uv run python ml/build_index.py
途中で止まっても、説明済みのものは data/described.json に残るので続きから動く。
"""
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ai import GeminiClient  # noqa: E402
from app.ml.price import suggest_price  # noqa: E402

RAW = ROOT / "data" / "demo_items_raw.json"
CACHE = ROOT / "data" / "described.json"
SEED_OUT = ROOT / "app" / "seed" / "seed_items.json"
MAP_OUT = ROOT / "app" / "ml" / "style_map.json"


def fetch_jpeg(url: str) -> bytes:
    r = httpx.get(url, timeout=30, follow_redirects=True)
    r.raise_for_status()
    img = Image.open(io.BytesIO(r.content)).convert("RGB")
    img.thumbnail((640, 640))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=85)
    return out.getvalue()


def describe_all(ai: GeminiClient, raw: list[dict]) -> dict:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [r for r in raw if r["asin"] not in cache]
    print(f"説明済み {len(cache)} 件、これから {len(todo)} 件")

    def work(r: dict):
        for attempt in range(6):
            try:
                d = ai.describe_item(fetch_jpeg(r["image_url"]), "image/jpeg")
                return r["asin"], d.model_dump(mode="json")
            except Exception as e:  # noqa: BLE001
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    time.sleep(15 * (attempt + 1))  # 無料枠の回数上限：少し待って送り直す
                    continue
                print("  失敗:", r["asin"], type(e).__name__, str(e)[:120])
                return r["asin"], None
        print("  上限のため諦め:", r["asin"])
        return r["asin"], None

    with ThreadPoolExecutor(4) as pool:
        for n, (asin, d) in enumerate(pool.map(work, todo), 1):
            if d:
                cache[asin] = d
            if n % 25 == 0:
                CACHE.write_text(json.dumps(cache, ensure_ascii=False))
                print(f"  {n}/{len(todo)}")
    CACHE.write_text(json.dumps(cache, ensure_ascii=False))
    return cache


def main() -> None:
    ai = GeminiClient()
    raw = json.loads(RAW.read_text())
    described = describe_all(ai, raw)
    rows = [(r, described[r["asin"]]) for r in raw if r["asin"] in described]
    print(f"使う服 {len(rows)} 件")

    vecs = ai.embed([d["search_text_en"] for _, d in rows])

    # k-means：k を 6〜10 で試し、シルエット係数（まとまりの分かれ具合）が最も高い k を選ぶ
    scores = {}
    for k in range(6, 11):
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(vecs)
        scores[k] = float(silhouette_score(vecs, labels, metric="cosine"))
    best_k = max(scores, key=scores.get)
    km = KMeans(best_k, n_init=10, random_state=0).fit(vecs)
    labels = km.labels_
    centroids = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    print("シルエット係数:", {k: round(v, 3) for k, v in scores.items()}, "→ k =", best_k)

    pca = PCA(2, random_state=0).fit(vecs)
    xy = pca.transform(vecs)
    cxy = pca.transform(centroids)

    clusters = []
    for c in range(best_k):
        members = [rows[i][1] for i in np.where(labels == c)[0]]
        # 重心に近い順に 12 件を見せて名前を付けてもらう
        idx = np.where(labels == c)[0]
        near = idx[np.argsort(-(vecs[idx] @ centroids[c]))][:12]
        samples = [f"{rows[i][1]['title_ja']}（{'・'.join(rows[i][1]['style_tags_ja'])}）" for i in near]
        name = ai.name_cluster(samples, avoid=[c["name"] for c in clusters])
        clusters.append({"id": c, "name": name.name_ja, "description": name.description_ja,
                         "centroid": [round(float(v), 6) for v in centroids[c]],
                         "x": round(float(cxy[c][0]), 5), "y": round(float(cxy[c][1]), 5)})
        print(f"  {c}: {name.name_ja}（{len(members)} 件）{name.description_ja}")

    items = []
    for i, (r, d) in enumerate(rows):
        price = r["price_jpy"] or suggest_price(d["search_text_en"], d["category"])["price"]
        price = int(min(max(round(price * 0.6, -2), 500), 30000))  # 中古なので定価の 6 割ほど
        items.append({
            "title": d["title_ja"], "description": d["description_ja"], "category": d["category"],
            "price": price, "colors": d["colors_ja"], "style_tags": d["style_tags_ja"],
            "image_url": r["image_url"], "search_text": d["search_text_en"],
            "embedding": [round(float(v), 5) for v in vecs[i]], "cluster_id": int(labels[i]),
            "x": round(float(xy[i][0]), 5), "y": round(float(xy[i][1]), 5),
        })

    SEED_OUT.parent.mkdir(parents=True, exist_ok=True)
    SEED_OUT.write_text(json.dumps({"clusters": clusters, "items": items}, ensure_ascii=False))
    MAP_OUT.write_text(json.dumps({
        "mean": [round(float(v), 6) for v in pca.mean_],
        "components": [[round(float(v), 6) for v in row] for row in pca.components_],
        "metrics": {"k": best_k, "silhouette_by_k": scores, "n_items": len(items),
                    "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_]},
    }))
    print("書き出し:", SEED_OUT, MAP_OUT)


if __name__ == "__main__":
    main()
