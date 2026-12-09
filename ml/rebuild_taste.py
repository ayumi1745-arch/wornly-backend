"""出品データを好みモデル（設計 v3）の形に作り直す。

1. 出品の写真と商品名・説明文を Gemini に渡し、使えるか・種類・要素 10 個・英文を読む（read_item）
2. 使えないもの（服ではない・子ども服・特殊な服）を外す
3. 英文から服の種類の語を取り除いて埋め込み直す
4. 教師なし学習：k-means でスタイルのまとまりを作り直し（k はシルエット係数で選ぶ）、PCA で地図の座標、Gemini で名前

使い方（backend の環境で動かす）:
  uv run python ml/rebuild_taste.py
途中で止まっても、読み取り済みのものは data/taste_reads.json に残るので続きから動く。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

from build_index import CACHE as DESCRIBED, MAP_OUT, RAW, SEED_OUT, fetch_jpeg  # noqa: E402

from app.ai import GeminiClient  # noqa: E402
from app.ml.price import suggest_price  # noqa: E402
from app.taste.attributes import finalize  # noqa: E402
from app.taste.text import strip_garment_words  # noqa: E402

READS = ROOT / "data" / "taste_reads.json"
RPM = int(os.environ.get("REBUILD_RPM", "14"))  # 1 分あたりに送る回数（無料枠は 14、Vertex の有料枠なら 120）

def read_all(ai: GeminiClient, raw: list[dict], described: dict) -> dict:
    cache = json.loads(READS.read_text()) if READS.exists() else {}
    todo = [r for r in raw if r["asin"] in described and r["asin"] not in cache]
    print(f"読み取り済み {len(cache)} 件、これから {len(todo)} 件", flush=True)

    # 無料枠は 1 分あたりの回数に上限がある。並列にすると上限に当たって待ちが増えるので、間隔をあけて 1 件ずつ送る
    interval = 60 / RPM
    last = 0.0
    for n, r in enumerate(todo, 1):
        d = described[r["asin"]]
        for attempt in range(6):
            time.sleep(max(0.0, last + interval - time.time()))
            last = time.time()
            try:
                res = ai.read_item(fetch_jpeg(r["image_url"]), "image/jpeg", d["title_ja"], d["description_ja"])
                cache[r["asin"]] = res.model_dump(mode="json")
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if any(c in msg for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "ConnectError", "nodename")) or "Connect" in type(e).__name__:
                    print(f"  混み合い（{msg[:60]}）、{30 * (attempt + 1)} 秒待つ", flush=True)
                    time.sleep(30 * (attempt + 1))
                    continue
                print("  失敗:", r["asin"], type(e).__name__, msg[:120], flush=True)
                break
        if n % 10 == 0:
            READS.write_text(json.dumps(cache, ensure_ascii=False))
            print(f"  {n}/{len(todo)}", flush=True)
    READS.write_text(json.dumps(cache, ensure_ascii=False))
    return cache


def main() -> None:
    ai = GeminiClient()
    raw = json.loads(RAW.read_text())
    described = json.loads(DESCRIBED.read_text())
    reads = read_all(ai, raw, described)

    rows, dropped = [], {}
    for r in raw:
        rd = reads.get(r["asin"])
        if r["asin"] not in described or rd is None:
            continue
        if rd["usable"] != "ok":
            dropped[rd["usable"]] = dropped.get(rd["usable"], 0) + 1
            continue
        rows.append((r, described[r["asin"]], rd))
    print(f"使う服 {len(rows)} 件、外した服 {dropped}", flush=True)

    texts = [strip_garment_words(rd["search_text_en"]) for _, _, rd in rows]
    vecs = ai.embed(texts)

    scores = {}
    for k in range(6, 11):
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(vecs)
        scores[k] = float(silhouette_score(vecs, labels, metric="cosine"))
    best_k = max(scores, key=scores.get)
    km = KMeans(best_k, n_init=10, random_state=0).fit(vecs)
    labels = km.labels_
    centroids = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    print("シルエット係数:", {k: round(v, 3) for k, v in scores.items()}, "→ k =", best_k, flush=True)

    pca = PCA(2, random_state=0).fit(vecs)
    xy, cxy = pca.transform(vecs), pca.transform(centroids)

    clusters = []
    for c in range(best_k):
        idx = np.where(labels == c)[0]
        near = idx[np.argsort(-(vecs[idx] @ centroids[c]))][:12]
        samples = [f"{rows[i][1]['title_ja']}（{texts[i][:80]}）" for i in near]
        for attempt in range(6):
            try:
                name = ai.name_cluster(samples, avoid=[x["name"] for x in clusters])
                break
            except Exception:  # noqa: BLE001
                time.sleep(15 * (attempt + 1))
        clusters.append({"id": c, "name": name.name_ja, "description": name.description_ja,
                         "centroid": [round(float(v), 6) for v in centroids[c]],
                         "x": round(float(cxy[c][0]), 5), "y": round(float(cxy[c][1]), 5)})
        print(f"  {c}: {name.name_ja}（{len(idx)} 件）{name.description_ja}", flush=True)

    items = []
    for i, (r, d, rd) in enumerate(rows):
        category = rd["category"]
        price = r["price_jpy"] or suggest_price(texts[i], category)["price"]
        price = int(min(max(round(price * 0.6, -2), 500), 30000))
        items.append({
            "title": d["title_ja"], "description": d["description_ja"], "category": category,
            "price": price, "colors": d["colors_ja"], "style_tags": d["style_tags_ja"],
            "image_url": r["image_url"], "search_text": texts[i],
            "attrs": finalize(category, rd["attrs"]),
            "embedding": [round(float(v), 5) for v in vecs[i]], "cluster_id": int(labels[i]),
            "x": round(float(xy[i][0]), 5), "y": round(float(xy[i][1]), 5),
        })

    SEED_OUT.write_text(json.dumps({"version": "taste-v3", "clusters": clusters, "items": items},
                                   ensure_ascii=False))
    MAP_OUT.write_text(json.dumps({
        "mean": [round(float(v), 6) for v in pca.mean_],
        "components": [[round(float(v), 6) for v in row] for row in pca.components_],
        "metrics": {"k": best_k, "silhouette_by_k": scores, "n_items": len(items), "dropped": dropped,
                    "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_]},
    }))
    print("書き出し:", SEED_OUT, MAP_OUT, flush=True)


if __name__ == "__main__":
    main()
