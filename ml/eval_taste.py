"""好みモデルの自動の確かめ（設計 v3 の 7 章 3）。Gemini は呼ばない。

性格のはっきりした服（要素 2 つの組み合わせ）を出品から 10 着選んで「棚」にし、
同じ性格の残りの服が上位 8 件に何件入るか（precision@8）を、4 通りの方法で比べる。
  ① 今までの方法：棚の埋め込みの平均とのコサイン類似度
  ② 埋め込みだけ：β=0（要素を使わない）
  ③ 要素だけ：埋め込みの項を 0 にする
  ④ 両方：β を 0.25〜2 で変える
注意：正解を要素で決めているので、③④に有利。式の穴（要素が効いていない・効きすぎ）を見つけるための確かめで、
「当たる」ことの証明ではない。正解をスタイルの地図のまとまり（埋め込みで作ったもの）にした結果も並べる（こちらは①②に有利）。

使い方: uv run python ml/eval_taste.py   → data/eval_taste.json と標準出力
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.taste.engine import Piece, attr_weights, build_prior, score  # noqa: E402

SEED = ROOT / "app" / "seed" / "seed_items.json"
OUT = ROOT / "data" / "eval_taste.json"
SHELF_N, TOP_K, TRIALS = 10, 8, 20

PROFILES = [  # 要素 2 つの組み合わせ（在庫に 20 件以上あるものだけ使う）
    {"vividness": "achromatic", "sweet_edgy": "edgy"},
    {"vividness": "low", "fit": "loose"},
    {"sweet_edgy": "sweet", "pattern": "subtle"},
    {"formality": "polished", "vividness": "achromatic"},
    {"pattern": "bold", "vividness": "high"},
    {"formality": "lounge", "texture": "smooth"},
    {"sweet_edgy": "sweet", "skin": "revealing"},
    {"retro": "retro", "pattern": "bold"},
]


def main() -> None:
    data = json.loads(SEED.read_text())
    items = data["items"]
    cats = [i["category"] for i in items]
    attrs = [i["attrs"] for i in items]
    emb = np.array([i["embedding"] for i in items], dtype=np.float32)
    clusters = np.array([i["cluster_id"] for i in items])
    prior = build_prior(cats, attrs, emb)
    rng = np.random.default_rng(0)

    def run(shelf_idx: np.ndarray, truth: np.ndarray) -> dict[str, float]:
        rest = np.setdiff1d(np.arange(len(items)), shelf_idx)
        pieces = [Piece(cats[i], attrs[i], emb[i]) for i in shelf_idx]
        w = attr_weights(pieces, prior)
        res = {}
        mean = emb[shelf_idx].mean(axis=0)
        s_old = emb[rest] @ (mean / np.linalg.norm(mean))
        res["①平均"] = truth[rest[np.argsort(-s_old)[:TOP_K]]].mean()
        sub_c, sub_a, sub_e = [cats[i] for i in rest], [attrs[i] for i in rest], emb[rest]
        for beta in (0.0, 0.25, 0.5, 1.0, 2.0):
            s, _ = score(sub_c, sub_a, sub_e, pieces, prior, w, beta=beta)
            name = "②埋め込みだけ" if beta == 0 else f"④両方 β={beta}"
            res[name] = truth[rest[np.argsort(-s)[:TOP_K]]].mean()
        # ③ 要素だけ：近さの基準を極端に広げて、埋め込みの項をほぼ 0 にする
        flat = type(prior)(prior.counts, prior.ordinals, prior.cos_mean, 1e9)
        s, _ = score(sub_c, sub_a, sub_e, pieces, flat, w, beta=1.0)
        res["③要素だけ"] = truth[rest[np.argsort(-s)[:TOP_K]]].mean()
        res["_weights"] = w
        return res

    report = {"by_attributes": {}, "by_cluster": {}}
    for prof in PROFILES:
        truth = np.array([all(a.get(k) == v for k, v in prof.items()) for a in attrs], dtype=float)
        pool = np.where(truth == 1)[0]
        name = " × ".join(f"{k}={v}" for k, v in prof.items())
        if len(pool) < SHELF_N + TOP_K:
            print(f"（在庫 {len(pool)} 件で少ないので飛ばす）{name}")
            continue
        runs = [run(rng.choice(pool, SHELF_N, replace=False), truth) for _ in range(TRIALS)]
        keys = [k for k in runs[0] if not k.startswith("_")]
        report["by_attributes"][name] = {
            "n_pool": int(len(pool)), "base_rate": round(float(truth.mean()), 3),
            **{k: round(float(np.mean([r[k] for r in runs])), 3) for k in keys},
            "top_weights": sorted(runs[0]["_weights"].items(), key=lambda kv: -kv[1])[:4],
        }
    for c in sorted(set(clusters.tolist())):
        truth = (clusters == c).astype(float)
        pool = np.where(truth == 1)[0]
        if len(pool) < SHELF_N + TOP_K:
            continue
        runs = [run(rng.choice(pool, SHELF_N, replace=False), truth) for _ in range(TRIALS)]
        keys = [k for k in runs[0] if not k.startswith("_")]
        report["by_cluster"][str(c)] = {"n_pool": int(len(pool)),
                                       **{k: round(float(np.mean([r[k] for r in runs])), 3) for k in keys}}

    for part, rows in list(report.items()):
        if not rows:
            continue
        print(f"\n== 正解＝{'要素の組み合わせ' if part == 'by_attributes' else 'スタイルの地図のまとまり'}（precision@{TOP_K}、{TRIALS} 回の平均）")
        keys = [k for k in next(iter(rows.values())) if k[0] in "①②③④"]
        print("  " + " | ".join(keys))
        for name, r in rows.items():
            print(f"  {name}（在庫 {r['n_pool']}）: " + " | ".join(f"{r[k]:.2f}" for k in keys))
        avg = {k: round(float(np.mean([r[k] for r in rows.values()])), 3) for k in keys}
        report[part + "_mean"] = avg
        print("  平均: " + " | ".join(f"{k} {v:.2f}" for k, v in avg.items()))
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n書き出し:", OUT)


if __name__ == "__main__":
    main()
