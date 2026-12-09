"""好みモデル（app/taste/engine.py）のテスト。Gemini は使わない。"""
import numpy as np

from app.taste.engine import Piece, attr_weights, build_prior, rank, score

rng = np.random.default_rng(1)
TEX = ["smooth", "glossy", "textured", "fuzzy", "crisp"]
SWEET = ["sweet", "neutral", "edgy"]
CATS = ["トップス", "スカート", "パンツ"]


def _unit(v):
    return v / np.linalg.norm(v)


def _catalog(n=300):
    cats = [CATS[i % 3] for i in range(n)]
    attrs = [{"texture": TEX[rng.integers(5)], "sweet_edgy": SWEET[rng.integers(3)],
              "vividness": ["achromatic", "low", "deep", "high"][rng.integers(4)]} for _ in range(n)]
    emb = np.array([_unit(rng.normal(size=16)) for _ in range(n)], dtype=np.float32)
    return cats, attrs, emb


def test_random_shelf_gets_small_weights():
    cats, attrs, emb = _catalog()
    prior = build_prior(cats, attrs, emb)
    shelf = [Piece(cats[i], attrs[i], emb[i]) for i in rng.choice(300, 10, replace=False)]
    w = attr_weights(shelf, prior)
    assert max(w.values()) < 0.3  # 偶然のそろい方は差し引かれる


def test_consistent_attribute_gets_weight_and_drives_ranking():
    cats, attrs, emb = _catalog()
    prior = build_prior(cats, attrs, emb)
    shelf = [Piece("トップス", {"vividness": "low", "sweet_edgy": SWEET[i % 3]}, emb[i]) for i in range(10)]
    w = attr_weights(shelf, prior)
    assert w["vividness"] > 0.3
    assert w["sweet_edgy"] < w["vividness"]
    def share(beta):
        s, _ = score(cats, attrs, emb, shelf, prior, w, beta=beta)
        return np.mean([attrs[i]["vividness"] == "low" for i in np.argsort(-s)[:20]])
    # 埋め込みが無関係な乱数でも、β を上げるほど「鮮やかさが低い」服が上に来る（ふつうは 1/4）
    assert share(0.0) < share(2.0) <= share(4.0)
    assert share(4.0) > 0.6


def test_rank_respects_category_mix_and_wildcard():
    cats, attrs, emb = _catalog()
    prior = build_prior(cats, attrs, emb)
    shelf = [Piece("スカート", attrs[i], emb[i]) for i in range(1, 30, 3)][:6] + \
            [Piece("トップス", attrs[i], emb[i]) for i in range(0, 30, 3)][:3]
    s, best = score(cats, attrs, emb, shelf, prior)
    picked = rank(cats, emb, s, best, shelf, limit=10)
    assert len(picked) == 10 and len(set(picked)) == 10
    main = [cats[i] for i in picked[:9]]
    assert main.count("スカート") == 6 and main.count("トップス") == 3
