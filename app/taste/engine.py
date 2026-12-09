"""好みの重みを出し、出品に点を付けて並べる。Gemini は呼ばない（numpy だけ）。

用語
- 棚の服（Piece）: 棚のスクショに写っていた服 1 着、または、いいね・購入した出品
- ふつうの分布: 出品全体の分布を、棚の服の種類の割合で混ぜたもの
- 要素の重み w_a: 棚の服の間で、その要素が「偶然以上に」そろっている度合い（0〜上限。上限は attributes.py）

点 = 棚の服との近さの上位 2 つの平均
近さ sim(i, j) = z(cos(e_i, e_j)) + BETA × Σ_a w_a × 一致_a(i, j)
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .attributes import ATTRS, UNKNOWN, Attr

BETA = 1.0            # 要素の一致をどれだけ効かせるか（ml/eval_taste.py で決めた。data/eval_taste.json）
SMOOTH_M = 3.0        # 棚の分布を「ふつう」に寄せる強さ
CHANCE_Q = 90         # 偶然の偏りとして差し引くパーセンタイル
CHANCE_DRAWS = 200
MIN_KNOWN = 3         # 値が分かる棚の服がこれ未満の要素は重み 0
NEAR_DUP_COS = 0.92   # 選んだ服とこれ以上似ている服は並べない
TOP_K = 2


@dataclass
class Piece:
    category: str
    attrs: dict[str, str]
    embedding: np.ndarray
    weight: float = 1.0


@dataclass
class Prior:
    """出品全体から作る基準（出品が変わったら作り直す）。"""
    # 種類ごと・要素ごとの値の出現数（順番のない要素用）
    counts: dict[str, dict[str, Counter]]
    # 種類ごと・要素ごとの値の番号のリスト（順番のある要素用）
    ordinals: dict[str, dict[str, list[int]]]
    cos_mean: float
    cos_std: float


def _value_index(attr: Attr, value: str | None) -> int | None:
    if value is None or value == UNKNOWN or value not in attr.values:
        return None
    return attr.values.index(value)


def build_prior(categories: list[str], attrs_list: list[dict[str, str]], embeddings: np.ndarray) -> Prior:
    counts: dict[str, dict[str, Counter]] = {}
    ordinals: dict[str, dict[str, list[int]]] = {}
    for cat, attrs in zip(categories, attrs_list):
        for a in ATTRS:
            k = _value_index(a, attrs.get(a.key))
            if k is None:
                continue
            if a.ordered:
                ordinals.setdefault(cat, {}).setdefault(a.key, []).append(k)
            else:
                counts.setdefault(cat, {}).setdefault(a.key, Counter())[k] += 1
    if len(embeddings) > 1:
        sims = embeddings @ embeddings.T
        off = sims[~np.eye(len(embeddings), dtype=bool)]
        cos_mean, cos_std = float(off.mean()), float(off.std() or 1.0)
    else:
        cos_mean, cos_std = 0.0, 1.0
    return Prior(counts=counts, ordinals=ordinals, cos_mean=cos_mean, cos_std=cos_std)


# ---------- 要素の重み ----------

def _base_dist(attr: Attr, prior: Prior, cat_mix: dict[str, float]) -> np.ndarray:
    """順番のない要素の「ふつうの分布」：種類ごとの分布を、棚の種類の割合で混ぜる（+0.5 でならす）。"""
    k = len(attr.values)
    total_counts = sum((prior.counts.get(c, {}).get(attr.key, Counter()) for c in prior.counts), Counter())
    dist = np.zeros(k)
    for cat, share in cat_mix.items():
        c = prior.counts.get(cat, {}).get(attr.key) or total_counts
        v = np.array([c.get(i, 0) for i in range(k)], dtype=float) + 0.5
        dist += share * v / v.sum()
    if dist.sum() == 0:
        dist = np.ones(k)
    return dist / dist.sum()


def _kl_stat(idx: list[int], w: list[float], base: np.ndarray) -> float:
    k = len(base)
    cnt = np.zeros(k)
    for i, wt in zip(idx, w):
        cnt[i] += wt
    n = cnt.sum()
    p = (cnt + SMOOTH_M * base) / (n + SMOOTH_M)
    return float(np.sum(p * np.log(p / base)))


def _base_ordinals(attr: Attr, prior: Prior, cats: list[str]) -> dict[str, np.ndarray]:
    allv = [v for c in prior.ordinals.values() for v in c.get(attr.key, [])]
    out = {}
    for c in set(cats):
        vals = prior.ordinals.get(c, {}).get(attr.key) or allv
        out[c] = np.array(vals or [0], dtype=float)
    return out


def _spread_stat(values: list[int], cats: list[str], w: list[float], attr: Attr,
                 base_var: float) -> float:
    """1 − 棚の分散 / ふつうの分散。種類ごとに比べる要素は、種類ごとの平均からのずれで測る。"""
    v = np.array(values, dtype=float)
    wt = np.array(w, dtype=float)
    if attr.per_category:
        dev = np.zeros_like(v)
        for c in set(cats):
            m = np.array([x == c for x in cats])
            dev[m] = v[m] - np.average(v[m], weights=wt[m])
        var = np.average(dev ** 2, weights=wt) * len(v) / max(len(v) - 1, 1)
    else:
        mean = np.average(v, weights=wt)
        var = np.average((v - mean) ** 2, weights=wt) * len(v) / max(len(v) - 1, 1)
    return 1.0 - var / base_var if base_var > 0 else 0.0


def attr_weights(pieces: list[Piece], prior: Prior, seed: int = 0) -> dict[str, float]:
    """棚の服の間で偶然以上にそろっている要素ほど大きい重み（0〜1）。"""
    rng = np.random.default_rng(seed)
    n_all = sum(p.weight for p in pieces) or 1.0
    cat_mix: dict[str, float] = {}
    for p in pieces:
        cat_mix[p.category] = cat_mix.get(p.category, 0) + p.weight / n_all
    weights: dict[str, float] = {}
    for a in ATTRS:
        known = [(p, _value_index(a, p.attrs.get(a.key))) for p in pieces]
        known = [(p, k) for p, k in known if k is not None]
        if len(known) < MIN_KNOWN:
            weights[a.key] = 0.0
            continue
        idx = [k for _, k in known]
        wts = [p.weight for p, _ in known]
        cats = [p.category for p, _ in known]
        if not a.ordered:
            base = _base_dist(a, prior, cat_mix)
            stat = _kl_stat(idx, wts, base)
            sims = [_kl_stat(list(rng.choice(len(base), size=len(idx), p=base)), wts, base)
                    for _ in range(CHANCE_DRAWS)]
        else:
            base_vals = _base_ordinals(a, prior, cats)
            if a.per_category:
                base_var = float(np.mean([np.var(base_vals[c], ddof=1) if len(base_vals[c]) > 1 else 0
                                          for c in cats]))
            else:
                pooled = np.concatenate([base_vals[c] for c in cats])
                base_var = float(np.var(pooled, ddof=1)) if len(pooled) > 1 else 0.0
            stat = _spread_stat(idx, cats, wts, a, base_var)
            sims = [_spread_stat([int(rng.choice(base_vals[c])) for c in cats], cats, wts, a, base_var)
                    for _ in range(CHANCE_DRAWS)]
        chance = float(np.percentile(sims, CHANCE_Q))
        weights[a.key] = float(np.clip(stat - chance, 0.0, a.cap))
    return weights


# ---------- 点の付け方 ----------

def _match_matrix(cand_cats: list[str], cand_attrs: list[dict[str, str]],
                  pieces: list[Piece], weights: dict[str, float]) -> np.ndarray:
    n, m = len(cand_attrs), len(pieces)
    out = np.zeros((n, m))
    same_cat = np.array([[c == p.category for p in pieces] for c in cand_cats])
    for a in ATTRS:
        w = weights.get(a.key, 0.0)
        if w <= 0:
            continue
        ci = np.array([_value_index(a, x.get(a.key)) if _value_index(a, x.get(a.key)) is not None else -1
                       for x in cand_attrs])[:, None]
        pj = np.array([_value_index(a, p.attrs.get(a.key)) if _value_index(a, p.attrs.get(a.key)) is not None
                       else -1 for p in pieces])[None, :]
        known = (ci >= 0) & (pj >= 0)
        if a.ordered:
            match = 1.0 - np.abs(ci - pj) / max(len(a.values) - 1, 1)
        else:
            match = (ci == pj).astype(float)
            seasonal = {a.values.index(v) for v in a.seasonal}
            if seasonal:
                half = np.isin(pj, list(seasonal)) & (ci == pj)
                match = np.where(half, 0.5, match)
        match = np.where(known, match, 0.0)
        if a.per_category:
            match = np.where(same_cat, match, 0.0)
        out += w * match
    return out


def score(cand_cats: list[str], cand_attrs: list[dict[str, str]], cand_emb: np.ndarray,
          pieces: list[Piece], prior: Prior, weights: dict[str, float] | None = None,
          beta: float = BETA) -> tuple[np.ndarray, np.ndarray]:
    """出品ごとの点（上位 2 つの平均）と、棚のどれか 1 着との近さの最大値（外し枠用）を返す。"""
    if weights is None:
        weights = attr_weights(pieces, prior)
    shelf_emb = np.array([p.embedding for p in pieces], dtype=np.float32)
    zc = (cand_emb @ shelf_emb.T - prior.cos_mean) / prior.cos_std
    sim = zc + beta * _match_matrix(cand_cats, cand_attrs, pieces, weights)
    k = min(TOP_K, sim.shape[1])
    top = -np.sort(-sim, axis=1)[:, :k]
    return top.mean(axis=1), sim.max(axis=1)


def rank(cand_cats: list[str], cand_emb: np.ndarray, scores: np.ndarray, best_single: np.ndarray,
         pieces: list[Piece], limit: int = 12, wildcard: bool = True) -> list[int]:
    """種類ごとの枠（棚の種類の割合）に点の高い順に入れる。似すぎた服は飛ばす。1 枠は外し枠。"""
    n_main = limit - 1 if wildcard and limit > 2 else limit
    shelf_cats = Counter()
    for p in pieces:
        shelf_cats[p.category] += p.weight
    total = sum(shelf_cats.values())
    raw = {c: n_main * w / total for c, w in shelf_cats.items()}
    quota = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: -(raw[c] - quota[c]))[: n_main - sum(quota.values())]:
        quota[c] += 1

    chosen: list[int] = []

    def ok(i: int) -> bool:
        return i not in chosen and all(float(cand_emb[i] @ cand_emb[j]) < NEAR_DUP_COS for j in chosen)

    order = list(np.argsort(-scores))
    for c, q in quota.items():
        for i in order:
            if q <= 0:
                break
            if cand_cats[i] == c and ok(i):
                chosen.append(i)
                q -= 1
    for i in order:  # 枠が埋まらなかった分は種類を問わず
        if len(chosen) >= n_main:
            break
        if ok(i):
            chosen.append(i)
    if wildcard and limit > 2:
        for i in np.argsort(-best_single):
            if ok(int(i)):
                chosen.append(int(i))
                break
    chosen_sorted = sorted(chosen[:n_main], key=lambda i: -scores[i]) + chosen[n_main:]
    return chosen_sorted[:limit]
