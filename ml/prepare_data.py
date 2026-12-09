"""Amazon Reviews 2023 (Amazon_Fashion) のメタデータから、
1. 価格予測モデルの学習データ（価格つきの服）
2. デモ用の出品データ（カテゴリが偏らないように選んだ服）
を作る。

使い方: uv run python ml/prepare_data.py
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "meta_fashion_head.jsonl"

# タイトルの単語から、アプリで使うカテゴリに対応づける
CATEGORY_WORDS = {
    "ワンピース": ["dress", "jumpsuit", "romper", "overalls"],
    "トップス": ["shirt", "t-shirt", "tee", "top", "blouse", "tank", "camisole"],
    "ニット・スウェット": ["sweater", "cardigan", "hoodie", "sweatshirt"],
    "アウター": ["jacket", "coat", "blazer", "vest"],
    "パンツ": ["pants", "jeans", "trousers", "shorts", "leggings"],
    "スカート": ["skirt"],
}
WORD_TO_CATEGORY = {w: c for c, ws in CATEGORY_WORDS.items() for w in ws}
CLOTHES = re.compile(r"\b(" + "|".join(sorted(WORD_TO_CATEGORY, key=len, reverse=True)) + r")\b", re.I)
EXCLUDE = re.compile(
    r"\b(socks?|necklace|earrings?|ring|bracelet|watch|wallet|bag|shoes?|sneakers?|boots?|sandals?|hat|cap|"
    r"costume|lingerie|bra|panties|underwear|swimsuit|bikini|mask|gloves?|scarf|belt|sunglasses|baby|toddler|"
    r"dog|pet|patch|charm|keychain|halloween|cosplay|sexy|men's|mens|boys?)\b",
    re.I,
)
USD_TO_JPY = 150


def category_of(title: str) -> str | None:
    m = CLOTHES.search(title)
    return WORD_TO_CATEGORY[m.group(1).lower()] if m else None


def main_image(row: dict) -> str | None:
    for img in row.get("images") or []:
        if img.get("variant") == "MAIN" and img.get("large"):
            return img["large"]
    return None


def main() -> None:
    random.seed(42)
    rows = [json.loads(line) for line in SRC.open()]
    clothes = []
    for r in rows:
        title = r.get("title") or ""
        cat = category_of(title)
        img = main_image(r)
        if not cat or not img or EXCLUDE.search(title):
            continue
        clothes.append({
            "asin": r["parent_asin"],
            "title_en": title,
            "category": cat,
            "image_url": img,
            "price_jpy": round(r["price"] * USD_TO_JPY, -1) if r.get("price") else None,
            "rating_number": r.get("rating_number") or 0,
        })

    # 1. 価格予測の学習データ（極端な値は外す）
    train = [c for c in clothes if c["price_jpy"] and 300 <= c["price_jpy"] <= 60000]
    (ROOT / "data" / "price_train.json").write_text(json.dumps(train, ensure_ascii=False, indent=1))

    # 2. デモ出品：カテゴリごとにレビュー数の多い順で選ぶ（写真がきれいなものが多い）
    by_cat = defaultdict(list)
    for c in clothes:
        by_cat[c["category"]].append(c)
    quota = {"ワンピース": 70, "トップス": 70, "ニット・スウェット": 45, "アウター": 40, "パンツ": 45, "スカート": 30}
    demo = []
    for cat, items in by_cat.items():
        items.sort(key=lambda x: x["rating_number"], reverse=True)
        demo += items[: quota[cat]]
    random.shuffle(demo)
    (ROOT / "data" / "demo_items_raw.json").write_text(json.dumps(demo, ensure_ascii=False, indent=1))

    print(f"服 {len(clothes)} 件 / 価格の学習データ {len(train)} 件 / デモ出品 {len(demo)} 件")
    for cat in quota:
        print(f"  {cat}: 全体 {len(by_cat[cat])} 件")


if __name__ == "__main__":
    main()
