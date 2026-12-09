"""出品時の「この値段なら売れそう」を出す価格予測モデルを学習する（教師あり学習・回帰）。

入力: 商品の英語の説明文（タイトル）とカテゴリ
出力: 価格（円）。価格は右に裾が長いので log を取って学習する

使い方: uv run python ml/train_price.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "app" / "ml" / "price_model.joblib"


def build_pipeline() -> Pipeline:
    features = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"), "text"),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["category"]),
    ])
    return Pipeline([("features", features), ("model", Ridge())])


def main() -> None:
    import pandas as pd

    rows = json.loads((ROOT / "data" / "price_train.json").read_text())
    df = pd.DataFrame({"text": [r["title_en"] for r in rows], "category": [r["category"] for r in rows]})
    y = np.log(np.array([r["price_jpy"] for r in rows]))

    search = GridSearchCV(build_pipeline(), {"model__alpha": [0.3, 1, 3, 10]}, cv=5,
                          scoring="neg_mean_absolute_error")
    search.fit(df, y)
    best = search.best_estimator_

    cv = KFold(5, shuffle=True, random_state=0)
    pred = np.exp(cross_val_predict(best, df, y, cv=cv))
    true = np.exp(y)
    mae = np.mean(np.abs(pred - true))
    baseline = np.mean(np.abs(np.median(true) - true))
    within_30 = np.mean(np.abs(pred - true) / true <= 0.3)

    best.fit(df, y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, OUT)
    metrics = {
        "n_train": len(rows), "alpha": search.best_params_["model__alpha"],
        "mae_jpy": round(float(mae)), "baseline_mae_jpy": round(float(baseline)),
        "within_30pct": round(float(within_30), 3),
    }
    (OUT.parent / "price_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1))
    print(metrics)


if __name__ == "__main__":
    main()
