"""出品時の価格の提案（教師あり学習・回帰）。学習は ml/train_price.py。"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_DIR = Path(__file__).resolve().parent


@lru_cache
def _model():
    return joblib.load(_DIR / "price_model.joblib")


@lru_cache
def metrics() -> dict:
    return json.loads((_DIR / "price_metrics.json").read_text())


def suggest_price(text_en: str, category: str) -> dict:
    """提案価格と、目安の幅（交差検証で 3 割以内に入った割合を添える）を返す。"""
    log_price = float(_model().predict(pd.DataFrame({"text": [text_en], "category": [category]}))[0])
    price = float(np.exp(log_price))

    def round100(v: float) -> int:
        return max(300, int(round(v / 100) * 100))

    return {
        "price": round100(price),
        "low": round100(price * 0.75),
        "high": round100(price * 1.3),
        "model_mae": metrics()["mae_jpy"],
    }
