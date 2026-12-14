"""Parts B & F: Single-order and batch refund-risk prediction."""
import os
import functools
import joblib
import pandas as pd
from src.features import build_features
from src.train import prepare_model_matrix

RISK_THRESHOLD = 0.2


@functools.lru_cache(maxsize=4)
def load_model(version: str = "v2") -> dict:
    """Load serialized model bundle ('v1' or 'v2') from models/."""
    path = os.path.join("models", f"model_{version}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


@functools.lru_cache(maxsize=1)
def _load_segments() -> dict:
    seg_path = os.path.join("data", "processed", "customer_segments.csv")
    if os.path.exists(seg_path):
        seg_df = pd.read_csv(seg_path)
        return dict(zip(seg_df["customer_id"], seg_df["segment"]))
    return {}


def _assign_segment(df: pd.DataFrame) -> pd.Series:
    seg_map = _load_segments()
    segments = df["customer_id"].map(seg_map)
    if segments.isna().any():
        seg_bundle_path = os.path.join("models", "segmenter.pkl")
        if os.path.exists(seg_bundle_path):
            bundle = joblib.load(seg_bundle_path)
            missing_mask = segments.isna()
            x_sub = bundle["scaler"].transform(df.loc[missing_mask, bundle["seg_cols"]])
            cids = bundle["kmeans"].predict(x_sub)
            segments.loc[missing_mask] = [bundle["segment_names"][int(c)] for c in cids]
        else:
            segments = segments.fillna("New_Low_Frequency")
    return segments


def predict_batch(input_csv: str | pd.DataFrame, output_csv: str | None = None, version: str = "v2") -> pd.DataFrame:
    """Predict refund risk probabilities and flags for a CSV file or DataFrame."""
    df = pd.read_csv(input_csv) if isinstance(input_csv, str) else input_csv.copy()
    feat = build_features(df)
    feat["segment"] = _assign_segment(df).values
    bundle = load_model(version)
    X = prepare_model_matrix(feat, feature_columns=bundle["feature_columns"])
    probs = bundle["model"].predict_proba(X)[:, 1]

    res = pd.DataFrame({
        "order_id": df["order_id"].values,
        "risk_probability": probs.astype(float),
        "is_high_risk": (probs >= RISK_THRESHOLD),
    })
    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        res.to_csv(output_csv, index=False)
    return res


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Predict refund risk probability for a single cleaned order dictionary."""
    df = pd.DataFrame([order_dict])
    res = predict_batch(df, output_csv=None, version=version)
    return float(res["risk_probability"].iloc[0])
