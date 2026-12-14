"""Part B Task 1: Customer segmentation using K-Means for Swiggy Care Copilot."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def run_segmentation(
    features_path: str = os.path.join("data", "processed", "orders_features.csv"),
    chosen_k: int = 3,
) -> dict:
    """Build customer table, evaluate K=2..6, fit KMeans, and save orders_model.csv and segmenter.pkl."""
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df_feat = pd.read_csv(features_path)
    cust_df = (
        df_feat.groupby("customer_id", as_index=False)[SEG_COLS]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(cust_df[SEG_COLS])

    k_results = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x_scaled)
        k_results.append({
            "K": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette_score": round(float(silhouette_score(x_scaled, labels)), 4),
        })

    final_km = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    cust_df["cluster_id"] = final_km.fit_predict(x_scaled)

    # Name segments deterministically based on cluster means
    cluster_means = cust_df.groupby("cluster_id")[SEG_COLS].mean()
    segment_names = {}
    used = set()
    # Highest orders_last_90d -> Frequent_Value_Regulars
    freq_cid = int(cluster_means["orders_last_90d"].idxmax())
    segment_names[freq_cid] = "Frequent_Regulars"
    used.add(freq_cid)
    # Highest avg_order_value_inr among remaining -> High_AOV_Occasionals
    rem = cluster_means.drop(index=list(used))
    aov_cid = int(rem["avg_order_value_inr"].idxmax())
    segment_names[aov_cid] = "High_AOV_Occasionals"
    used.add(aov_cid)
    # Remaining -> New_Low_Frequency
    for cid in cluster_means.index:
        if int(cid) not in used:
            segment_names[int(cid)] = "New_Low_Frequency"

    cust_df["segment"] = cust_df["cluster_id"].map(segment_names)
    cust_map = cust_df[["customer_id", "segment"]].copy()
    cust_map.to_csv(os.path.join("data", "processed", "customer_segments.csv"), index=False)

    orders_model = df_feat.merge(cust_map, on="customer_id", how="left")
    orders_model.to_csv(os.path.join("data", "processed", "orders_model.csv"), index=False)

    joblib.dump(
        {"scaler": scaler, "kmeans": final_km, "segment_names": segment_names, "seg_cols": SEG_COLS},
        os.path.join("models", "segmenter.pkl"),
    )

    # Profile table
    cust_counts = cust_df.groupby("segment")["customer_id"].count().rename("n_customers")
    cust_means_named = cust_df.groupby("segment")[SEG_COLS].mean().round(2)
    ord_refund = orders_model.groupby("segment")["refund_requested"].mean().mul(100).round(2).rename("order_refund_rate_pct")
    profile_df = pd.concat([cust_counts, cust_means_named, ord_refund], axis=1).reset_index()

    return {
        "n_customers": len(cust_df),
        "k_results": pd.DataFrame(k_results),
        "chosen_k": chosen_k,
        "profile_df": profile_df,
    }


if __name__ == "__main__":
    res = run_segmentation()
    print("Customers:", res["n_customers"])
    print(res["k_results"])
    print(res["profile_df"])
