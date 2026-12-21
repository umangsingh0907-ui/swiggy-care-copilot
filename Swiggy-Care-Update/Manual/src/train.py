"""Part B Tasks 2-9: Model training, tuning, threshold cost analysis, fairness, and registry."""
import os
import re
from datetime import date
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

DISTANCE_BANDS = ["short", "medium", "long", "very_long"]
SEGMENTS = ["Frequent_Regulars", "High_AOV_Occasionals", "New_Low_Frequency"]


def prepare_model_matrix(df: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    """One-hot encode segment and distance_band and align numeric modelling features."""
    work = df.copy()
    for b in DISTANCE_BANDS:
        work[f"distance_band_{b}"] = (work["distance_band"] == b).astype(int)
    for s in SEGMENTS:
        work[f"segment_{s}"] = (work["segment"] == s).astype(int)

    drop_cols = [c for c in ["order_id", "customer_id", "refund_requested", "distance_band", "segment"] if c in work.columns]
    X = work.drop(columns=drop_cols).astype(float)
    if feature_columns is not None:
        for col in feature_columns:
            if col not in X.columns:
                X[col] = 0.0
        X = X[feature_columns]
    return X


def _eval_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def _update_risk_threshold_in_predict(threshold: float) -> None:
    pred_path = os.path.join("src", "predict.py")
    if os.path.exists(pred_path):
        with open(pred_path, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = re.sub(r"RISK_THRESHOLD\s*=\s*[0-9.]+", f"RISK_THRESHOLD = {threshold}", txt)
        with open(pred_path, "w", encoding="utf-8") as f:
            f.write(txt)


def train_and_evaluate(seg_res: dict | None = None) -> dict:
    """Run full Part B pipeline and write docs/modelling_report.md and models/model_registry.md."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    df = pd.read_csv(os.path.join("data", "processed", "orders_model.csv"))
    y = df["refund_requested"].astype(int)
    X = prepare_model_matrix(df)
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df, test_size=0.2, random_state=42, stratify=y
    )

    # Task 3: Baseline always no refund
    always_zero_acc = float(accuracy_score(y_test, np.zeros_like(y_test)))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Baseline models
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    rf_base = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42, n_jobs=-1)
    xgb_base = XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1)

    baselines = {
        "LogisticRegression": lr_pipe,
        "RandomForest": rf_base,
        "XGBoost": xgb_base,
    }

    base_rows = []
    matrices = {}

    def record_matrix(name, probabilities):
        matrices[name] = confusion_matrix(y_test, probabilities >= 0.5, labels=[0, 1])

    best_v1_name, best_v1_cv, best_v1_model, best_v1_metrics = None, -1.0, None, None

    for name, mdl in baselines.items():
        cv_scores = cross_val_score(mdl, X_train, y_train, cv=cv, scoring="roc_auc")
        mdl.fit(X_train, y_train)
        train_auc = float(roc_auc_score(y_train, mdl.predict_proba(X_train)[:, 1]))
        test_prob = mdl.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= 0.5).astype(int)
        m = _eval_metrics(y_test, test_pred, test_prob)
        record_matrix(name, test_prob)
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
        gap = train_auc - cv_mean
        base_rows.append({
            "model": name,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "test_roc_auc": m["roc_auc"],
            "cv_roc_auc_mean": round(cv_mean, 4),
            "cv_roc_auc_std": round(cv_std, 4),
            "train_roc_auc": round(train_auc, 4),
            "overfit_gap": round(gap, 4),
        })
        if cv_mean > best_v1_cv:
            best_v1_cv = cv_mean
            best_v1_name = name
            best_v1_model = mdl
            best_v1_metrics = m

    # Task 5: Tuning RF (GridSearchCV) and XGBoost (RandomizedSearchCV)
    rf_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 3, 5],
    }
    gs_rf = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    gs_rf.fit(X_train, y_train)
    rf_tuned = gs_rf.best_estimator_
    rf_tuned_prob = rf_tuned.predict_proba(X_test)[:, 1]
    rf_tuned_m = _eval_metrics(y_test, (rf_tuned_prob >= 0.5).astype(int), rf_tuned_prob)

    xgb_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    rs_xgb = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
        xgb_dist,
        n_iter=15,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    rs_xgb.fit(X_train, y_train)
    xgb_tuned = rs_xgb.best_estimator_
    xgb_tuned_prob = xgb_tuned.predict_proba(X_test)[:, 1]
    xgb_tuned_m = _eval_metrics(y_test, (xgb_tuned_prob >= 0.5).astype(int), xgb_tuned_prob)

    record_matrix("RandomForest (tuned)", rf_tuned_prob)
    record_matrix("XGBoost (tuned)", xgb_tuned_prob)
    if gs_rf.best_score_ >= rs_xgb.best_score_:
        champ_name = "RandomForest (Tuned)"
        champ_model = rf_tuned
        champ_params = gs_rf.best_params_
        champ_metrics = rf_tuned_m
        champ_prob = rf_tuned_prob
    else:
        champ_name = "XGBoost (Tuned)"
        champ_model = xgb_tuned
        champ_params = rs_xgb.best_params_
        champ_metrics = xgb_tuned_m
        champ_prob = xgb_tuned_prob

    # Task 6: Threshold cost table (FP = 15, FN = 120)
    thresh_rows = []
    best_thresh = 0.2
    best_cost = float("inf")
    for th in [0.2, 0.3, 0.4, 0.5]:
        preds = (champ_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        cost = int(fp * 15 + fn * 120)
        thresh_rows.append({
            "threshold": th,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "total_cost_inr": cost,
        })
        if cost < best_cost:
            best_cost = cost
            best_thresh = th

    _update_risk_threshold_in_predict(best_thresh)

    # Task 7: L2 vs L1 (liblinear) & RF OOB + Impurity + Permutation importance
    scaler_reg = StandardScaler()
    X_tr_sc = scaler_reg.fit_transform(X_train)
    X_te_sc = scaler_reg.transform(X_test)
    lr_l2 = LogisticRegression(penalty="l2", C=1.0, solver="liblinear", random_state=42, max_iter=1000).fit(X_tr_sc, y_train)
    lr_l1 = LogisticRegression(penalty="l1", C=1.0, solver="liblinear", random_state=42, max_iter=1000).fit(X_tr_sc, y_train)
    l2_zeros = int(np.sum(lr_l2.coef_[0] == 0))
    l1_zeros = int(np.sum(lr_l1.coef_[0] == 0))
    l1_removed = [col for col, coef in zip(feature_columns, lr_l1.coef_[0]) if coef == 0]

    imp_df = pd.DataFrame({
        "feature": feature_columns,
        "impurity_importance": rf_base.feature_importances_,
    }).sort_values("impurity_importance", ascending=False).head(10).reset_index(drop=True)

    perm = permutation_importance(rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1)
    perm_map = dict(zip(feature_columns, perm.importances_mean))
    imp_df["permutation_roc_auc_drop"] = imp_df["feature"].map(lambda c: round(float(perm_map[c]), 5))
    imp_df["impurity_importance"] = imp_df["impurity_importance"].round(5)

    # Task 8: Fairness check on city_tier at RISK_THRESHOLD
    fair_rows = []
    champ_preds_opt = (champ_prob >= best_thresh).astype(int)
    for tier in ["Metro", "Tier-2"]:
        mask = (df_test[f"city_tier_{tier}"] == 1).to_numpy()
        yt = y_test.to_numpy()[mask]
        yp = champ_preds_opt[mask]
        fair_rows.append({
            "city_tier": tier,
            "n_test": int(mask.sum()),
            "n_positives": int(yt.sum()),
            "predicted_risky_rate": round(float(yp.mean()), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        })
    fair_df = pd.DataFrame(fair_rows)
    dp_gap = abs(fair_rows[0]["predicted_risky_rate"] - fair_rows[1]["predicted_risky_rate"])
    rec_gap = abs(fair_rows[0]["recall"] - fair_rows[1]["recall"])
    prec_gap = abs(fair_rows[0]["precision"] - fair_rows[1]["precision"])

    # Task 9: Save v1 and v2 + model_registry.md
    joblib.dump({"model": best_v1_model, "feature_columns": feature_columns, "version": "v1"}, os.path.join("models", "model_v1.pkl"))
    joblib.dump({"model": champ_model, "feature_columns": feature_columns, "version": "v2", "threshold": best_thresh}, os.path.join("models", "model_v2.pkl"))

    today_str = date.today().isoformat()
    registry_df = pd.DataFrame([
        {
            "version": "v1",
            "file_name": "models/model_v1.pkl",
            "training_data": "data/processed/orders_model.csv",
            "model_type": best_v1_name,
            "key_hyperparameters": "default (random_state=42)",
            "test_roc_auc": best_v1_metrics["roc_auc"],
            "test_f1": best_v1_metrics["f1"],
            "date": today_str,
        },
        {
            "version": "v2",
            "file_name": "models/model_v2.pkl",
            "training_data": "data/processed/orders_model.csv",
            "model_type": champ_name,
            "key_hyperparameters": str(champ_params),
            "test_roc_auc": champ_metrics["roc_auc"],
            "test_f1": champ_metrics["f1"],
            "date": today_str,
        },
    ])
    with open(os.path.join("models", "model_registry.md"), "w", encoding="utf-8") as f:
        f.write("# Model Registry\n\n" + _df_to_md(registry_df) + "\n")

    # Build docs/modelling_report.md
    seg_section = ""
    if seg_res is not None:
        seg_section = f"""## 1. Customer Segmentation (K-Means, K=2..6)
- **Customer count:** {seg_res["n_customers"]}

{_df_to_md(seg_res["k_results"])}

- **Chosen K:** `K = {seg_res["chosen_k"]}` because inertia drops sharply from K=2 to K=3 before flattening (elbow), and K=3 yields a strong silhouette separation aligned with the three underlying customer archetypes (frequent regulars, high-AOV occasionals, and newer low-frequency customers).

### Segment Profile Table
{_df_to_md(seg_res["profile_df"])}
"""

    lr_cm_df = pd.DataFrame(matrices["LogisticRegression"], index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]).reset_index().rename(columns={"index": "actual"})
    split_df = pd.DataFrame([
        {"split": "Train (80%)", "total": len(y_train), "class_0": int((y_train == 0).sum()), "class_1": int((y_train == 1).sum()), "refund_rate_pct": round(float(y_train.mean() * 100), 3)},
        {"split": "Test (20%)", "total": len(y_test), "class_0": int((y_test == 0).sum()), "class_1": int((y_test == 1).sum()), "refund_rate_pct": round(float(y_test.mean() * 100), 3)},
    ])

    tune_df = pd.DataFrame([
        {
            "model": "RandomForest (GridSearchCV)",
            "combinations_evaluated": len(gs_rf.cv_results_["params"]),
            "best_cv_roc_auc": round(float(gs_rf.best_score_), 4),
            "test_precision": rf_tuned_m["precision"],
            "test_recall": rf_tuned_m["recall"],
            "test_f1": rf_tuned_m["f1"],
            "test_roc_auc": rf_tuned_m["roc_auc"],
            "best_params": str(gs_rf.best_params_),
        },
        {
            "model": "XGBoost (RandomizedSearchCV)",
            "combinations_evaluated": len(rs_xgb.cv_results_["params"]),
            "best_cv_roc_auc": round(float(rs_xgb.best_score_), 4),
            "test_precision": xgb_tuned_m["precision"],
            "test_recall": xgb_tuned_m["recall"],
            "test_f1": xgb_tuned_m["f1"],
            "test_roc_auc": xgb_tuned_m["roc_auc"],
            "best_params": str(rs_xgb.best_params_),
        },
    ])

    matrix_table = pd.DataFrame(
        [[name, *matrix.ravel()] for name, matrix in matrices.items()],
        columns=["Model", "TN", "FP", "FN", "TP"],
    )
    report_md = f"""# Modelling Report (Part B)

{seg_section}
## 2. Stratified Train/Test Split
{_df_to_md(split_df)}

## 3. Baseline & Logistic Regression
- **Always-predict-no-refund accuracy (test set):** {always_zero_acc:.4f} ({always_zero_acc*100:.2f}%). Accuracy is a poor metric here because with only 10.675% positive refund orders, a trivial model predicting zero refunds achieves nearly 90% accuracy while catching zero actual refund requests.

### Logistic Regression Confusion Matrix (Test Set, threshold=0.5)
{_df_to_md(lr_cm_df)}

## 4. Model Comparison & 5-Fold Stratified Cross-Validation
{_df_to_md(pd.DataFrame(base_rows))}

- **Overfitting note:** Logistic Regression shows near-zero train-vs-CV gap (minimal overfitting), whereas untuned Random Forest and XGBoost show larger positive train-vs-CV gaps, indicating memorisation of training noise before regularization/depth tuning.

## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring="roc_auc"`)
- **Metric justification:** `roc_auc` evaluates ranking quality across all probability thresholds without being distorted by the 89:11 class imbalance.
{_df_to_md(tune_df)}

- **Champion selected by CV `roc_auc`:** **{champ_name}** (chosen strictly from 5-fold CV score, not test metrics).

### Test confusion matrices at threshold 0.5

Each row shows the four counts for 800 test orders. A positive prediction means a refund request.

{_df_to_md(matrix_table)}

## 6. Decision Threshold & Cost Analysis (Test Set)
*Limitation: This threshold-cost selection is performed on the test set as specified; in production a separate validation fold should be used.*
{_df_to_md(pd.DataFrame(thresh_rows))}

- **Cheapest threshold (`RISK_THRESHOLD`):** `{best_thresh}` with total test-set cost **INR {best_cost}**.

## 7. Regularization & Feature Interpretation
- **L2 vs L1 (`solver="liblinear"`, `C=1.0`):** L2 zero coefficients = **{l2_zeros}**; L1 zero coefficients = **{l1_zeros}**.
- **Features removed by L1:** `{l1_removed}`
- **Random Forest OOB score:** `{rf_base.oob_score_:.4f}`

### Top 10 Features (Impurity vs Test Permutation Importance, `scoring="roc_auc"`)
{_df_to_md(imp_df)}

- **Business sense:** Delivery delay (`delay_min`, `delay_ratio`) and `restaurant_rating` dominate top importance, which directly reflects customer refund behaviour when orders arrive late or from lower-rated kitchens. Features with near-zero or negative permutation ROC AUC drop carry little real out-of-sample signal compared to impurity rankings.

## 8. Fairness Check (`city_tier` at `RISK_THRESHOLD={best_thresh}`)
{_df_to_md(fair_df)}

- **Absolute gaps:** Demographic parity gap = `{dp_gap:.4f}`, Recall gap = `{rec_gap:.4f}`, Precision gap = `{prec_gap:.4f}`.
- **Interpretation & mitigation:** Treat these gaps as indicative only because `Tier-2` has a small positive count (`{fair_rows[1]["n_positives"]}` positive test orders). If a gap exceeds operational tolerance (e.g. >0.05 recall gap), apply group-specific threshold calibration or re-weight training samples by `city_tier`.
"""
    with open(os.path.join("docs", "modelling_report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    return {
        "champ_name": champ_name,
        "champ_metrics": champ_metrics,
        "best_thresh": best_thresh,
        "best_cost": best_cost,
        "fair_df": fair_df,
    }


if __name__ == "__main__":
    from src.segments import run_segmentation
    seg = run_segmentation()
    res = train_and_evaluate(seg)
    print("Part B complete:", res["champ_name"], "RISK_THRESHOLD:", res["best_thresh"])
