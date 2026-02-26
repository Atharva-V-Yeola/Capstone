#!/usr/bin/env python3
"""
ACDM prototype pipeline based on the provided diagnostics article.

Weeks covered:
1) Feature engineering + clustering
2) Multi-label classification (RF + optional XGBoost)
3) Integration + correlation layer
4) Missing sensor handling + adaptation
5) Multi-dataset testing + comparison report
6) Documentation draft generation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        classification_report,
        f1_score,
        hamming_loss,
        mean_absolute_error,
        mean_squared_error,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except Exception as exc:
    raise SystemExit(
        "Missing required package(s). Install first:\n"
        "pip install pandas scikit-learn matplotlib numpy\n"
        f"Import error: {exc}"
    )

import matplotlib.pyplot as plt

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


ARTICLE_ISSUES = [
    "misfire_ignition",
    "rich_mixture",
    "lean_mixture",
    "egr_failure",
    "catalytic_converter_bad",
    "oil_pressure_low",
    "damper_degraded",
    "damper_failed",
    "engine_knocking",
    "cabin_drone",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vehicle ACDM prototype")
    parser.add_argument(
        "csv",
        type=str,
        nargs="?",
        help="Primary dataset CSV file path",
    )
    parser.add_argument(
        "--extra_csvs",
        type=str,
        default="",
        help="Comma-separated additional dataset paths for Week-5 evaluation",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs",
        help="Directory to save plots/reports",
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    return parser


def safe_div(a: pd.Series, b: pd.Series, eps: float = 1e-6) -> pd.Series:
    return a / (b + eps)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["temp_delta"] = data["engine_temp_celsius"] - data["ambient_temp_celsius"]
    data["rpm_per_mph"] = safe_div(data["engine_rpm"], data["vehicle_speed_mph"] + 1.0)
    data["oil_pressure_per_krpm"] = safe_div(data["oil_pressure_psi"], data["engine_rpm"] / 1000.0)
    data["oil_voltage_low_flag"] = (data["oil_sensor_voltage"] <= 1.0).astype(int)
    data["rich_index"] = (
        np.maximum(0.0, data["co_percent"] - 0.3)
        + np.maximum(0.0, data["hc_ppm"] - 150.0) / 100.0
        + np.maximum(0.0, 0.5 - data["o2_sensor_percent"])
    )
    data["lean_index"] = (
        np.maximum(0.0, data["o2_sensor_percent"] - 3.0)
        + np.maximum(0.0, data["nox_ppm"] - 1000.0) / 200.0
    )
    data["chassis_resonance_index"] = np.maximum(0.0, data["chassis_vibration_1_3hz"] - 1.0)
    data["nvh_noise_index"] = np.maximum(0.0, data["cabin_noise_db"] - 70.0)
    data["rpm_crank_diff"] = np.abs(data["engine_rpm"] - data["crankshaft_rpm"])
    return data


def create_multilabel_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert single-label dataset into weak multi-label targets using:
    1) original health_status
    2) article-based sensor rules
    """
    y = pd.DataFrame(0, index=df.index, columns=ARTICLE_ISSUES, dtype=int)

    if "health_status" in df.columns:
        for issue in ARTICLE_ISSUES:
            y[issue] = (df["health_status"] == issue).astype(int)

    rule_hits = {
        "misfire_ignition": (df["hc_ppm"] > 150) | (df["engine_vibration_freq_hz"] > df["engine_vibration_freq_hz"].quantile(0.9)),
        "rich_mixture": (df["co_percent"] > 0.3) | (df["o2_sensor_percent"] < 0.5),
        "lean_mixture": (df["o2_sensor_percent"] > 3.0) | (df["nox_ppm"] > 1000),
        "egr_failure": df["nox_ppm"] > 1000,
        "catalytic_converter_bad": (df["hc_ppm"] > 150) & (df["co_percent"] > 0.3),
        "oil_pressure_low": (df["oil_pressure_psi"] < 20) | (df["oil_sensor_voltage"] < 1.0),
        "damper_degraded": (df["chassis_vibration_1_3hz"] >= 1.2) & (df["chassis_vibration_1_3hz"] < 2.5),
        "damper_failed": df["chassis_vibration_1_3hz"] >= 2.5,
        "engine_knocking": df["knock_sensor_frequency_hz"] > df["knock_sensor_frequency_hz"].quantile(0.85),
        "cabin_drone": df["cabin_noise_db"] >= 80,
    }

    for issue, mask in rule_hits.items():
        y[issue] = np.maximum(y[issue].values, mask.astype(int).values)

    return y


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    categorical_cols = [c for c in ["make", "model"] if c in df.columns]
    numeric_cols = [
        c
        for c in [
            "year",
            "engine_rpm",
            "vehicle_speed_mph",
            "engine_temp_celsius",
            "ambient_temp_celsius",
            "o2_sensor_percent",
            "hc_ppm",
            "co_percent",
            "nox_ppm",
            "oil_pressure_psi",
            "oil_sensor_voltage",
            "chassis_vibration_1_3hz",
            "knock_sensor_frequency_hz",
            "engine_vibration_freq_hz",
            "cabin_noise_db",
            "wheel_speed_rpm",
            "crankshaft_rpm",
            "temp_delta",
            "rpm_per_mph",
            "oil_pressure_per_krpm",
            "oil_voltage_low_flag",
            "rich_index",
            "lean_index",
            "chassis_resonance_index",
            "nvh_noise_index",
            "rpm_crank_diff",
        ]
        if c in df.columns
    ]
    return numeric_cols, categorical_cols


def inject_missing_values(df: pd.DataFrame, cols: Sequence[str], frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    for col in cols:
        idx = rng.choice(n, size=max(1, int(frac * n)), replace=False)
        out.loc[out.index[idx], col] = np.nan
    return out


def make_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def week1_clustering(
    x_df: pd.DataFrame,
    numeric_cols: List[str],
    out_dir: Path,
    random_state: int,
) -> pd.Series:
    kmeans_data = x_df[numeric_cols].fillna(x_df[numeric_cols].median())
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(kmeans_data)

    kmeans = KMeans(n_clusters=4, random_state=random_state, n_init=20)
    clusters = kmeans.fit_predict(x_scaled)
    cluster_series = pd.Series(clusters, index=x_df.index, name="cluster_id")

    pca = PCA(n_components=2, random_state=random_state)
    pca_xy = pca.fit_transform(x_scaled)

    plt.figure(figsize=(9, 6))
    plt.scatter(pca_xy[:, 0], pca_xy[:, 1], c=clusters, s=14, cmap="tab10", alpha=0.8)
    plt.title("Week-1: Cluster Visualization (PCA 2D)")
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.tight_layout()
    plt.savefig(out_dir / "week1_clusters.png", dpi=150)
    plt.close()

    return cluster_series


def make_xgb_ovr(random_state: int) -> OneVsRestClassifier:
    xgb = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        tree_method="hist",
    )
    return OneVsRestClassifier(xgb)


def build_correlation_weights(train_df: pd.DataFrame, y_train: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    weights: Dict[str, Dict[str, float]] = {}
    sensor_cols = [
        c
        for c in [
            "o2_sensor_percent",
            "hc_ppm",
            "co_percent",
            "nox_ppm",
            "oil_pressure_psi",
            "oil_sensor_voltage",
            "chassis_vibration_1_3hz",
            "knock_sensor_frequency_hz",
            "engine_vibration_freq_hz",
            "cabin_noise_db",
        ]
        if c in train_df.columns
    ]
    for issue in y_train.columns:
        weights[issue] = {}
        y_vec = y_train[issue].astype(float)
        for sensor in sensor_cols:
            corr = np.corrcoef(train_df[sensor].fillna(train_df[sensor].median()), y_vec)[0, 1]
            if np.isnan(corr):
                corr = 0.0
            weights[issue][sensor] = float(corr)
    return weights


def rule_confidence(row: pd.Series, issue: str) -> float:
    if issue == "misfire_ignition":
        return float((row["hc_ppm"] > 150) or (row["engine_vibration_freq_hz"] > 70))
    if issue == "rich_mixture":
        return float((row["co_percent"] > 0.3) or (row["o2_sensor_percent"] < 0.5))
    if issue == "lean_mixture":
        return float((row["o2_sensor_percent"] > 3.0) or (row["nox_ppm"] > 1000))
    if issue == "egr_failure":
        return float(row["nox_ppm"] > 1000)
    if issue == "catalytic_converter_bad":
        return float((row["hc_ppm"] > 150) and (row["co_percent"] > 0.3))
    if issue == "oil_pressure_low":
        return float((row["oil_pressure_psi"] < 20) or (row["oil_sensor_voltage"] < 1.0))
    if issue == "damper_degraded":
        return float(1.2 <= row["chassis_vibration_1_3hz"] < 2.5)
    if issue == "damper_failed":
        return float(row["chassis_vibration_1_3hz"] >= 2.5)
    if issue == "engine_knocking":
        return float(row["knock_sensor_frequency_hz"] > 2200)
    if issue == "cabin_drone":
        return float(row["cabin_noise_db"] >= 80)
    return 0.0


def integrated_predict(
    x_df: pd.DataFrame,
    labels: Sequence[str],
    clf_pipeline: Pipeline,
    corr_weights: Dict[str, Dict[str, float]],
    threshold: float = 0.45,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model_probs = clf_pipeline.predict_proba(x_df)
    prob_df = pd.DataFrame(np.asarray(model_probs, dtype=np.float64), columns=labels, index=x_df.index)

    fused = prob_df.astype(np.float64).copy()
    for i, row in x_df.iterrows():
        for issue in labels:
            rc = rule_confidence(row, issue)
            sensor_corr_bonus = np.mean(np.abs(list(corr_weights[issue].values())))
            fused.at[i, issue] = float(
                0.72 * prob_df.loc[i, issue] + 0.2 * rc + 0.08 * sensor_corr_bonus
            )

    pred = (fused >= threshold).astype(int)
    return pred, fused


def evaluate_predictions(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> Dict[str, float]:
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }


def evaluate_dataset(
    df_raw: pd.DataFrame,
    out_dir: Path,
    random_state: int,
    tag: str,
) -> Dict[str, float]:
    df = add_engineered_features(df_raw)
    y = create_multilabel_targets(df)
    x = df.copy()
    x["cluster_id"] = week1_clustering(x, get_feature_columns(df)[0], out_dir, random_state)

    numeric_cols, categorical_cols = get_feature_columns(x)
    numeric_cols = [c for c in numeric_cols if c != "cluster_id"] + ["cluster_id"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=random_state, stratify=df_raw["health_status"]
    )

    sensor_cols_for_missing = [
        c
        for c in [
            "o2_sensor_percent",
            "hc_ppm",
            "co_percent",
            "nox_ppm",
            "oil_pressure_psi",
            "oil_sensor_voltage",
            "chassis_vibration_1_3hz",
            "knock_sensor_frequency_hz",
            "engine_vibration_freq_hz",
            "cabin_noise_db",
        ]
        if c in x_train.columns
    ]
    x_train_missing = inject_missing_values(x_train, sensor_cols_for_missing, frac=0.1, seed=random_state)

    preprocessor = make_preprocessor(numeric_cols, categorical_cols)
    rf_model = OneVsRestClassifier(
        RandomForestClassifier(
            n_estimators=350,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
    )
    rf_pipeline = Pipeline(steps=[("prep", preprocessor), ("model", rf_model)])
    rf_pipeline.fit(x_train_missing, y_train)

    use_xgb = HAS_XGBOOST
    if use_xgb:
        xgb_pipeline = Pipeline(steps=[("prep", preprocessor), ("model", make_xgb_ovr(random_state))])
        xgb_pipeline.fit(x_train_missing, y_train)
    else:
        xgb_pipeline = None

    corr_weights = build_correlation_weights(x_train_missing, y_train)
    y_pred_rf, y_score_rf = integrated_predict(x_test, y.columns, rf_pipeline, corr_weights)
    rf_metrics = evaluate_predictions(y_test, y_pred_rf)

    if xgb_pipeline is not None:
        y_pred_xgb, _ = integrated_predict(x_test, y.columns, xgb_pipeline, corr_weights)
        xgb_metrics = evaluate_predictions(y_test, y_pred_xgb)
    else:
        y_pred_xgb = y_pred_rf.copy()
        xgb_metrics = {"micro_f1": 0.0, "macro_f1": 0.0, "hamming_loss": 0.0}

    reg_target = df["fault_severity"].astype(float)
    x_train_r, x_test_r, y_train_r, y_test_r = train_test_split(
        x, reg_target, test_size=0.2, random_state=random_state
    )
    reg_pipeline = Pipeline(
        steps=[
            ("prep", make_preprocessor(numeric_cols, categorical_cols)),
            ("reg", MultiOutputRegressor(RandomForestRegressor(n_estimators=250, random_state=random_state, n_jobs=-1))),
        ]
    )
    reg_pipeline.fit(x_train_r, y_train_r.to_frame())
    reg_pred = reg_pipeline.predict(x_test_r).ravel()
    reg_mae = float(mean_absolute_error(y_test_r, reg_pred))
    reg_rmse = float(np.sqrt(mean_squared_error(y_test_r, reg_pred)))

    # Save outputs
    pred_frame = pd.DataFrame(index=x_test.index)
    pred_frame["predicted_issues"] = y_pred_rf.apply(
        lambda row: ";".join([lbl for lbl in y.columns if row[lbl] == 1]) or "normal",
        axis=1,
    )
    pred_frame["predicted_issue_count"] = y_pred_rf.sum(axis=1)
    pred_frame["predicted_fault_severity"] = reg_pred[: len(pred_frame)]
    pred_frame.to_csv(out_dir / f"{tag}_week2_3_predictions.csv", index=True)

    class_report = classification_report(y_test, y_pred_rf, target_names=list(y.columns), zero_division=0)
    with open(out_dir / f"{tag}_week2_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(class_report)

    summary = {
        "dataset_tag": tag,
        "rows": int(len(df)),
        "rf_micro_f1": rf_metrics["micro_f1"],
        "rf_macro_f1": rf_metrics["macro_f1"],
        "rf_hamming_loss": rf_metrics["hamming_loss"],
        "xgb_micro_f1": xgb_metrics["micro_f1"],
        "xgb_macro_f1": xgb_metrics["macro_f1"],
        "xgb_hamming_loss": xgb_metrics["hamming_loss"],
        "regression_mae": reg_mae,
        "regression_rmse": reg_rmse,
        "xgboost_used": bool(use_xgb),
    }
    with open(out_dir / f"{tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def build_week6_paper_draft(all_results: List[Dict[str, float]], out_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Research Paper Draft (Initial)")
    lines.append("")
    lines.append("## Title")
    lines.append("Article-Guided Adaptive Car Diagnostics Model (ACDM) for Multi-Issue Vehicle Health Inference")
    lines.append("")
    lines.append("## Abstract")
    lines.append(
        "We implement a rule-informed ML pipeline for vehicle diagnostics using gases, oil pressure, chassis vibration, and NVH signals. "
        "The system converts single-fault labels into multi-label targets using domain rules, then trains robust classifiers and a regression head."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("1. Week-1: Feature engineering and KMeans clustering with PCA visualization.")
    lines.append("2. Week-2: Multi-label classification using RandomForest and optional XGBoost (One-vs-Rest).")
    lines.append("3. Week-3: Correlation layer fuses model probabilities with rule confidence.")
    lines.append("4. Week-4: Missing-sensor adaptation via random missing injection + imputation.")
    lines.append("5. Week-5: Multi-dataset evaluation and comparison report.")
    lines.append("")
    lines.append("## Results Snapshot")
    for r in all_results:
        lines.append(
            f"- `{r['dataset_tag']}`: RF micro-F1={r['rf_micro_f1']:.4f}, "
            f"RF macro-F1={r['rf_macro_f1']:.4f}, MAE={r['regression_mae']:.4f}, RMSE={r['regression_rmse']:.4f}"
        )
    lines.append("")
    lines.append("## Conclusion")
    lines.append(
        "The prototype demonstrates practical multi-issue inference from incomplete data by combining article-based diagnostics rules with ML models."
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_arg_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_input = args.csv
    if not csv_input:
        csv_input = input("Enter input CSV file path: ").strip()
    if not csv_input:
        raise SystemExit("No CSV input provided.")

    primary_path = Path(csv_input)
    if primary_path.suffix.lower() != ".csv":
        raise SystemExit(f"Input must be a .csv file, got: {primary_path}")
    if not primary_path.exists():
        raise SystemExit(f"Dataset not found: {primary_path}")

    all_paths = [primary_path]
    if args.extra_csvs.strip():
        all_paths.extend([Path(p.strip()) for p in args.extra_csvs.split(",") if p.strip()])

    results: List[Dict[str, float]] = []
    for i, path in enumerate(all_paths):
        if path.suffix.lower() != ".csv":
            print(f"[WARN] Skipping non-CSV input: {path}")
            continue
        if not path.exists():
            print(f"[WARN] Skipping missing dataset: {path}")
            continue
        tag = "primary" if i == 0 else f"extra_{i}"
        df = pd.read_csv(path)
        summary = evaluate_dataset(df, out_dir=out_dir, random_state=args.random_state, tag=tag)
        results.append(summary)
        print(f"[INFO] Completed {tag}: {summary}")

    if not results:
        raise SystemExit("No valid datasets processed.")

    comparison_df = pd.DataFrame(results)
    comparison_df.to_csv(out_dir / "week5_accuracy_comparison.csv", index=False)
    build_week6_paper_draft(results, out_dir / "week6_paper_draft.md")

    print(f"[DONE] Outputs saved in: {out_dir.resolve()}")
    print("Key files:")
    print("- week1_clusters.png")
    print("- primary_week2_3_predictions.csv")
    print("- primary_week2_classification_report.txt")
    print("- week5_accuracy_comparison.csv")
    print("- week6_paper_draft.md")


if __name__ == "__main__":
    main()
