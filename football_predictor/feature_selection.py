# -*- coding: utf-8 -*-
"""
===============================================================================
主胜模型 · 特征筛选工具
===============================================================================

用途：
    对比“基础特征模型”和“增强特征模型”的 AUC，
    输出增强特征的重要性排序，
    再用筛选后的有效特征重新训练一次模型。

运行方式：
    python feature_selection.py

输出：
    outputs/feature_selection/feature_importance.csv
    outputs/feature_selection/feature_importance.png
    outputs/feature_selection/feature_selection_summary.csv

注意：
    这里不会把 home_score / away_score / result 当成输入特征。
    因为这些是赛后结果，放进模型会造成严重数据泄露。
===============================================================================
"""

import os
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data_utils import basic_data_clean, compute_implied_probabilities, split_train_test_by_time

warnings.filterwarnings("ignore")


ENHANCED_DATA = "data/processed/matches_with_features.csv"
RAW_DATA = "data/raw/matches.csv"
OUTPUT_DIR = "outputs/feature_selection"
os.makedirs(OUTPUT_DIR, exist_ok=True)


BASE_FEATURES = [
    "home_odds",
    "draw_odds",
    "away_odds",
    "h_implied",
    "d_implied",
    "a_implied",
]

ENHANCED_FEATURES = [
    "home_recent_win_rate",
    "home_recent_goals",
    "home_recent_conceded",
    "away_recent_win_rate",
    "away_recent_goals",
    "away_recent_conceded",
    "h2h_home_win_rate",
    "h2h_avg_goal_diff",
    "home_league_rank",
    "away_league_rank",
    "rank_diff",
    "home_motivation",
    "away_motivation",
]


def add_basic_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    补齐建模需要的基础列。
    """
    df = basic_data_clean(df)

    df["target"] = (df["result"] == 1).astype(int)
    df = compute_implied_probabilities(df)

    return df


def load_and_split_data(file_path: str, use_enhanced_features: bool = True):
    """
    加载数据，并按时间拆分训练集和测试集。

    这里使用固定日期切分：
        2025-01-01 之前训练
        2025-01-01 及之后测试
    """
    df = pd.read_csv(file_path, parse_dates=["date"], encoding="utf-8-sig")
    df = add_basic_columns(df)

    features = BASE_FEATURES.copy()
    if use_enhanced_features:
        features.extend([col for col in ENHANCED_FEATURES if col in df.columns])

    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"{file_path} 缺少特征列：{missing}")

    train_df, test_df = split_train_test_by_time(df, split_date="2025-01-01")

    if train_df.empty or test_df.empty:
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

    X_train = train_df[features].copy().fillna(0)
    y_train = train_df["target"]
    X_test = test_df[features].copy().fillna(0)
    y_test = test_df["target"]

    return X_train, X_test, y_train, y_test, features


def train_lightgbm(X_train, y_train, X_test, y_test):
    """
    训练 LightGBM 并返回模型和 AUC。

    使用 LGBMClassifier，避免不同版本的 lgb.train 参数兼容问题。
    """
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "n_estimators": 500,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbosity": -1,
    }

    model = lgb.LGBMClassifier(**params)
    try:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
    except TypeError:
        model.fit(X_train, y_train)

    y_pred = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    return model, auc


def plot_feature_importance(model, feature_names, output_path):
    """
    绘制并保存特征重要性图。
    """
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=False)

    plt.figure(figsize=(12, 8))
    importance.plot(kind="bar", color="skyblue")
    plt.title("Feature Importance (LightGBM)", fontsize=14)
    plt.ylabel("Importance Score", fontsize=12)
    plt.xlabel("Features", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()

    return importance


def main():
    print("=" * 60)
    print("🔍 特征筛选工具启动")
    print("=" * 60)

    print("\n1. 训练基础模型（赔率基础特征）")
    X_train_base, X_test_base, y_train_base, y_test_base, base_features = load_and_split_data(
        RAW_DATA,
        use_enhanced_features=False,
    )
    model_base, auc_base = train_lightgbm(X_train_base, y_train_base, X_test_base, y_test_base)
    print(f"基础模型 AUC: {auc_base:.4f}")

    print("\n2. 训练增强模型（含所有新特征）")
    X_train_enhanced, X_test_enhanced, y_train, y_test, all_features = load_and_split_data(
        ENHANCED_DATA,
        use_enhanced_features=True,
    )
    model_enhanced, auc_enhanced = train_lightgbm(X_train_enhanced, y_train, X_test_enhanced, y_test)
    print(f"增强模型 AUC: {auc_enhanced:.4f}")

    print("\n3. 生成特征重要性图")
    plot_path = f"{OUTPUT_DIR}/feature_importance.png"
    importance = plot_feature_importance(model_enhanced, all_features, plot_path)
    print(f"特征重要性图已保存至: {plot_path}")

    print("\n4. 筛选有效特征")
    # LightGBM 的 split importance 是整数，>0 表示至少参与过分裂。
    useful_features = importance[importance > 0].index.tolist()
    print(f"有效特征数量: {len(useful_features)}/{len(all_features)}")
    print("有效特征列表:")
    for feat in useful_features:
        print(f"  - {feat}")

    print("\n5. 用筛选后的特征重新训练模型")
    X_train_filtered = X_train_enhanced[useful_features]
    X_test_filtered = X_test_enhanced[useful_features]
    model_filtered, auc_filtered = train_lightgbm(X_train_filtered, y_train, X_test_filtered, y_test)
    print(f"筛选后模型 AUC: {auc_filtered:.4f}")

    result_df = pd.DataFrame({
        "feature": importance.index,
        "importance": importance.values,
        "is_useful": importance > 0,
    })
    importance_csv = f"{OUTPUT_DIR}/feature_importance.csv"
    result_df.to_csv(importance_csv, index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame([
        {"model": "base", "feature_count": len(base_features), "auc": auc_base},
        {"model": "enhanced_all", "feature_count": len(all_features), "auc": auc_enhanced},
        {"model": "enhanced_filtered", "feature_count": len(useful_features), "auc": auc_filtered},
    ])
    summary_csv = f"{OUTPUT_DIR}/feature_selection_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print("📊 AUC 对比")
    print("=" * 60)
    print(summary_df.to_string(index=False, formatters={"auc": "{:.4f}".format}))
    print(f"\n✅ 特征筛选完成！")
    print(f"特征重要性已保存至: {importance_csv}")
    print(f"AUC 对比已保存至: {summary_csv}")


if __name__ == "__main__":
    main()
