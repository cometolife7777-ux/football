# -*- coding: utf-8 -*-
"""
===============================================================================
精简版主胜模型 · 基于特征筛选后的 Top 特征训练
===============================================================================

核心思路：
    feature_selection.py 已经验证：
        - 基础模型 AUC: 0.7398（只用 6 个赔率相关特征）
        - 增强模型 AUC: 0.7417（用全部 19 个特征）
        - 赔率类特征（d_implied / h_implied / draw_odds / home_odds ...）
          的重要性最高，是模型的绝对主力信号
        - away_league_rank、home_recent_goals 等增强特征有小但稳定的贡献

    这个脚本只保留筛选出的 10 个核心特征，
    模型更轻、更稳定、过拟合风险更小。

使用方式：
    # 使用默认门槛：主胜概率 > 0.55，价值差 > 0.03
    python home_win_model_selected.py

    # 自定义门槛
    python home_win_model_selected.py --prob 0.60 --edge 0.05

    # 强制不使用增强特征（只用赔率类特征）
    python home_win_model_selected.py --no-enhanced

输出：
    outputs/home_win_model_selected/回测明细.csv
===============================================================================
"""

import os
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data_utils import basic_data_clean, compute_implied_probabilities, split_train_test_by_time


# ====================== 配置 ======================
ENHANCED_DATA = "data/processed/matches_with_features.csv"
RAW_DATA = "data/raw/matches.csv"
OUTPUT_DIR = "outputs/home_win_model_selected"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 【核心】筛选出的 Top 10 有效特征
# 注：h_implied / d_implied / a_implied 会根据 odds 动态计算
SELECTED_FEATURES = [
    # 赔率核心特征（重要性最高）
    "d_implied", "h_implied", "a_implied",
    "draw_odds", "home_odds", "away_odds",
    # 增强特征中验证有效的信号
    "away_league_rank",
    "home_recent_goals",
    "home_recent_win_rate",
    "h2h_home_win_rate",
]


def load_data(use_enhanced: bool = True):
    """
    加载数据，自动适配原始 / 增强文件。
    """
    if use_enhanced and os.path.exists(ENHANCED_DATA):
        print(f"📊 使用增强特征数据: {ENHANCED_DATA}")
        df = pd.read_csv(ENHANCED_DATA, parse_dates=["date"], encoding="utf-8-sig")
    else:
        print(f"📊 使用原始数据: {RAW_DATA}")
        df = pd.read_csv(RAW_DATA, parse_dates=["date"], encoding="utf-8-sig")
        use_enhanced = False

    # 公共基础清洗 + 计算隐含概率（赔率去抽水）
    df = basic_data_clean(df)
    df = compute_implied_probabilities(df)

    # 目标变量：主胜为 1，其他为 0
    df["主胜"] = (df["result"] == 1).astype(int)

    # 只保留我们选定的特征
    available_features = [f for f in SELECTED_FEATURES if f in df.columns]
    missing = [f for f in SELECTED_FEATURES if f not in df.columns]
    print(f"✅ 有效特征数量: {len(available_features)}/{len(SELECTED_FEATURES)}")
    if missing:
        print(f"⚠️  缺失特征: {missing}")

    # 按时间拆分训练 / 测试集（避免数据泄露）
    train_df, test_df = split_train_test_by_time(df, split_date="2025-01-01")

    if train_df.empty or test_df.empty:
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

    X_train = train_df[available_features].fillna(0)
    y_train = train_df["主胜"]
    X_test = test_df[available_features].fillna(0)
    y_test = test_df["主胜"]

    return X_train, X_test, y_train, y_test, available_features, df, test_df


def train_model(X_train, y_train, X_test, y_test):
    """
    训练 LightGBM 模型（使用 LGBMClassifier 以兼容不同版本）。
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


def generate_backtest(df, model, features, prob_threshold, edge_threshold, bet_per_match):
    """
    生成回测数据。
    """
    df = df.copy()
    df["pred_home_p"] = model.predict_proba(df[features].fillna(0))[:, 1]

    # 隐含概率
    if "h_implied" not in df.columns:
        df["h_implied"] = 1.0 / df["home_odds"]

    df["implied_home_p"] = df["h_implied"]
    df["edge"] = df["pred_home_p"] - df["implied_home_p"]

    # 应用下注条件
    bet_df = df[
        (df["pred_home_p"] >= prob_threshold) &
        (df["edge"] >= edge_threshold)
    ].copy()

    # 计算回测结果
    bet_df["y_home_win"] = (bet_df["result"] == 1).astype(int)
    # 使用赔率计算真实盈亏（胜 = (odds - 1) * 每注金额，负 = -每注金额）
    bet_df["profit"] = np.where(
        bet_df["result"] == 1,
        (bet_df["home_odds"] - 1.0) * bet_per_match,
        -bet_per_match,
    )
    bet_df["cumulative"] = bet_df["profit"].cumsum()

    return bet_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prob", type=float, default=0.55, help="主胜概率门槛")
    parser.add_argument("--edge", type=float, default=0.03, help="价值差门槛")
    parser.add_argument("--bet", type=float, default=20.0, help="每注金额，默认 20 元")
    parser.add_argument("--no-enhanced", action="store_true", help="强制不使用增强特征")
    args = parser.parse_args()

    print("=" * 60)
    print("⚽ 精简版主胜模型训练（Top 10 特征）")
    print("=" * 60)

    # 1. 加载数据
    use_enhanced = not args.no_enhanced
    X_train, X_test, y_train, y_test, features, full_df, test_df = load_data(use_enhanced)

    print(f"   训练集: {len(X_train)} 场 | 测试集: {len(X_test)} 场")
    print(f"   使用特征: {features}")

    # 2. 训练模型
    print("\n🔧 训练模型...")
    model, auc = train_model(X_train, y_train, X_test, y_test)
    print(f"✅ 模型训练完成！测试集 AUC: {auc:.4f}")

    # 3. 生成回测数据（只对测试集回测，避免训练集成绩混入回测）
    print("\n📊 生成回测数据...")
    print(f"   主胜概率门槛: >= {args.prob}")
    print(f"   价值差门槛:   >= {args.edge}")
    bet_df = generate_backtest(test_df, model, features, args.prob, args.edge, args.bet)

    # 4. 输出结果
    print("\n" + "=" * 60)
    print("📈 回测结果")
    print("=" * 60)
    print(f"投注笔数: {len(bet_df)}")
    if len(bet_df) > 0:
        win_rate = (bet_df["y_home_win"] == 1).mean()
        total_profit = bet_df["profit"].sum()
        total_stake = len(bet_df) * args.bet
        roi = total_profit / total_stake * 100 if total_stake else 0

        # 按联赛细分
        if "league" in bet_df.columns:
            league_grp = bet_df.groupby("league").agg(
                投注数=("profit", "count"),
                胜率=("y_home_win", lambda s: (s == 1).mean()),
                总盈亏=("profit", "sum"),
            )
            league_grp["ROI%"] = league_grp["总盈亏"] / (league_grp["投注数"] * args.bet) * 100
            print("\n📊 按联赛细分:")
            print(league_grp.round(3).to_string())

        print(f"\n总体胜率: {win_rate:.2%}")
        print(f"总盈亏:   {total_profit:.2f} 元")
        print(f"ROI:      {roi:.2f}%")
    else:
        print("⚠️  没有符合条件的投注，尝试降低门槛。")

    # 5. 保存结果
    out_path = f"{OUTPUT_DIR}/回测明细.csv"
    cols_to_save = [
        c for c in [
            "date", "league", "home_team", "away_team",
            "home_odds", "draw_odds", "away_odds",
            "home_score", "away_score", "home_goals", "away_goals",
            "h_implied", "implied_home_p", "pred_home_p", "edge",
            "result", "y_home_win", "profit", "cumulative",
        ] if c in bet_df.columns
    ]
    bet_df[cols_to_save].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 回测明细已保存至: {out_path}")


if __name__ == "__main__":
    main()
