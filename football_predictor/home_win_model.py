# -*- coding: utf-8 -*-
"""
===============================================================================
足球预测系统 · 主胜专用 LightGBM 模型
===============================================================================

用途：
    这个脚本只解决一个问题：主队能不能赢？

    它和 main.py 的区别：
    - main.py 是胜/平/负三分类模型；
    - 本脚本是主胜/非主胜二分类模型；
    - 更适合配合“只买主胜”的回测策略使用。

使用方法：
    python home_win_model.py

输出文件：
    outputs/home_win_model/home_win_prediction.csv

输出字段：
    date, home_team, away_team, league,
    home_odds, draw_odds, away_odds,
    home_score, away_score, y_home_win,
    pred_home_p, implied_home_p, edge

说明：
    pred_home_p   = 模型预测的主胜概率
    implied_home_p = 赔率反推的主胜隐含概率，已去除庄家抽水
    edge          = pred_home_p - implied_home_p
===============================================================================
"""

import os
import warnings
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from data_utils import basic_data_clean

warnings.filterwarnings("ignore")


# ==============================
# 配置
# ==============================
RAW_DATA_PATH = "data/raw/matches.csv"
ENHANCED_DATA_PATH = "data/processed/matches_with_features.csv"
OUTPUT_DIR = "outputs/home_win_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================
# 1. 数据列名兼容
# ==============================
def normalize_columns(df_matches: pd.DataFrame) -> pd.DataFrame:
    """
    当前项目标准列名是：
        home_score / away_score

    你给的版本里用了：
        home_goals / away_goals

    为了两个版本都能跑，这里做一个兼容：
    - 如果有 home_goals/away_goals，就保留；
    - 如果没有，就从 home_score/away_score 复制一份。
    """
    return basic_data_clean(df_matches)


# ==============================
# 2. 时序安全的特征工程
# ==============================
def prepare_features(df_matches: pd.DataFrame):
    """
    逐行按时间计算特征。

    关键原则：
        每一场比赛的特征，只能使用这场比赛之前已经发生的比赛。

    这样可以避免“未来数据泄露”：
        比如 2024 年的比赛，不能用 2025 年的数据来算它的历史均值。
    """
    df = normalize_columns(df_matches)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # ----------------------
    # 2.1 动态 Elo 评分
    # ----------------------
    elo_dict = {}
    k_factor = 20
    home_elo_list = []
    away_elo_list = []
    elo_diff_list = []

    for _, row in df.iterrows():
        h_team = row["home_team"]
        a_team = row["away_team"]
        hg = row["home_goals"]
        ag = row["away_goals"]

        if h_team not in elo_dict:
            elo_dict[h_team] = 1500.0
        if a_team not in elo_dict:
            elo_dict[a_team] = 1500.0

        h_elo = elo_dict[h_team]
        a_elo = elo_dict[a_team]

        # 先记录赛前 Elo，再用赛果更新，避免泄露本场结果
        home_elo_list.append(h_elo)
        away_elo_list.append(a_elo)
        elo_diff_list.append(h_elo - a_elo)

        exp_h = 1.0 / (1.0 + 10 ** ((a_elo - h_elo) / 400))
        exp_a = 1.0 - exp_h

        if hg > ag:
            act_h, act_a = 1.0, 0.0
        elif hg < ag:
            act_h, act_a = 0.0, 1.0
        else:
            act_h, act_a = 0.5, 0.5

        elo_dict[h_team] += k_factor * (act_h - exp_h)
        elo_dict[a_team] += k_factor * (act_a - exp_a)

    df["home_elo"] = home_elo_list
    df["away_elo"] = away_elo_list
    df["elo_diff"] = elo_diff_list

    # ----------------------
    # 2.2 球队历史进球/失球
    # ----------------------
    team_stat = {}
    all_past_goals = []

    h_avg_goals = []
    a_avg_goals = []
    h_avg_concede = []
    a_avg_concede = []
    global_avg_goals_before_match = []

    for _, row in df.iterrows():
        h_team = row["home_team"]
        a_team = row["away_team"]
        hg = row["home_goals"]
        ag = row["away_goals"]

        if h_team not in team_stat:
            team_stat[h_team] = {"h_g": [], "h_c": [], "a_g": [], "a_c": []}
        if a_team not in team_stat:
            team_stat[a_team] = {"h_g": [], "h_c": [], "a_g": [], "a_c": []}

        # 这里全部使用赛前历史均值
        hg_mean = np.mean(team_stat[h_team]["h_g"]) if team_stat[h_team]["h_g"] else 1.0
        ag_mean = np.mean(team_stat[a_team]["a_g"]) if team_stat[a_team]["a_g"] else 1.0
        hc_mean = np.mean(team_stat[h_team]["h_c"]) if team_stat[h_team]["h_c"] else 1.0
        ac_mean = np.mean(team_stat[a_team]["a_c"]) if team_stat[a_team]["a_c"] else 1.0
        global_mean = np.mean(all_past_goals) if all_past_goals else 1.2

        h_avg_goals.append(hg_mean)
        a_avg_goals.append(ag_mean)
        h_avg_concede.append(hc_mean)
        a_avg_concede.append(ac_mean)
        global_avg_goals_before_match.append(global_mean)

        # 赛后再更新历史库
        team_stat[h_team]["h_g"].append(hg)
        team_stat[h_team]["h_c"].append(ag)
        team_stat[a_team]["a_g"].append(ag)
        team_stat[a_team]["a_c"].append(hg)
        all_past_goals.extend([hg, ag])

    df["home_avg_goals"] = h_avg_goals
    df["away_avg_goals"] = a_avg_goals
    df["home_avg_conceded"] = h_avg_concede
    df["away_avg_conceded"] = a_avg_concede
    df["global_avg_goals"] = global_avg_goals_before_match

    # Poisson 预期进球
    df["lambda_home"] = df["home_avg_goals"] * df["away_avg_conceded"] / df["global_avg_goals"].clip(lower=0.01)
    df["lambda_away"] = df["away_avg_goals"] * df["home_avg_conceded"] / df["global_avg_goals"].clip(lower=0.01)

    # ----------------------
    # 2.3 赔率隐含概率
    # ----------------------
    required_odds_cols = ["home_odds", "draw_odds", "away_odds"]
    if all(col in df.columns for col in required_odds_cols):
        df["h_implied"] = 1.0 / df["home_odds"]
        df["d_implied"] = 1.0 / df["draw_odds"]
        df["a_implied"] = 1.0 / df["away_odds"]
        total_imp = df["h_implied"] + df["d_implied"] + df["a_implied"]
        df["h_implied"] = df["h_implied"] / total_imp
        df["d_implied"] = df["d_implied"] / total_imp
        df["a_implied"] = df["a_implied"] / total_imp
    else:
        df["h_implied"] = np.nan
        df["d_implied"] = np.nan
        df["a_implied"] = np.nan

    # ----------------------
    # 2.4 类别特征
    # ----------------------
    if "league" not in df.columns:
        df["league"] = "未知联赛"

    df["league_code"] = df["league"].astype("category").cat.codes
    df["year"] = df["date"].dt.year

    feature_cols = [
        "home_elo", "away_elo", "elo_diff",
        "home_avg_goals", "away_avg_goals",
        "home_avg_conceded", "away_avg_conceded",
        "lambda_home", "lambda_away",
        "h_implied", "d_implied", "a_implied",
        "league_code", "year",
    ]

    # 如果输入数据已经经过 feature_engineering.py 处理，
    # 就把增强特征一起接入主胜模型。
    enhanced_feature_cols = [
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
    feature_cols.extend([col for col in enhanced_feature_cols if col in df.columns])

    X = df[feature_cols].copy().fillna(0)
    return X, df, feature_cols


# ==============================
# 3. 训练主胜专用模型
# ==============================
def train_home_win_model(X_train: pd.DataFrame, y_train: pd.Series):
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "n_estimators": 300,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbosity": -1,
    }

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train)],
        callbacks=[lgb.log_evaluation(period=0)],
    )
    return model


# ==============================
# 4. 简单主胜回测
# ==============================
def run_home_win_backtest(df_test: pd.DataFrame,
                          bet_per_match: float = 20.0,
                          prob_threshold: float = 0.55,
                          edge_threshold: float = 0.03) -> pd.DataFrame:
    """
    只回测主胜：
        pred_home_p > prob_threshold
        edge > edge_threshold
    同时满足才下注。
    """
    bets = df_test[
        (df_test["pred_home_p"] > prob_threshold) &
        (df_test["edge"] > edge_threshold)
    ].copy()

    if bets.empty:
        return bets

    bets["profit"] = np.where(
        bets["y_home_win"] == 1,
        (bets["home_odds"] - 1.0) * bet_per_match,
        -bet_per_match,
    )
    bets["cumulative"] = bets["profit"].cumsum()
    return bets


# ==============================
# 5. 主流程
# ==============================
def main():
    parser = argparse.ArgumentParser(description="主胜专用 LightGBM 模型")
    parser.add_argument("--prob", type=float, default=0.55, help="下注触发的主胜概率阈值，默认 0.55")
    parser.add_argument("--edge", type=float, default=0.03, help="下注触发的价值差阈值，默认 0.03")
    parser.add_argument("--bet", type=float, default=20.0, help="每注金额，默认 20 元")
    parser.add_argument(
        "--leagues",
        nargs="*",
        default=None,
        help="只保留指定联赛，例如：--leagues 英超 西甲。不传则使用全部联赛。",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="指定输入数据文件。不传时优先使用增强特征文件，找不到则使用原始 matches.csv。",
    )
    parser.add_argument(
        "--no-enhanced",
        action="store_true",
        help="强制不使用增强特征文件，直接读取 data/raw/matches.csv。",
    )
    args = parser.parse_args()

    print("加载数据...")
    if args.data:
        data_path = args.data
    elif not args.no_enhanced and os.path.exists(ENHANCED_DATA_PATH):
        data_path = ENHANCED_DATA_PATH
    else:
        data_path = RAW_DATA_PATH

    print(f"输入数据文件: {data_path}")
    df_raw = pd.read_csv(data_path, parse_dates=["date"], encoding="utf-8-sig")
    df_raw = df_raw.sort_values("date").reset_index(drop=True)

    if args.leagues:
        before_count = len(df_raw)
        df_raw = df_raw[df_raw["league"].isin(args.leagues)].copy()
        print(f"联赛过滤：{args.leagues}")
        print(f"过滤前: {before_count} 场 | 过滤后: {len(df_raw)} 场")
        if df_raw.empty:
            available_leagues = pd.read_csv(data_path, encoding="utf-8-sig")["league"].dropna().unique().tolist()
            raise ValueError(f"过滤后没有数据。当前可用联赛名：{available_leagues}")

    print("生成时序安全特征...")
    X, df_full, feature_cols = prepare_features(df_raw)

    df_full["y_home_win"] = (df_full["home_goals"] > df_full["away_goals"]).astype(int)
    y = df_full["y_home_win"]

    split_idx = int(len(df_full) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"训练集: {len(X_train)} 场 | 测试集: {len(X_test)} 场")

    print("训练主胜模型...")
    model = train_home_win_model(X_train, y_train)

    print("预测测试集主胜概率...")
    y_pred_prob = model.predict_proba(X_test, num_iteration=model.best_iteration_)[:, 1]
    y_pred_label = (y_pred_prob > 0.5).astype(int)

    df_full.loc[X_test.index, "pred_home_p"] = y_pred_prob
    df_full.loc[X_test.index, "implied_home_p"] = df_full.loc[X_test.index, "h_implied"]
    df_full.loc[X_test.index, "edge"] = (
        df_full.loc[X_test.index, "pred_home_p"] -
        df_full.loc[X_test.index, "implied_home_p"]
    )

    # 为了和部分回测脚本兼容，同时保留 result 字段
    df_full["result"] = np.where(
        df_full["home_goals"] > df_full["away_goals"],
        1,
        np.where(df_full["home_goals"] < df_full["away_goals"], -1, 0),
    )

    output_cols = [
        "date", "home_team", "away_team", "league",
        "home_odds", "draw_odds", "away_odds",
        "home_score", "away_score",
        "home_goals", "away_goals",
        "result", "y_home_win",
        "pred_home_p", "implied_home_p", "edge",
    ]
    output_df = df_full.loc[X_test.index, output_cols].copy()

    league_tag = "all" if not args.leagues else "_".join(args.leagues)
    prediction_path = os.path.join(OUTPUT_DIR, f"home_win_prediction_{league_tag}.csv")
    output_df.to_csv(prediction_path, index=False, encoding="utf-8-sig")

    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    acc = accuracy_score(y_test, y_pred_label)
    auc = roc_auc_score(y_test, y_pred_prob)
    loss = log_loss(y_test, y_pred_prob)

    print("\n✅ 主胜模型训练完成")
    print(f"测试集准确率: {acc:.4f}")
    print(f"测试集 AUC: {auc:.4f}")
    print(f"测试集 LogLoss: {loss:.4f}")

    # 输出特征重要性，方便看模型主要依赖什么
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance_path = os.path.join(OUTPUT_DIR, f"home_win_feature_importance_{league_tag}.csv")
    importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")

    print("\nTop-8 特征重要性：")
    print(importance_df.head(8).to_string(index=False))

    # 简单主胜回测
    bets = run_home_win_backtest(
        output_df,
        bet_per_match=args.bet,
        prob_threshold=args.prob,
        edge_threshold=args.edge,
    )
    prob_tag = int(args.prob * 100)
    edge_tag = int(args.edge * 100)
    bet_tag = int(args.bet)
    bets_path = os.path.join(
        OUTPUT_DIR,
        f"home_win_backtest_bets_{league_tag}_prob{prob_tag}_edge{edge_tag}_bet{bet_tag}.csv",
    )
    bets.to_csv(bets_path, index=False, encoding="utf-8-sig")

    # 兼容其它脚本：始终额外写一份固定文件名。
    # advanced_filter_bets.py / compare_strategies.py 默认读取这个文件。
    canonical_prediction_path = os.path.join(OUTPUT_DIR, "home_win_prediction.csv")
    canonical_importance_path = os.path.join(OUTPUT_DIR, "home_win_feature_importance.csv")
    canonical_bets_path = os.path.join(OUTPUT_DIR, "home_win_backtest_bets.csv")
    output_df.to_csv(canonical_prediction_path, index=False, encoding="utf-8-sig")
    importance_df.to_csv(canonical_importance_path, index=False, encoding="utf-8-sig")
    bets.to_csv(canonical_bets_path, index=False, encoding="utf-8-sig")

    if bets.empty:
        print("\n[回测] 没有触发下注")
    else:
        total_profit = bets["profit"].sum()
        total_stake = len(bets) * args.bet
        roi = total_profit / max(total_stake, 1.0)
        win_rate = bets["y_home_win"].mean()
        max_drawdown = (bets["cumulative"].cummax() - bets["cumulative"]).max()

        print(
            f"\n[主胜回测] 条件：pred_home_p > {args.prob:.0%}，"
            f"edge > {args.edge:.0%}，每注 {args.bet:.0f} 元"
        )
        print(f"投注笔数: {len(bets)}")
        print(f"胜率: {win_rate:.1%}")
        print(f"总盈亏: {total_profit:.2f} 元")
        print(f"ROI: {roi:.1%}")
        print(f"最大回撤: {max_drawdown:.2f} 元")

    print(f"\n预测结果已保存至: {prediction_path}")
    print(f"特征重要性已保存至: {importance_path}")
    print(f"回测明细已保存至: {bets_path}")


if __name__ == "__main__":
    main()
