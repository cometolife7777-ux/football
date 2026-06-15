"""
analyze_probability_calibration.py —— 主胜模型概率校准与连黑分析

功能：
1. 重新基于 matches.csv 构建与训练时一致的赛前特征
2. 加载 models/home_win_lgb.pkl
3. 统计高概率档位命中率
4. 生成概率校准曲线
5. 统计全量与各概率档位的最大连黑
"""

import os
import warnings
from collections import defaultdict, deque

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve


warnings.filterwarnings("ignore")

MODEL_PATH = "models/home_win_lgb.pkl"
DATA_PATH = "data/raw/matches.csv"
OUTPUT_DIR = "outputs/model_eval"
CURVE_PATH = os.path.join(OUTPUT_DIR, "prob_calibration_curve.png")

PROB_BINS = [0.70, 0.75, 0.80, 0.85, 1.0]

# 必须和 train_home_win_lgb.py 训练时保持一致
FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds",
    "home_elo", "away_elo", "elo_diff"
]


def mean_last(values, n=5, default=0.0):
    """计算最近 n 场均值，不足 n 场时返回默认值。"""
    if len(values) < n:
        return default
    return float(np.mean(list(values)[-n:]))


def build_team_features(df):
    """
    构建赛前特征。

    注意：每一场比赛先生成特征，再更新球队历史，避免使用本场赛果造成数据泄露。
    """
    team_stats = defaultdict(lambda: {
        "recent_5_points": deque(maxlen=20),
        "recent_5_goals_scored": deque(maxlen=20),
        "recent_5_goals_conceded": deque(maxlen=20),
    })
    h2h_stats = defaultdict(lambda: deque(maxlen=3))
    elo = {}
    default_elo = 1500
    k = 20

    features = []
    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]

        if home not in elo:
            elo[home] = default_elo
        if away not in elo:
            elo[away] = default_elo
        home_elo = elo[home]
        away_elo = elo[away]
        elo_diff = home_elo - away_elo

        home_5p = mean_last(team_stats[home]["recent_5_points"])
        home_5gs = mean_last(team_stats[home]["recent_5_goals_scored"])
        home_5gc = mean_last(team_stats[home]["recent_5_goals_conceded"])

        away_5p = mean_last(team_stats[away]["recent_5_points"])
        away_5gs = mean_last(team_stats[away]["recent_5_goals_scored"])
        away_5gc = mean_last(team_stats[away]["recent_5_goals_conceded"])

        pair_key = tuple(sorted([home, away]))
        prior_h2h = list(h2h_stats[pair_key])
        if prior_h2h:
            h2h_home_win_rate = sum(1 for winner in prior_h2h if winner == home) / len(prior_h2h)
        else:
            h2h_home_win_rate = 0.0

        home_odds = float(row["home_odds"])
        draw_odds = float(row["draw_odds"])
        away_odds = float(row["away_odds"])
        hda_ratio = home_odds / (draw_odds + away_odds)

        features.append({
            "home_recent_5p": home_5p,
            "home_recent_5gs": home_5gs,
            "home_recent_5gc": home_5gc,
            "away_recent_5p": away_5p,
            "away_recent_5gs": away_5gs,
            "away_recent_5gc": away_5gc,
            "h2h_home_win_rate": h2h_home_win_rate,
            "hda_ratio": hda_ratio,
            "feat_home_odds": home_odds,
            "feat_draw_odds": draw_odds,
            "feat_away_odds": away_odds,
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_diff": elo_diff,
        })

        home_goals = int(row["home_goals"])
        away_goals = int(row["away_goals"])

        home_points = 3 if home_goals > away_goals else 1 if home_goals == away_goals else 0
        away_points = 3 if away_goals > home_goals else 1 if away_goals == home_goals else 0

        team_stats[home]["recent_5_points"].append(home_points)
        team_stats[home]["recent_5_goals_scored"].append(home_goals)
        team_stats[home]["recent_5_goals_conceded"].append(away_goals)

        team_stats[away]["recent_5_points"].append(away_points)
        team_stats[away]["recent_5_goals_scored"].append(away_goals)
        team_stats[away]["recent_5_goals_conceded"].append(home_goals)

        if home_goals > away_goals:
            winner = home
        elif away_goals > home_goals:
            winner = away
        else:
            winner = "draw"
        h2h_stats[pair_key].append(winner)

        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        actual_home = 1 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0
        elo[home] += k * (actual_home - expected_home)
        elo[away] += k * ((1 - actual_home) - (1 - expected_home))

    return pd.DataFrame(features)


def calc_max_streak(series, target=0):
    """计算最大连续值。target=0 统计连黑，target=1 统计连红。"""
    max_streak = 0
    current = 0
    for val in series:
        if int(val) == target:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def print_probability_bin_stats(df):
    """打印高概率档位命中率。"""
    print("=" * 50)
    print("【各概率档位区间命中率统计】")
    print("=" * 50)

    for i in range(len(PROB_BINS) - 1):
        low = PROB_BINS[i]
        high = PROB_BINS[i + 1]
        mask = (df["pred_prob"] >= low) & (df["pred_prob"] < high)
        sub_df = df[mask]
        total = len(sub_df)

        if total == 0:
            print(f"区间 [{low:.2f}, {high:.2f})：无样本")
            continue

        hit_rate = sub_df["true_label"].mean()
        print(f"区间 [{low:.2f}, {high:.2f}) | 总场次：{total} | 命中率：{hit_rate:.2%}")


def save_calibration_curve(df):
    """生成并保存概率校准曲线。"""
    print("\n" + "=" * 50)
    print("【生成概率校准曲线】")
    print("=" * 50)

    prob_true, prob_pred = calibration_curve(
        df["true_label"],
        df["pred_prob"],
        n_bins=10,
        strategy="quantile",
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.plot(prob_pred, prob_true, "o-", label="模型预测", color="#1f77b4")
    plt.plot([0, 1], [0, 1], "--", label="理想校准", color="#ff7f0e")
    plt.xlabel("模型预测概率")
    plt.ylabel("实际命中概率")
    plt.title("模型概率校准曲线")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(CURVE_PATH, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✅ 校准曲线已保存为：{CURVE_PATH}")
    print("说明：曲线在理想线上方 = 模型偏保守；曲线在理想线下方 = 模型偏乐观。")


def print_streak_stats(df):
    """打印最大连黑统计。"""
    print("\n" + "=" * 50)
    print("【最大连黑统计（全数据+各高概率档位）】")
    print("=" * 50)

    all_max_lose = calc_max_streak(df["true_label"], target=0)
    print(f"全量所有场次 最大连黑：{all_max_lose} 场")

    for i in range(len(PROB_BINS) - 1):
        low = PROB_BINS[i]
        high = PROB_BINS[i + 1]
        mask = (df["pred_prob"] >= low) & (df["pred_prob"] < high)
        sub_df = df[mask].sort_values("date")

        if len(sub_df) == 0:
            print(f"区间 [{low:.2f}, {high:.2f})：无样本，跳过连黑统计")
            continue

        max_lose = calc_max_streak(sub_df["true_label"], target=0)
        print(f"区间 [{low:.2f}, {high:.2f})：最大连黑 {max_lose} 场")


def main():
    print("=" * 50)
    print("【加载数据与模型】")
    print("=" * 50)

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df.dropna().reset_index(drop=True)
    print(f"数据量：{len(df)} 场")

    model = joblib.load(MODEL_PATH)
    print(f"模型加载成功：{MODEL_PATH}")

    print("\n" + "=" * 50)
    print("【构建赛前特征并预测】")
    print("=" * 50)
    feat_df = build_team_features(df)
    X = feat_df[FEATURE_COLS]

    df["pred_prob"] = model.predict_proba(X)[:, 1]
    df["true_label"] = (df["result"] == 1).astype(int)
    print("预测完成")

    print_probability_bin_stats(df)
    save_calibration_curve(df)
    print_streak_stats(df)

    detail_path = os.path.join(OUTPUT_DIR, "概率校准分析明细.csv")
    df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ 分析明细已保存为：{detail_path}")
    print("✅ 全部分析完成！")


if __name__ == "__main__":
    main()
