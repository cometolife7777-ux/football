import pandas as pd
import joblib
from lightgbm import LGBMClassifier
import lightgbm as lgb
import numpy as np

from world_cup_features import WORLD_CUP_FEATURE_COLS, build_world_cup_feature_dict, estimate_team_elo

MODEL_PATH = "models/home_win_lgb.pkl"
TRAIN_DATA_PATH = "full_history_matches_sample.csv"

FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds",
    "home_elo", "away_elo", "elo_diff"
] + WORLD_CUP_FEATURE_COLS


def is_home_win(r):
    if isinstance(r, str):
        return r.strip().upper() == "H"
    return r == 1


def is_draw(r):
    if isinstance(r, str):
        return r.strip().upper() == "D"
    return r == 0


def is_away_win(r):
    if isinstance(r, str):
        return r.strip().upper() == "A"
    return r == -1


def compute_team_stats(df, team, current_date=None, n=5):
    home_matches = df[df["home_team"] == team].copy()
    away_matches = df[df["away_team"] == team].copy()

    if current_date is not None:
        home_matches["date_dt"] = pd.to_datetime(home_matches["date"])
        away_matches["date_dt"] = pd.to_datetime(away_matches["date"])
        home_matches = home_matches[home_matches["date_dt"] < current_date]
        away_matches = away_matches[away_matches["date_dt"] < current_date]

    all_matches = pd.concat([home_matches, away_matches], ignore_index=True)
    if len(all_matches) == 0:
        return 0.0, 0.0, 0.0

    all_matches["date_dt"] = pd.to_datetime(all_matches["date"])
    all_matches = all_matches.sort_values("date_dt").tail(n)

    total_points = 0
    total_goals = 0
    total_conceded = 0

    for _, row in all_matches.iterrows():
        is_home_flag = (row["home_team"] == team)
        goals = row["home_goals"] if is_home_flag else row["away_goals"]
        conceded = row["away_goals"] if is_home_flag else row["home_goals"]

        if (is_home_flag and is_home_win(row["result"])) or (not is_home_flag and is_away_win(row["result"])):
            points = 3
        elif is_draw(row["result"]):
            points = 1
        else:
            points = 0

        total_points += points
        total_goals += goals
        total_conceded += conceded

    n_matches = len(all_matches)
    return (
        round(total_points / n_matches, 2),
        round(total_goals / n_matches, 2),
        round(total_conceded / n_matches, 2)
    )


def compute_h2h_win_rate(df, home_team, away_team, current_date=None):
    h2h_matches = df[
        ((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
        ((df["home_team"] == away_team) & (df["away_team"] == home_team))
    ]

    if current_date is not None:
        h2h_matches = h2h_matches.copy()
        h2h_matches["date_dt"] = pd.to_datetime(h2h_matches["date"])
        h2h_matches = h2h_matches[h2h_matches["date_dt"] < current_date]

    if len(h2h_matches) == 0:
        return 0.5

    home_wins = 0
    for _, row in h2h_matches.iterrows():
        if (row["home_team"] == home_team and is_home_win(row["result"])) or \
           (row["away_team"] == home_team and is_away_win(row["result"])):
            home_wins += 1

    return round(home_wins / len(h2h_matches), 2)


def get_match_sample_weight(row):
    """根据赛事类型给训练样本加权。"""
    league = str(row.get("league", ""))
    official_keywords = [
        "FIFA World Cup",
        "World Cup qualification",
        "UEFA Euro",
        "Copa América",
        "Copa America",
        "African Cup of Nations",
        "Asian Cup",
        "Gold Cup",
        "Nations League",
        "世界杯",
    ]
    qualifier_keywords = ["qualification", "Qualifier", "预选赛"]

    if "Friendly" in league or "友谊" in league:
        return 1.5
    if any(key in league for key in official_keywords):
        return 3.0
    if any(key in league for key in qualifier_keywords):
        return 2.5
    return 1.0


def build_features(df):
    features = []
    for idx, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        current_date = pd.to_datetime(row["date"])

        hp, hg, hc = compute_team_stats(df, home, current_date=current_date, n=5)
        ap, ag, ac = compute_team_stats(df, away, current_date=current_date, n=5)
        h2h = compute_h2h_win_rate(df, home, away, current_date=current_date)

        has_home = row.get("home_odds", 2.5)
        has_draw = row.get("draw_odds", 3.2)
        has_away = row.get("away_odds", 2.5)

        h = has_home if (pd.notna(has_home) and has_home > 0) else 2.5
        d = has_draw if (pd.notna(has_draw) and has_draw > 0) else 3.2
        a = has_away if (pd.notna(has_away) and has_away > 0) else 2.5

        hda_ratio = h / (d + a) if (d + a) > 0 else 0.5

        home_elo = 1500
        away_elo = 1500
        elo_diff = 0
        wc_features = build_world_cup_feature_dict(home, away)

        # 国家队样本如果没有动态 Elo，使用国家队实力表估算，避免全部停留在1500。
        league_name = str(row.get("league", ""))
        if "World Cup" in league_name or "FIFA" in league_name or "Friendly" in league_name or "世界杯" in league_name:
            home_elo = estimate_team_elo(home, 1500)
            away_elo = estimate_team_elo(away, 1500)
            elo_diff = round(home_elo - away_elo, 2)

        feature_row = {
            "home_recent_5p": hp,
            "home_recent_5gs": hg,
            "home_recent_5gc": hc,
            "away_recent_5p": ap,
            "away_recent_5gs": ag,
            "away_recent_5gc": ac,
            "h2h_home_win_rate": h2h,
            "hda_ratio": round(hda_ratio, 4),
            "feat_home_odds": h,
            "feat_draw_odds": d,
            "feat_away_odds": a,
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_diff": elo_diff
        }
        feature_row.update(wc_features)
        features.append(feature_row)

    feat_df = pd.DataFrame(features)
    feat_df["label"] = df["result"].reset_index(drop=True).apply(is_home_win).astype(int)
    return feat_df[FEATURE_COLS], feat_df["label"]


def main():
    print("=" * 60)
    print(" 开始重训模型（联赛+国家队数据）")
    print("=" * 60)
    df = pd.read_csv(TRAIN_DATA_PATH, encoding="utf-8")
    df = df.dropna(subset=["date", "home_team", "away_team", "result"])
    df["date_dt"] = pd.to_datetime(df["date"])
    df_sorted = df.sort_values("date_dt").reset_index(drop=True)

    split_idx = int(len(df_sorted) * 0.8)
    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]

    print(f"训练集：{len(train_df)} 场 ({train_df['date'].iloc[0]} ~ {train_df['date'].iloc[-1]})")
    print(f"测试集：{len(test_df)} 场 ({test_df['date'].iloc[0]} ~ {test_df['date'].iloc[-1]})")

    print(" 构建训练集特征...")
    X_train, y_train = build_features(train_df)
    print(" 构建测试集特征...")
    X_test, y_test = build_features(test_df)
    train_weight = train_df.apply(get_match_sample_weight, axis=1).reset_index(drop=True)
    test_weight = test_df.apply(get_match_sample_weight, axis=1).reset_index(drop=True)

    print(f" 特征列数：{len(FEATURE_COLS)} 列")
    print(f" 训练集正负样本: 主胜={sum(y_train)}, 非主胜={len(y_train)-sum(y_train)}")
    print(f" 测试集正负样本: 主胜={sum(y_test)}, 非主胜={len(y_test)-sum(y_test)}")
    print(f" 样本权重均值：训练集={train_weight.mean():.2f}，测试集={test_weight.mean():.2f}")

    model = LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        max_depth=6,
        n_estimators=200,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train, sample_weight=train_weight)

    joblib.dump(model, MODEL_PATH)
    print("=" * 60)
    print(f" 模型重训完成，已覆盖 {MODEL_PATH}")
    print(f" 测试集准确率：{round(model.score(X_test, y_test), 4)}")
    print(f" 模型特征数量：{model.n_features_}")
    print("=" * 60)


if __name__ == "__main__":
    main()
