"""
generate_today_matches.py —— 自动生成 today_matches.csv

输入：
1. fixture_list.csv
   必需字段：
   date, league, home_team, away_team,
   init_home_odds, init_draw_odds, init_away_odds,
   final_home_odds, final_draw_odds, final_away_odds

2. data/raw/matches.csv
   历史比赛数据库，用于计算近5场状态、交锋胜率和赛前 Elo。

输出：
today_matches.csv
"""

import argparse
import os
from datetime import datetime

import pandas as pd

from world_cup_features import build_world_cup_feature_dict, estimate_team_elo


HISTORY_DB_PATH = "data/raw/matches.csv"
FIXTURE_PATH = "fixture_list.csv"
OUTPUT_PATH = "today_matches.csv"

DEFAULT_ELO = 1500
ELO_K = 20

FIXTURE_COLUMNS = [
    "date", "league", "home_team", "away_team",
    "init_home_odds", "init_draw_odds", "init_away_odds",
    "final_home_odds", "final_draw_odds", "final_away_odds",
]


def init_fixture_template(path=FIXTURE_PATH):
    """生成 fixture_list.csv 模板。"""
    if os.path.exists(path):
        print(f"模板已存在：{path}")
        return

    template = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d"),
        "league": "英超",
        "home_team": "示例主队",
        "away_team": "示例客队",
        "init_home_odds": 2.00,
        "init_draw_odds": 3.30,
        "init_away_odds": 3.80,
        "final_home_odds": 1.95,
        "final_draw_odds": 3.40,
        "final_away_odds": 3.90,
    }])
    template.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"✅ 已生成比赛列表模板：{path}")


FIXTURE_WITH_ODDS_PATH = "fixture_with_odds.csv"
KNOCKOUT_FIXTURE_MAP_PATH = "knockout_fixture_map.csv"


def is_placeholder_team(team_name):
    """判断是否为淘汰赛占位符，如 M73、M101。"""
    name = str(team_name).strip().upper()
    return name.startswith("M") and name[1:].isdigit()


def apply_knockout_fixture_map(df, map_path=KNOCKOUT_FIXTURE_MAP_PATH):
    """
    根据 knockout_fixture_map.csv 替换淘汰赛真实对阵。

    映射表字段：
    date, league, home_placeholder, away_placeholder, home_team, away_team

    可选字段：
    final_home_odds, final_draw_odds, final_away_odds,
    init_home_odds, init_draw_odds, init_away_odds
    """
    if not os.path.exists(map_path):
        return df

    mapping_df = pd.read_csv(map_path, encoding="utf-8-sig")
    required = ["date", "league", "home_placeholder", "away_placeholder", "home_team", "away_team"]
    missing = [col for col in required if col not in mapping_df.columns]
    if missing:
        raise ValueError(f"{map_path} 缺少必要字段：{missing}")

    mapping_df["date"] = pd.to_datetime(mapping_df["date"], errors="coerce")
    updated = 0

    for _, m in mapping_df.iterrows():
        new_home = str(m.get("home_team", "")).strip()
        new_away = str(m.get("away_team", "")).strip()
        if not new_home or not new_away or new_home.lower() == "nan" or new_away.lower() == "nan":
            continue

        mask = (
            (df["date"] == m["date"])
            & (df["league"].astype(str) == str(m["league"]))
            & (df["home_team"].astype(str) == str(m["home_placeholder"]))
            & (df["away_team"].astype(str) == str(m["away_placeholder"]))
        )
        if not mask.any():
            continue

        df.loc[mask, "home_team"] = new_home
        df.loc[mask, "away_team"] = new_away

        for odds_col in [
            "init_home_odds", "init_draw_odds", "init_away_odds",
            "final_home_odds", "final_draw_odds", "final_away_odds",
        ]:
            if odds_col in mapping_df.columns and pd.notna(m.get(odds_col)):
                df.loc[mask, odds_col] = float(m[odds_col])

        updated += int(mask.sum())

    if updated:
        print(f"✅ 已替换淘汰赛真实对阵：{updated} 场")
    else:
        print(f"ℹ️ 已读取 {map_path}，但没有可替换的完整真实对阵")
    return df


def load_today_fixtures(path=FIXTURE_PATH):
    """读取当日比赛列表；如果 fixture_with_odds.csv 存在则优先使用。"""
    use_path = FIXTURE_WITH_ODDS_PATH if os.path.exists(FIXTURE_WITH_ODDS_PATH) else path

    if not os.path.exists(use_path):
        raise FileNotFoundError(f"未找到 {use_path}，请先运行：python generate_today_matches.py --init-template")

    df = pd.read_csv(use_path, encoding="utf-8-sig")
    missing = [col for col in FIXTURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{use_path} 缺少必要字段：{missing}")

    df["date"] = pd.to_datetime(df["date"])
    df = apply_knockout_fixture_map(df)
    print(f"✅ 已读取赛程：{use_path}（{len(df)} 场）")
    return df


def load_history(path=HISTORY_DB_PATH):
    """读取历史比赛数据库。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到历史数据：{path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["date", "home_team", "away_team", "home_goals", "away_goals", "result"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def normalize_result(value):
    """兼容 result 数字格式和 H/D/A 格式。"""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        v = value.strip().upper()
        if v == "H":
            return 1
        if v == "D":
            return 0
        if v == "A":
            return -1
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def get_recent_stats(team_name, history_df, match_date=None, n=5):
    """计算球队近 n 场场均积分、进球、失球。"""
    df = history_df
    if match_date is not None:
        df = df[df["date"] < match_date]

    team_matches = df[(df["home_team"] == team_name) | (df["away_team"] == team_name)].tail(n)
    if len(team_matches) == 0:
        return 0.0, 0.0, 0.0

    total_points = 0
    total_goals = 0
    total_conceded = 0

    for _, row in team_matches.iterrows():
        is_home = row["home_team"] == team_name
        home_goals = int(row["home_goals"])
        away_goals = int(row["away_goals"])
        result = normalize_result(row["result"])

        if is_home:
            goals = home_goals
            conceded = away_goals
            points = 3 if result == 1 else 1 if result == 0 else 0
        else:
            goals = away_goals
            conceded = home_goals
            points = 3 if result == -1 else 1 if result == 0 else 0

        total_points += points
        total_goals += goals
        total_conceded += conceded

    sample_size = len(team_matches)
    return (
        round(total_points / sample_size, 2),
        round(total_goals / sample_size, 2),
        round(total_conceded / sample_size, 2),
    )


def get_h2h_home_win_rate(home_team, away_team, history_df, match_date=None, n=3):
    """计算两队近 n 次交锋中，本场主队的胜率。"""
    df = history_df
    if match_date is not None:
        df = df[df["date"] < match_date]

    h2h = df[
        ((df["home_team"] == home_team) & (df["away_team"] == away_team)) |
        ((df["home_team"] == away_team) & (df["away_team"] == home_team))
    ].tail(n)

    if len(h2h) == 0:
        return 0.5

    wins = 0
    for _, row in h2h.iterrows():
        result = normalize_result(row["result"])
        if row["home_team"] == home_team and result == 1:
            wins += 1
        elif row["away_team"] == home_team and result == -1:
            wins += 1

    return round(wins / len(h2h), 2)


def build_elo_table(history_df, until_date=None, default_elo=DEFAULT_ELO, k=ELO_K):
    """基于历史比赛计算截至指定日期之前的 Elo。"""
    elo = {}
    df = history_df
    if until_date is not None:
        df = df[df["date"] < until_date]

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        home_elo = elo.get(home, default_elo)
        away_elo = elo.get(away, default_elo)

        home_goals = int(row["home_goals"])
        away_goals = int(row["away_goals"])
        actual_home = 1 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0
        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))

        elo[home] = home_elo + k * (actual_home - expected_home)
        elo[away] = away_elo + k * ((1 - actual_home) - (1 - expected_home))

    return elo


def generate_today_matches(fixture_path=FIXTURE_PATH, history_path=HISTORY_DB_PATH, output_path=OUTPUT_PATH):
    """生成 today_matches.csv。"""
    fixtures = load_today_fixtures(fixture_path)
    history_df = load_history(history_path)

    rows = []
    for _, row in fixtures.iterrows():
        match_date = row["date"]
        home = row["home_team"]
        away = row["away_team"]

        hp, hgs, hgc = get_recent_stats(home, history_df, match_date=match_date)
        ap, ags, agc = get_recent_stats(away, history_df, match_date=match_date)
        h2h = get_h2h_home_win_rate(home, away, history_df, match_date=match_date)

        elo_table = build_elo_table(history_df, until_date=match_date)
        home_elo = round(elo_table.get(home, DEFAULT_ELO), 2)
        away_elo = round(elo_table.get(away, DEFAULT_ELO), 2)
        wc_features = build_world_cup_feature_dict(home, away)

        # 世界杯/国家队场次经常缺少历史 Elo，使用国家队实力表兜底。
        if "世界杯" in str(row.get("league", "")) or "World Cup" in str(row.get("league", "")):
            if home_elo == DEFAULT_ELO:
                home_elo = estimate_team_elo(home, DEFAULT_ELO)
            if away_elo == DEFAULT_ELO:
                away_elo = estimate_team_elo(away, DEFAULT_ELO)

        out = row.to_dict()
        out.update({
            "date": match_date.strftime("%Y-%m-%d"),
            "home_recent_5p": hp,
            "home_recent_5gs": hgs,
            "home_recent_5gc": hgc,
            "away_recent_5p": ap,
            "away_recent_5gs": ags,
            "away_recent_5gc": agc,
            "h2h_home_win_rate": h2h,
            "home_elo": home_elo,
            "away_elo": away_elo,
        })
        out.update(wc_features)
        rows.append(out)

    output_df = pd.DataFrame(rows)
    output_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"✅ {datetime.now().strftime('%Y-%m-%d')} 赛事特征文件已生成: {output_path}")
    print(f"生成场次：{len(output_df)}")


def parse_args():
    parser = argparse.ArgumentParser(description="生成 today_matches.csv 赛前特征文件")
    parser.add_argument("--fixtures", default=FIXTURE_PATH, help="当日比赛列表 CSV")
    parser.add_argument("--history", default=HISTORY_DB_PATH, help="历史比赛数据库 CSV")
    parser.add_argument("--output", default=OUTPUT_PATH, help="输出 today_matches.csv 路径")
    parser.add_argument("--init-template", action="store_true", help="生成 fixture_list.csv 模板")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.init_template:
        init_fixture_template(args.fixtures)
        return
    generate_today_matches(args.fixtures, args.history, args.output)


if __name__ == "__main__":
    main()
