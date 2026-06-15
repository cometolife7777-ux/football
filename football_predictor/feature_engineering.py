# -*- coding: utf-8 -*-
"""
===============================================================================
足球预测系统 · 增强特征工程脚本
===============================================================================

用途：
    在原始比赛数据 data/raw/matches.csv 的基础上，新增三类特征：

    1. 球队近期状态：
       - 近 N 场胜率
       - 近 N 场场均进球
       - 近 N 场场均失球

    2. 历史交锋：
       - 当前主队面对当前客队的历史交锋胜率
       - 当前主队视角的历史交锋平均净胜球

    3. 联赛排名/战意：
       - 当前赛前排名
       - 排名差
       - 简化战意值

重要原则：
    所有特征都按时间顺序逐场计算。
    每一场比赛的特征，只使用这场比赛之前已经发生的数据。
    本场结果只在特征记录完成之后再更新到历史库，避免未来数据泄露。

运行方式：
    python feature_engineering.py

输出：
    data/processed/matches_with_features.csv
===============================================================================
"""

import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from data_utils import basic_data_clean


DEFAULT_INPUT = "data/raw/matches.csv"
DEFAULT_OUTPUT = "data/processed/matches_with_features.csv"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    兼容当前项目列名：
    - 当前项目标准比分列：home_score / away_score
    - 部分脚本习惯比分列：home_goals / away_goals

    这里统一保证两套列都存在，后续代码使用 home_goals / away_goals。
    """
    return basic_data_clean(df)


def add_season_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    如果数据里没有 season 列，则根据日期自动生成欧洲足球赛季。

    规则：
    - 7 月及之后：属于当年开季，例如 2023-08-01 -> 2023-2024
    - 1 到 6 月：属于上一年开季，例如 2024-05-01 -> 2023-2024
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "season" in df.columns:
        return df

    year = df["date"].dt.year
    month = df["date"].dt.month
    start_year = np.where(month >= 7, year, year - 1)
    end_year = start_year + 1
    df["season"] = pd.Series(start_year, index=df.index).astype(str) + "-" + pd.Series(end_year, index=df.index).astype(str)
    return df


def add_team_recent_form(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    添加球队近期状态特征。

    注意：
        先读取赛前历史，再更新本场结果。
        这样当前比赛不会把自己的结果算进自己的赛前状态。
    """
    print("📊 计算球队近期状态特征...")
    df_sorted = df.sort_values("date").copy()
    teams = pd.concat([df_sorted["home_team"], df_sorted["away_team"]]).unique()

    team_stats = {team: [] for team in teams}
    features = []

    for idx, row in tqdm(df_sorted.iterrows(), total=len(df_sorted)):
        home = row["home_team"]
        away = row["away_team"]
        result = row["result"]
        h_goals = row["home_goals"]
        a_goals = row["away_goals"]

        def calc_stats(recent):
            if len(recent) == 0:
                return 0.5, 1.0, 1.0
            win_rate = np.mean([x["is_win"] for x in recent])
            avg_goals = np.mean([x["goals"] for x in recent])
            avg_conceded = np.mean([x["conceded"] for x in recent])
            return win_rate, avg_goals, avg_conceded

        # 先取赛前最近 N 场
        home_recent = team_stats[home][-window:]
        away_recent = team_stats[away][-window:]
        h_win, h_recent_goals, h_recent_conceded = calc_stats(home_recent)
        a_win, a_recent_goals, a_recent_conceded = calc_stats(away_recent)

        features.append({
            "home_recent_win_rate": h_win,
            "home_recent_goals": h_recent_goals,
            "home_recent_conceded": h_recent_conceded,
            "away_recent_win_rate": a_win,
            "away_recent_goals": a_recent_goals,
            "away_recent_conceded": a_recent_conceded,
        })

        # 赛后更新历史
        team_stats[home].append({
            "is_win": 1 if result == 1 else 0,
            "goals": h_goals,
            "conceded": a_goals,
        })
        team_stats[away].append({
            "is_win": 1 if result == -1 else 0,
            "goals": a_goals,
            "conceded": h_goals,
        })

    features_df = pd.DataFrame(features, index=df_sorted.index)
    return pd.concat([df_sorted, features_df], axis=1)


def add_head_to_head(df: pd.DataFrame, max_matches: int = 5) -> pd.DataFrame:
    """
    添加历史交锋特征。

    h2h_home_win_rate：
        当前主队在两队过往交锋中击败当前客队的比例。

    h2h_avg_goal_diff：
        从当前主队视角计算的历史交锋平均净胜球。
    """
    print("⚔️ 计算历史交锋特征...")
    df_sorted = df.sort_values("date").copy()
    h2h_stats = {}
    features = []

    for idx, row in tqdm(df_sorted.iterrows(), total=len(df_sorted)):
        home = row["home_team"]
        away = row["away_team"]
        key = tuple(sorted([home, away]))

        if key not in h2h_stats:
            h2h_stats[key] = []
        prev_matches = h2h_stats[key][-max_matches:]

        if len(prev_matches) == 0:
            h2h_win_rate = 0.5
            h2h_goal_diff = 0.0
        else:
            home_wins = 0
            goal_diffs = []
            for match in prev_matches:
                if match["winner"] == home:
                    home_wins += 1
                goal_diffs.append(match["goals_by_team"].get(home, 0) - match["goals_by_team"].get(away, 0))
            h2h_win_rate = home_wins / len(prev_matches)
            h2h_goal_diff = float(np.mean(goal_diffs))

        features.append({
            "h2h_home_win_rate": h2h_win_rate,
            "h2h_avg_goal_diff": h2h_goal_diff,
        })

        if row["result"] == 1:
            winner = home
        elif row["result"] == -1:
            winner = away
        else:
            winner = "draw"

        h2h_stats[key].append({
            "goals_by_team": {
                home: row["home_goals"],
                away: row["away_goals"],
            },
            "winner": winner,
        })

    features_df = pd.DataFrame(features, index=df_sorted.index)
    return pd.concat([df_sorted, features_df], axis=1)


def add_league_position(df: pd.DataFrame) -> pd.DataFrame:
    """
    添加联赛排名与简化战意特征。

    说明：
        这是赛前排名。
        对于赛季初没有排名的球队，rank 记为 0，motivation 记为 0.5。
    """
    print("🏆 计算联赛排名特征...")
    df_sorted = df.sort_values(["league", "season", "date"]).copy()
    league_tables = {}
    features = []

    def get_motivation(rank, total_teams):
        if rank <= 0:
            return 0.5
        if rank <= 4:
            return 1.0
        if total_teams >= 10 and rank >= total_teams - 2:
            return 1.0
        return 0.5

    for idx, row in tqdm(df_sorted.iterrows(), total=len(df_sorted)):
        table_key = (row["league"], row["season"])
        if table_key not in league_tables:
            league_tables[table_key] = {}

        table = league_tables[table_key]
        home = row["home_team"]
        away = row["away_team"]

        total_teams = max(len(table), 20)
        home_rank = table.get(home, {}).get("rank", 0)
        away_rank = table.get(away, {}).get("rank", 0)

        rank_diff = 0 if home_rank == 0 or away_rank == 0 else away_rank - home_rank

        features.append({
            "home_league_rank": home_rank,
            "away_league_rank": away_rank,
            "rank_diff": rank_diff,
            "home_motivation": get_motivation(home_rank, total_teams),
            "away_motivation": get_motivation(away_rank, total_teams),
        })

        def ensure_team(team):
            if team not in table:
                table[team] = {
                    "points": 0,
                    "rank": 0,
                    "goals_for": 0,
                    "goals_against": 0,
                    "goal_diff": 0,
                }

        def update_team_stats(team, points, goals, conceded):
            ensure_team(team)
            stats = table[team]
            stats["points"] += points
            stats["goals_for"] += goals
            stats["goals_against"] += conceded
            stats["goal_diff"] = stats["goals_for"] - stats["goals_against"]

        if row["result"] == 1:
            update_team_stats(home, 3, row["home_goals"], row["away_goals"])
            update_team_stats(away, 0, row["away_goals"], row["home_goals"])
        elif row["result"] == -1:
            update_team_stats(away, 3, row["away_goals"], row["home_goals"])
            update_team_stats(home, 0, row["home_goals"], row["away_goals"])
        else:
            update_team_stats(home, 1, row["home_goals"], row["away_goals"])
            update_team_stats(away, 1, row["away_goals"], row["home_goals"])

        sorted_teams = sorted(
            table.items(),
            key=lambda x: (
                -x[1]["points"],
                -x[1]["goal_diff"],
                -x[1]["goals_for"],
                x[0],
            ),
        )
        for rank, (team, stats) in enumerate(sorted_teams, 1):
            stats["rank"] = rank

    features_df = pd.DataFrame(features, index=df_sorted.index)
    return pd.concat([df_sorted, features_df], axis=1)


def run_feature_engineering(input_csv: str, output_csv: str, recent_window: int = 5, h2h_window: int = 5):
    """
    执行全部特征工程流程。
    """
    print("=" * 60)
    print("⚙️  开始特征工程处理")
    print("=" * 60)

    df = pd.read_csv(input_csv, parse_dates=["date"], encoding="utf-8-sig")
    original_cols = len(df.columns)
    print(f"原始数据: {len(df)} 场比赛")

    df = normalize_columns(df)
    df = add_season_column(df)
    df = df.sort_values("date").reset_index(drop=True)

    df = add_team_recent_form(df, window=recent_window)
    df = add_head_to_head(df, max_matches=h2h_window)
    df = add_league_position(df)

    # 最终按日期恢复整体时间顺序，方便后续模型训练
    df = df.sort_values("date").reset_index(drop=True)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"\n✅ 特征工程完成！处理后数据已保存至: {output_csv}")
    print(f"处理后列数: {len(df.columns)}")
    print(f"新增特征数: {len(df.columns) - original_cols}")


def main():
    parser = argparse.ArgumentParser(description="足球预测系统增强特征工程")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="输入 CSV 路径")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="输出 CSV 路径")
    parser.add_argument("--recent-window", type=int, default=5, help="近期状态窗口，默认 5 场")
    parser.add_argument("--h2h-window", type=int, default=5, help="历史交锋窗口，默认 5 场")
    args = parser.parse_args()

    run_feature_engineering(
        input_csv=args.input,
        output_csv=args.output,
        recent_window=args.recent_window,
        h2h_window=args.h2h_window,
    )


if __name__ == "__main__":
    main()
