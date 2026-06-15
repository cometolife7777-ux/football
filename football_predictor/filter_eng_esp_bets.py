# -*- coding: utf-8 -*-
"""
===============================================================================
主胜策略 · 英超/西甲过滤脚本
===============================================================================

用途：
    读取 home_win_model.py 生成的全联赛主胜回测明细，
    只保留英超和西甲的下注记录，
    重新计算投注笔数、胜率、总盈亏、ROI，
    并保存一份“英超西甲下注清单.csv”。

运行方式：
    python filter_eng_esp_bets.py

前置条件：
    先运行：
        python home_win_model.py --prob 0.55 --edge 0.03

默认读取：
    outputs/home_win_model/home_win_backtest_bets.csv
===============================================================================
"""

import os

import pandas as pd


BACKTEST_FILE = "outputs/home_win_model/home_win_backtest_bets.csv"
OUTPUT_DIR = "outputs/filtered_bets"
ALLOWED_LEAGUES = ["英超", "西甲"]
UNIT_BET = 20.0


def format_percent(value: float) -> str:
    """把 0.1234 格式化成 12.34%。"""
    return f"{value:.2%}"


def format_money(value: float) -> str:
    """把金额格式化成两位小数。"""
    return f"{value:.2f}"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(BACKTEST_FILE):
        print(f"❌ 找不到回测文件：{BACKTEST_FILE}，请先运行 home_win_model.py")
        return

    df = pd.read_csv(BACKTEST_FILE, parse_dates=["date"], encoding="utf-8-sig")

    required_cols = {
        "date", "league", "home_team", "away_team",
        "home_odds", "pred_home_p", "implied_home_p", "edge",
        "y_home_win", "profit",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        print(f"❌ 回测文件缺少必要列：{missing_cols}")
        return

    filtered_df = df[df["league"].isin(ALLOWED_LEAGUES)].copy()

    if filtered_df.empty:
        print(f"❌ 没有找到 {ALLOWED_LEAGUES} 的下注记录")
        return

    total_bets = len(filtered_df)
    win_rate = (filtered_df["y_home_win"] == 1).mean()
    total_profit = filtered_df["profit"].sum()
    total_stake = total_bets * UNIT_BET
    roi = total_profit / total_stake if total_stake else 0.0

    print("=" * 60)
    print("📊 英超/西甲主胜策略汇总")
    print("=" * 60)
    print(f"总投注笔数: {total_bets}")
    print(f"胜率: {win_rate:.2%}")
    print(f"总盈亏: {total_profit:.2f} 元")
    print(f"总投入: {total_stake:.2f} 元")
    print(f"ROI: {roi:.2%}")
    print("=" * 60)

    print("\n📌 分联赛表现")
    league_rows = []
    for league_name, group in filtered_df.groupby("league"):
        bets_count = len(group)
        league_profit = group["profit"].sum()
        league_win_rate = (group["y_home_win"] == 1).mean()
        league_roi = league_profit / (bets_count * UNIT_BET) if bets_count else 0.0
        league_rows.append({
            "联赛": league_name,
            "投注笔数": bets_count,
            "总盈亏": league_profit,
            "胜率": league_win_rate,
            "ROI": league_roi,
        })

    league_stats = pd.DataFrame(league_rows).sort_values("总盈亏", ascending=False).reset_index(drop=True)
    display_stats = league_stats.copy()
    display_stats["总盈亏"] = display_stats["总盈亏"].map(format_money)
    display_stats["胜率"] = display_stats["胜率"].map(format_percent)
    display_stats["ROI"] = display_stats["ROI"].map(format_percent)
    print(display_stats.to_string(index=False))

    output_cols = [
        "date", "league", "home_team", "away_team",
        "home_odds", "pred_home_p", "implied_home_p", "edge",
        "y_home_win", "profit",
    ]
    output_path = os.path.join(OUTPUT_DIR, "英超西甲下注清单.csv")
    filtered_df[output_cols].to_csv(output_path, index=False, encoding="utf-8-sig")

    summary_path = os.path.join(OUTPUT_DIR, "英超西甲联赛汇总.csv")
    league_stats.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"\n💾 下注清单已保存至：{output_path}")
    print(f"💾 联赛汇总已保存至：{summary_path}")


if __name__ == "__main__":
    main()
