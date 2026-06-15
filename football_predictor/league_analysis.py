# -*- coding: utf-8 -*-
"""
===============================================================================
主胜回测 · 按联赛分析脚本
===============================================================================

用途：
    读取 home_win_model.py 生成的主胜回测明细，
    按联赛统计投注笔数、胜率、总盈亏、平均每注盈亏、ROI、最大回撤。

默认读取：
    outputs/home_win_model/home_win_backtest_bets.csv

也可以指定其它阈值文件，例如：
    python league_analysis.py --file outputs/home_win_model/home_win_backtest_bets_prob60_edge5_bet20.csv

输出：
    outputs/league_analysis/league_performance.csv
===============================================================================
"""

import argparse
import os

import pandas as pd


DEFAULT_BACKTEST_FILE = "outputs/home_win_model/home_win_backtest_bets.csv"
OUTPUT_DIR = "outputs/league_analysis"
UNIT_BET = 20.0


def calculate_max_drawdown(profit_series: pd.Series) -> float:
    """
    最大回撤按“累计盈亏曲线”计算：
        历史最高累计盈亏 - 当前累计盈亏

    返回最大金额回撤，不是百分比。
    """
    cumulative = profit_series.cumsum()
    running_max = cumulative.cummax()
    drawdown = running_max - cumulative
    return float(drawdown.max()) if len(drawdown) else 0.0


def analyze_by_league(backtest_file: str, unit_bet: float = UNIT_BET) -> pd.DataFrame:
    """
    读取回测明细，并按 league 分组统计。
    """
    if not os.path.exists(backtest_file):
        raise FileNotFoundError(f"找不到回测文件：{backtest_file}，请先运行 home_win_model.py")

    df = pd.read_csv(backtest_file, parse_dates=["date"], encoding="utf-8-sig")

    required_cols = {"league", "profit", "result", "date"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"回测文件缺少必要列：{missing_cols}")

    if df.empty:
        return pd.DataFrame(columns=[
            "league", "bets_count", "win_rate", "total_profit",
            "avg_profit_per_bet", "total_stake", "roi", "max_drawdown"
        ])

    rows = []
    for league_name, group in df.sort_values("date").groupby("league"):
        bets_count = len(group)
        total_profit = float(group["profit"].sum())
        avg_profit = float(group["profit"].mean())
        win_rate = float((group["result"] == 1).mean())
        total_stake = bets_count * unit_bet
        roi = total_profit / total_stake if total_stake else 0.0
        max_drawdown = calculate_max_drawdown(group["profit"])

        rows.append({
            "league": league_name,
            "bets_count": bets_count,
            "win_rate": win_rate,
            "total_profit": total_profit,
            "avg_profit_per_bet": avg_profit,
            "total_stake": total_stake,
            "roi": roi,
            "max_drawdown": max_drawdown,
        })

    league_stats = pd.DataFrame(rows)
    league_stats = league_stats.sort_values("total_profit", ascending=False).reset_index(drop=True)
    return league_stats


def print_report(league_stats: pd.DataFrame, backtest_file: str):
    """
    终端打印易读报告。
    """
    print("=" * 72)
    print("📊 各联赛主胜策略表现统计")
    print("=" * 72)
    print(f"数据文件：{backtest_file}")

    if league_stats.empty:
        print("\n没有投注记录，无法统计。")
        return

    display_df = league_stats.copy()
    display_df["win_rate"] = display_df["win_rate"].map(lambda x: f"{x:.1%}")
    display_df["roi"] = display_df["roi"].map(lambda x: f"{x:.1%}")
    display_df["total_profit"] = display_df["total_profit"].map(lambda x: f"{x:.2f}")
    display_df["avg_profit_per_bet"] = display_df["avg_profit_per_bet"].map(lambda x: f"{x:.2f}")
    display_df["total_stake"] = display_df["total_stake"].map(lambda x: f"{x:.2f}")
    display_df["max_drawdown"] = display_df["max_drawdown"].map(lambda x: f"{x:.2f}")
    print("\n" + display_df.to_string(index=False))

    profitable = league_stats[league_stats["roi"] > 0].copy()
    filtered = league_stats[league_stats["roi"] <= 0].copy()

    print("\n✅ 建议优先关注的联赛（ROI > 0）：")
    if profitable.empty:
        print("暂无。当前这组阈值下，没有联赛实现正 ROI。")
    else:
        show_cols = ["league", "bets_count", "win_rate", "roi", "total_profit"]
        tmp = profitable[show_cols].copy()
        tmp["win_rate"] = tmp["win_rate"].map(lambda x: f"{x:.1%}")
        tmp["roi"] = tmp["roi"].map(lambda x: f"{x:.1%}")
        tmp["total_profit"] = tmp["total_profit"].map(lambda x: f"{x:.2f}")
        print(tmp.to_string(index=False))

    print("\n❌ 建议过滤或谨慎的联赛（ROI <= 0）：")
    if filtered.empty:
        print("暂无。当前这组阈值下，所有联赛 ROI 都为正。")
    else:
        show_cols = ["league", "bets_count", "win_rate", "roi", "total_profit"]
        tmp = filtered[show_cols].copy()
        tmp["win_rate"] = tmp["win_rate"].map(lambda x: f"{x:.1%}")
        tmp["roi"] = tmp["roi"].map(lambda x: f"{x:.1%}")
        tmp["total_profit"] = tmp["total_profit"].map(lambda x: f"{x:.2f}")
        print(tmp.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="按联赛分析主胜回测表现")
    parser.add_argument("--file", default=DEFAULT_BACKTEST_FILE, help="要分析的回测明细 CSV 文件")
    parser.add_argument("--bet", type=float, default=UNIT_BET, help="每注金额，默认 20 元")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        league_stats = analyze_by_league(args.file, unit_bet=args.bet)
    except Exception as exc:
        print(f"❌ {exc}")
        return

    print_report(league_stats, args.file)

    output_path = os.path.join(OUTPUT_DIR, "league_performance.csv")
    league_stats.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 联赛表现明细已保存至：{output_path}")


if __name__ == "__main__":
    main()
