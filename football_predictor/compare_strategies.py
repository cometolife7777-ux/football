# -*- coding: utf-8 -*-
"""
===============================================================================
主胜策略 · 多策略效果对比
===============================================================================

用途：
    读取 home_win_model.py 生成的全联赛主胜回测明细：
        outputs/home_win_model/home_win_backtest_bets.csv

    然后在不重新训练模型的情况下，对比多组过滤条件：
    - 英超/西甲组合
    - 不同 pred_home_p 门槛
    - 不同 edge 门槛
    - 不同赔率区间

输出：
    outputs/strategy_comparison/strategy_comparison.csv
    outputs/strategy_comparison/best_strategy_bets.csv
===============================================================================
"""

import os
import argparse

import pandas as pd


BACKTEST_FILE = "outputs/home_win_model/home_win_backtest_bets.csv"
OUTPUT_DIR = "outputs/strategy_comparison"
UNIT_BET = 20.0


STRATEGIES = [
    {
        "name": "默认_英超西甲_宽松",
        "leagues": ["英超", "西甲"],
        "prob": 0.55,
        "edge": 0.03,
        "min_odds": 1.0,
        "max_odds": 99.0,
    },
    {
        "name": "高级_英超西甲_赔率区间",
        "leagues": ["英超", "西甲"],
        "prob": 0.55,
        "edge": 0.02,
        "min_odds": 1.8,
        "max_odds": 2.5,
    },
    {
        "name": "稳健_英超西甲_高概率",
        "leagues": ["英超", "西甲"],
        "prob": 0.60,
        "edge": 0.03,
        "min_odds": 1.8,
        "max_odds": 2.5,
    },
    {
        "name": "英超单联赛_赔率区间",
        "leagues": ["英超"],
        "prob": 0.55,
        "edge": 0.02,
        "min_odds": 1.8,
        "max_odds": 2.5,
    },
    {
        "name": "西甲单联赛_赔率区间",
        "leagues": ["西甲"],
        "prob": 0.55,
        "edge": 0.02,
        "min_odds": 1.8,
        "max_odds": 2.5,
    },
    {
        "name": "英超西甲_更高价值差",
        "leagues": ["英超", "西甲"],
        "prob": 0.55,
        "edge": 0.05,
        "min_odds": 1.8,
        "max_odds": 2.5,
    },
]


def calc_max_drawdown(profits: pd.Series) -> float:
    """按累计盈亏曲线计算最大金额回撤。"""
    cumulative = profits.cumsum()
    running_max = cumulative.cummax()
    drawdown = running_max - cumulative
    return float(drawdown.max()) if len(drawdown) else 0.0


def apply_strategy(df: pd.DataFrame, strategy: dict) -> pd.DataFrame:
    """按一组策略条件过滤下注明细。"""
    mask = (
        df["league"].isin(strategy["leagues"]) &
        (df["pred_home_p"] > strategy["prob"]) &
        (df["edge"] > strategy["edge"]) &
        (df["home_odds"] >= strategy["min_odds"]) &
        (df["home_odds"] <= strategy["max_odds"])
    )
    return df[mask].copy().sort_values("date").reset_index(drop=True)


def summarize_strategy(name: str, bets: pd.DataFrame) -> dict:
    """计算单个策略的核心指标。"""
    n_bets = len(bets)
    if n_bets == 0:
        return {
            "strategy": name,
            "bets": 0,
            "win_rate": 0.0,
            "total_profit": 0.0,
            "total_stake": 0.0,
            "roi": 0.0,
            "max_drawdown": 0.0,
            "avg_profit": 0.0,
        }

    total_profit = float(bets["profit"].sum())
    total_stake = n_bets * UNIT_BET
    return {
        "strategy": name,
        "bets": n_bets,
        "win_rate": float((bets["y_home_win"] == 1).mean()),
        "total_profit": total_profit,
        "total_stake": total_stake,
        "roi": total_profit / total_stake,
        "max_drawdown": calc_max_drawdown(bets["profit"]),
        "avg_profit": float(bets["profit"].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="主胜策略多策略效果对比")
    parser.add_argument("--file", default=BACKTEST_FILE, help="要读取的主胜回测明细 CSV")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(args.file):
        print(f"❌ 找不到回测文件：{args.file}，请先运行主胜模型脚本")
        return

    df = pd.read_csv(args.file, parse_dates=["date"], encoding="utf-8-sig")

    required_cols = {
        "date", "league", "home_team", "away_team",
        "home_odds", "pred_home_p", "edge", "y_home_win", "profit",
    }
    missing = required_cols - set(df.columns)
    if missing:
        print(f"❌ 回测文件缺少必要列：{missing}")
        return

    rows = []
    strategy_bets = {}
    for strategy in STRATEGIES:
        bets = apply_strategy(df, strategy)
        strategy_bets[strategy["name"]] = bets
        row = summarize_strategy(strategy["name"], bets)
        row.update({
            "leagues": ",".join(strategy["leagues"]),
            "prob": strategy["prob"],
            "edge": strategy["edge"],
            "min_odds": strategy["min_odds"],
            "max_odds": strategy["max_odds"],
        })
        rows.append(row)

    result = pd.DataFrame(rows)
    result = result.sort_values(["roi", "total_profit"], ascending=False).reset_index(drop=True)

    print("=" * 80)
    print("📊 多策略效果对比")
    print("=" * 80)

    display = result.copy()
    display["win_rate"] = display["win_rate"].map(lambda x: f"{x:.2%}")
    display["roi"] = display["roi"].map(lambda x: f"{x:.2%}")
    display["total_profit"] = display["total_profit"].map(lambda x: f"{x:.2f}")
    display["max_drawdown"] = display["max_drawdown"].map(lambda x: f"{x:.2f}")
    display["avg_profit"] = display["avg_profit"].map(lambda x: f"{x:.2f}")
    print(display[[
        "strategy", "bets", "win_rate", "total_profit",
        "roi", "max_drawdown", "avg_profit",
        "leagues", "prob", "edge", "min_odds", "max_odds",
    ]].to_string(index=False))

    comparison_path = os.path.join(OUTPUT_DIR, "strategy_comparison.csv")
    result.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    best_name = result.iloc[0]["strategy"] if len(result) else ""
    best_bets = strategy_bets.get(best_name, pd.DataFrame())
    best_path = os.path.join(OUTPUT_DIR, "best_strategy_bets.csv")
    best_bets.to_csv(best_path, index=False, encoding="utf-8-sig")

    print(f"\n✅ 最优策略：{best_name}")
    print(f"💾 策略对比报表已保存：{comparison_path}")
    print(f"💾 最优策略下注明细已保存：{best_path}")


if __name__ == "__main__":
    main()
