# -*- coding: utf-8 -*-
"""
===============================================================================
主胜策略 · 多联赛高级过滤脚本
===============================================================================

用途：
    读取主胜模型生成的回测明细，
    按不同联赛的独立参数做下注过滤：

    - 每个联赛可以单独配置 pred_home_p / edge 门槛；
    - 每个联赛可以单独配置主胜赔率区间；
    - 输出整体统计、分联赛统计、下注清单。

默认读取：
    outputs/home_win_model/home_win_backtest_bets.csv

运行示例：
    python advanced_filter_eng_esp_bets.py

    python advanced_filter_eng_esp_bets.py
    python advanced_filter_eng_esp_bets.py --eng-prob 0.55 --eng-edge 0.02 --esp-prob 0.60 --esp-edge 0.03
===============================================================================
"""

import argparse
import os

import pandas as pd

from rule_config import RULE_SWITCH, SIGNAL_CONFIG
from system_b_rules import filter_by_systemA_signal, system_b_extended_backtest


BACKTEST_FILE = "outputs/home_win_model/home_win_backtest_bets.csv"
OUTPUT_DIR = "outputs/advanced_filtered_bets"
UNIT_BET = 20.0


def get_default_league_config():
    """从系统B规则总配置生成默认联赛过滤参数。"""
    if not RULE_SWITCH.get("core_rule", True):
        return {}

    league = SIGNAL_CONFIG["league"]
    return {
        league: {
            "prob_thresh": SIGNAL_CONFIG["prob_thresh"],
            "edge_thresh": SIGNAL_CONFIG["edge_thresh"],
            "odds_min": SIGNAL_CONFIG["odds_min"],
            "odds_max": SIGNAL_CONFIG["odds_max"],
        }
    }


def fmt_pct(value: float) -> str:
    """格式化百分比。"""
    return f"{value:.2%}"


def fmt_money(value: float) -> str:
    """格式化金额。"""
    return f"{value:.2f}"


def build_league_config(args):
    """基于系统B规则总配置，并用命令行参数覆盖英超 / 西甲 / 德甲配置。"""
    config = {league: values.copy() for league, values in get_default_league_config().items()}

    overrides = {
        "英超": {
            "prob_thresh": args.eng_prob,
            "edge_thresh": args.eng_edge,
            "odds_min": args.eng_min_odds,
            "odds_max": args.eng_max_odds,
        },
        "西甲": {
            "prob_thresh": args.esp_prob,
            "edge_thresh": args.esp_edge,
            "odds_min": args.esp_min_odds,
            "odds_max": args.esp_max_odds,
        },
        "德甲": {
            "prob_thresh": args.ger_prob,
            "edge_thresh": args.ger_edge,
            "odds_min": args.ger_min_odds,
            "odds_max": args.ger_max_odds,
        },
    }

    for league, league_overrides in overrides.items():
        has_override = any(value is not None for value in league_overrides.values())
        if league not in config and not has_override:
            continue
        if league not in config and has_override:
            config[league] = {}
        for key, value in league_overrides.items():
            if value is not None:
                config[league][key] = value

    return config


def has_cli_overrides(args) -> bool:
    """判断是否通过命令行临时覆盖了系统B默认规则。"""
    override_fields = [
        "eng_prob", "eng_edge", "eng_min_odds", "eng_max_odds",
        "esp_prob", "esp_edge", "esp_min_odds", "esp_max_odds",
        "ger_prob", "ger_edge", "ger_min_odds", "ger_max_odds",
        "min_odds", "max_odds",
    ]
    return any(getattr(args, field) is not None for field in override_fields)


def main():
    parser = argparse.ArgumentParser(description="多联赛主胜下注高级过滤脚本")
    parser.add_argument("--eng-prob", type=float, default=None, help="英超主胜概率门槛，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--eng-edge", type=float, default=None, help="英超价值差门槛，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--eng-min-odds", type=float, default=None, help="英超最低主胜赔率，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--eng-max-odds", type=float, default=None, help="英超最高主胜赔率，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--esp-prob", type=float, default=None, help="西甲主胜概率门槛，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--esp-edge", type=float, default=None, help="西甲价值差门槛，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--esp-min-odds", type=float, default=None, help="西甲最低主胜赔率，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--esp-max-odds", type=float, default=None, help="西甲最高主胜赔率，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--ger-prob", type=float, default=None, help="德甲主胜概率门槛，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--ger-edge", type=float, default=None, help="德甲价值差门槛，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--ger-min-odds", type=float, default=None, help="德甲最低主胜赔率，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--ger-max-odds", type=float, default=None, help="德甲最高主胜赔率，默认读取 LEAGUE_CONFIG")
    parser.add_argument("--min-odds", type=float, default=None, help="兼容旧参数：同时覆盖所有联赛最低主胜赔率")
    parser.add_argument("--max-odds", type=float, default=None, help="兼容旧参数：同时覆盖所有联赛最高主胜赔率")
    parser.add_argument("--file", default=BACKTEST_FILE, help="要读取的主胜回测明细 CSV")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(args.file):
        print(f"❌ 找不到回测文件：{args.file}，请先运行 home_win_model.py")
        return

    df = pd.read_csv(args.file, parse_dates=["date"], encoding="utf-8-sig")

    required_cols = {
        "date", "league", "home_team", "away_team",
        "home_odds", "draw_odds", "away_odds",
        "pred_home_p", "implied_home_p", "edge",
        "y_home_win", "profit",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        print(f"❌ 回测文件缺少必要列：{missing_cols}")
        return

    if not has_cli_overrides(args):
        league_config = build_league_config(args)
        filtered_df = filter_by_systemA_signal(df)
    else:
        league_config = build_league_config(args)
        if args.min_odds is not None:
            for cfg in league_config.values():
                cfg["odds_min"] = args.min_odds
        if args.max_odds is not None:
            for cfg in league_config.values():
                cfg["odds_max"] = args.max_odds

        filters = []
        for league_name, cfg in league_config.items():
            league_filter = (
                (df["league"] == league_name) &
                (df["pred_home_p"] >= cfg["prob_thresh"]) &
                (df["edge"] >= cfg["edge_thresh"]) &
                (df["home_odds"] >= cfg["odds_min"]) &
                (df["home_odds"] <= cfg["odds_max"])
            )
            filters.append(league_filter)

        if filters:
            combined_filter = filters[0]
            for league_filter in filters[1:]:
                combined_filter = combined_filter | league_filter
            filtered_df = df[combined_filter].copy()
        else:
            filtered_df = df.iloc[0:0].copy()

    total_bets = len(filtered_df)
    win_rate = (filtered_df["y_home_win"] == 1).mean() if total_bets else 0.0
    total_profit = filtered_df["profit"].sum() if total_bets else 0.0
    total_stake = total_bets * UNIT_BET
    roi = total_profit / total_stake if total_stake else 0.0

    print("=" * 72)
    print("📊 多联赛主胜高级过滤结果")
    print("=" * 72)
    print("下注条件:")
    for league_name, cfg in league_config.items():
        print(
            f"  {league_name}: pred >= {cfg['prob_thresh']:.0%}, "
            f"edge >= {cfg['edge_thresh']:.1%}, "
            f"odds [{cfg['odds_min']}, {cfg['odds_max']}]"
        )
    print("-" * 72)
    print(f"投注笔数: {total_bets}")
    print(f"胜率: {win_rate:.2%}")
    print(f"总盈亏: {total_profit:.2f} 元")
    print(f"总投入: {total_stake:.2f} 元")
    print(f"ROI: {roi:.2%}")
    print("=" * 72)

    print("\n📌 分联赛表现")
    if filtered_df.empty:
        print("没有符合条件的下注记录。")
    else:
        rows = []
        for league_name, group in filtered_df.groupby("league"):
            cfg = league_config.get(league_name, {})
            bets_count = len(group)
            league_profit = group["profit"].sum()
            league_win_rate = (group["y_home_win"] == 1).mean()
            league_roi = league_profit / (bets_count * UNIT_BET) if bets_count else 0.0
            rows.append({
                "联赛": league_name,
                "投注笔数": bets_count,
                "总盈亏": league_profit,
                "胜率": league_win_rate,
                "ROI": league_roi,
                "prob_thresh": cfg.get("prob_thresh"),
                "edge_thresh": cfg.get("edge_thresh"),
                "odds_min": cfg.get("odds_min"),
                "odds_max": cfg.get("odds_max"),
            })

        league_stats = pd.DataFrame(rows).sort_values("总盈亏", ascending=False).reset_index(drop=True)
        display_stats = league_stats.copy()
        display_stats["总盈亏"] = display_stats["总盈亏"].map(fmt_money)
        display_stats["胜率"] = display_stats["胜率"].map(fmt_pct)
        display_stats["ROI"] = display_stats["ROI"].map(fmt_pct)
        print(display_stats.to_string(index=False))

        summary_path = os.path.join(OUTPUT_DIR, "高级过滤联赛汇总.csv")
        league_stats.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"💾 联赛汇总已保存至：{summary_path}")

    print()
    system_b_extended_backtest(filtered_df, unit_bet=UNIT_BET)

    output_cols = [
        "date", "league", "home_team", "away_team",
        "home_odds", "draw_odds", "away_odds",
        "pred_home_p", "implied_home_p", "edge",
        "y_home_win", "profit",
    ]
    detail_path = os.path.join(OUTPUT_DIR, "高级过滤下注清单.csv")
    filtered_df[output_cols].to_csv(detail_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 下注清单已保存至：{detail_path}")


if __name__ == "__main__":
    main()
