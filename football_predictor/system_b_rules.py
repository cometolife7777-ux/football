# -*- coding: utf-8 -*-
"""
系统B · 规则过滤函数

系统B本身不训练模型，只读取系统A输出的模型信号：
    - pred_home_p
    - edge
    - home_odds
    - league

然后根据 rule_config.py 中的规则配置生成最终下注候选。
"""

import pandas as pd

from rule_config import RULE_SWITCH, SIGNAL_CONFIG


def filter_by_systemA_signal(df: pd.DataFrame) -> pd.DataFrame:
    """
    系统B核心过滤：依赖系统A模型信号 + 固定规则。

    df：读取自系统A输出的明细文件，需包含字段：
        league、pred_home_p、edge、home_odds
    """
    required_cols = {"league", "pred_home_p", "edge", "home_odds"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"系统B核心过滤失败，缺少必要字段：{missing}")

    if not RULE_SWITCH.get("core_rule", True):
        return pd.DataFrame(columns=df.columns)

    cfg = SIGNAL_CONFIG

    # 基础条件：联赛 + 概率 + 价值差 + 赔率区间
    cond_league = df["league"] == cfg["league"]
    cond_prob = df["pred_home_p"] >= cfg["prob_thresh"]
    cond_edge = df["edge"] >= cfg["edge_thresh"]
    cond_odds = (
        (df["home_odds"] >= cfg["odds_min"]) &
        (df["home_odds"] <= cfg["odds_max"])
    )

    final_cond = cond_league & cond_prob & cond_edge & cond_odds
    return df[final_cond].copy()


def system_b_extended_backtest(bet_df: pd.DataFrame, unit_bet: float = 20.0) -> None:
    """
    系统B扩展回测统计：
        - 全局胜率 / 盈亏 / ROI
        - 分联赛统计
        - 分赔率区间统计

    兼容字段：
        - 命中字段优先读取 y_win；如果没有，则读取 y_home_win
        - 盈亏字段读取 profit
    """
    if bet_df.empty:
        print("=" * 30)
        print("【系统B 全局回测结果】")
        print("总场次: 0")
        print("胜率: 0.00%")
        print("总盈亏: 0.00")
        print("ROI: 0.00%")
        print("=" * 30)
        print("\n【分联赛统计】")
        print("无符合条件记录")
        print("\n【分赔率区间统计】")
        print("无符合条件记录")
        return

    df = bet_df.copy()
    win_col = "y_win" if "y_win" in df.columns else "y_home_win"
    required_cols = {"league", "home_odds", "profit", win_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"系统B扩展回测失败，缺少必要字段：{missing}")

    print("=" * 30)
    print("【系统B 全局回测结果】")
    print(f"总场次: {len(df)}")
    print(f"胜率: {df[win_col].mean():.2%}")
    total_profit = df["profit"].sum()
    print(f"总盈亏: {total_profit:.2f}")
    roi = total_profit / (len(df) * unit_bet) if len(df) > 0 else 0
    print(f"ROI: {roi:.2%}")
    print("=" * 30)

    print("\n【分联赛统计】")
    for league in df["league"].dropna().unique():
        sub = df[df["league"] == league]
        sub_profit = sub["profit"].sum()
        sub_roi = sub_profit / (len(sub) * unit_bet) if len(sub) > 0 else 0
        print(f"{league} | 场次:{len(sub)} | 胜率:{sub[win_col].mean():.2%} | ROI:{sub_roi:.2%}")

    print("\n【分赔率区间统计】")
    bins = [1.0, 2.0, 3.0, 100]
    df["赔率区间"] = pd.cut(df["home_odds"], bins=bins)
    for area in df["赔率区间"].dropna().unique():
        sub = df[df["赔率区间"] == area]
        sub_profit = sub["profit"].sum()
        sub_roi = sub_profit / (len(sub) * unit_bet) if len(sub) > 0 else 0
        print(f"{area} | 场次:{len(sub)} | 胜率:{sub[win_col].mean():.2%} | ROI:{sub_roi:.2%}")
