# -*- coding: utf-8 -*-
"""
系统B · 分级风控与单日上限控制
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

from rule_config import RISK_CONFIG


DAILY_STATS_PATH = Path("outputs/system_b/daily_stats.csv")


def get_current_daily_stats() -> dict:
    """
    获取当日已使用风控额度。

    如果没有实盘记录文件，则默认当天已投注 0 场、0 元。
    daily_stats.csv 可选字段：
        date, used_bets, used_stake
    """
    today = datetime.now().strftime("%Y-%m-%d")
    default_stats = {"date": today, "used_bets": 0, "used_stake": 0.0}

    if not DAILY_STATS_PATH.exists():
        return default_stats

    df = pd.read_csv(DAILY_STATS_PATH, encoding="utf-8-sig")
    if df.empty or "date" not in df.columns:
        return default_stats

    today_df = df[df["date"].astype(str) == today]
    if today_df.empty:
        return default_stats

    row = today_df.iloc[-1]
    return {
        "date": today,
        "used_bets": int(row.get("used_bets", 0)),
        "used_stake": float(row.get("used_stake", 0.0)),
    }


def assign_risk_level(row: pd.Series) -> str:
    """
    按模型概率和 edge 给信号分级。

    S：强信号
    A：合格信号
    B：弱合格信号
    """
    prob = float(row["pred_home_p"])
    edge = float(row["edge"])

    if prob >= 0.70 and edge >= 0.10:
        return "S"
    if prob >= 0.65 and edge >= 0.05:
        return "A"
    return "B"


def apply_risk_control(
    target_df: pd.DataFrame,
    active_mode: str = "stable",
    current_daily_stats: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    执行分级风控与单日上限控制。

    返回：
        filtered_df, risk_report
    """
    cfg = RISK_CONFIG.get(active_mode)
    if cfg is None:
        raise ValueError(f"未知风控模式：{active_mode}")

    if current_daily_stats is None:
        current_daily_stats = get_current_daily_stats()

    report = {
        "mode": active_mode,
        "original_count": len(target_df),
        "filtered_count": 0,
        "max_daily_bets": cfg["max_daily_bets"],
        "used_bets": current_daily_stats.get("used_bets", 0),
        "reasons": [],
    }

    if target_df.empty:
        report["reasons"].append("规则过滤后无候选赛事")
        return target_df.copy(), report

    df = target_df.copy()
    df["风控档位"] = df.apply(assign_risk_level, axis=1)
    df["风控模式"] = active_mode
    df["风控评分"] = pd.to_numeric(df["pred_home_p"], errors="coerce") + pd.to_numeric(df["edge"], errors="coerce")
    df["建议投注金额"] = float(cfg["unit_bet"])
    df["实际投注金额"] = float(cfg["unit_bet"])

    before_level = len(df)
    df = df[df["风控档位"].isin(cfg["allowed_levels"])].copy()
    if len(df) < before_level:
        report["reasons"].append(f"过滤不允许档位：{before_level - len(df)} 场")

    if "date" in df.columns:
        df["_match_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    else:
        df["_match_date"] = current_daily_stats.get("date", datetime.now().strftime("%Y-%m-%d"))

    selected = []
    for match_date, group in df.groupby("_match_date", dropna=False):
        used_bets = current_daily_stats.get("used_bets", 0) if match_date == current_daily_stats.get("date") else 0
        remaining = max(int(cfg["max_daily_bets"]) - int(used_bets), 0)
        group = group.sort_values(["风控档位", "风控评分"], ascending=[True, False])

        if remaining <= 0:
            report["reasons"].append(f"{match_date} 单日额度已用完")
            continue

        if len(group) > remaining:
            report["reasons"].append(f"{match_date} 超过单日上限，保留 {remaining}/{len(group)} 场")
        selected.append(group.head(remaining))

    if selected:
        filtered_df = pd.concat(selected, ignore_index=True)
    else:
        filtered_df = df.iloc[0:0].copy()

    filtered_df = filtered_df.drop(columns=["_match_date"], errors="ignore")
    filtered_df["风控说明"] = filtered_df["风控档位"].map({
        "S": "强信号：高概率且高edge",
        "A": "稳健信号：满足当前模式要求",
        "B": "弱合格信号：仅激进模式使用",
    })

    report["filtered_count"] = len(filtered_df)
    return filtered_df, report
