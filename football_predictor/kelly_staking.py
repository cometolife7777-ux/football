"""
kelly_staking.py —— 凯利公式资金管理（参考用）

对每一条 S/A/B 信号计算：
  Kelly 比例 = (p * odds - 1) / (odds - 1)
  半凯利  = Kelly / 2

风险等级映射：
  S级 / 正常  → 半凯利
  A级 / 正常  → 1/4 凯利
  B级         → 1/8 凯利
  风险/高风险  → 不下注（0）

用法：
python kelly_staking.py
python kelly_staking.py --bankroll 10000
python kelly_staking.py --input outputs/signals/today_signals.csv
"""

import argparse
import os
from datetime import datetime

import pandas as pd

DEFAULT_INPUT = "outputs/signals/today_signals.csv"
DEFAULT_OUTPUT = "outputs/signals/today_kelly_staking.csv"

MIN_STAKE_PCT = 0.01   # 最小下注比例
MAX_STAKE_PCT = 0.10  # 单笔最大下注比例（防破产


def _normalize_signals(df):
    """兼容中英列名。"""
    if df.empty:
        return df
    col_map = {
        "日期": "date",
        "赛事日期": "event_date",
        "单子等级": "grade",
        "信号等级": "grade",
        "联赛": "league",
        "对阵": "match",
        "预测概率": "pred_prob",
        "主胜概率": "pred_prob",
        "所选方向": "direction",
        "信号状态": "signal_status",
        "风险提示": "risk_prompt",
        "赔率": "home_odds",
        "主队赔率": "home_odds",
    }
    rename = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename)
    return df


def _safe_float(v):
    try:
        if pd.isna(v):
            return None
        x = float(v)
        if x <= 0:
            return None
        return x
    except (ValueError, TypeError):
        return None


def _normalize_grade(val):
    s = str(val).strip().upper()
    if s.startswith("S"):
        return "S"
    if s.startswith("A"):
        return "A"
    if s.startswith("B"):
        return "B"
    if s.startswith("C"):
        return "C"
    return s or "-"


def kelly_ratio(p, odds):
    """计算 Kelly 比例，p ∈ (0,1)，odds > 1。"""
    if p is None or odds is None:
        return 0.0
    if odds <= 1.0 or p <= 0 or p >= 1:
        return 0.0
    if p * odds <= 1.0:
        return 0.0
    raw = (p * odds - 1.0) / (odds - 1.0)
    return max(0.0, min(raw, MAX_STAKE_PCT))


def risk_adjust(grade, signal_status, raw_kelly):
    """根据等级与信号状态映射到实际推荐比例。"""
    status = str(signal_status or "").strip()
    if "风险" in status or "高风险" in status or "reject" in status.lower():
        return 0.0, "风险/高风险→不下注"
    g = _normalize_grade(grade)
    if g == "S":
        return raw_kelly / 2.0, "S级→半凯利"
    if g == "A":
        return raw_kelly / 4.0, "A级→1/4凯利"
    if g == "B":
        return raw_kelly / 8.0, "B级→1/8凯利"
    return 0.0, "其他→不下注"


def build_staking_plan(input_path, bankroll):
    """生成下注计划表。"""
    if not os.path.exists(input_path):
        print(f"[警告] 未找到 {input_path}")
        return pd.DataFrame()

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    df = _normalize_signals(df)

    rows = []
    for _, r in df.iterrows():
        match = r.get("match", "")
        league = str(r.get("league", ""))
        grade_val = r.get("grade", "")
        signal_status = r.get("signal_status", "")
        p = _safe_float(r.get("pred_prob"))
        odds = _safe_float(r.get("home_odds"))
        if odds is None:
            # 再尝试兼容英文列 home_odds / 赔率
            odds = _safe_float(r.get("odds"))

        k_pct = kelly_ratio(p, odds)
        half_k = k_pct / 2.0 if k_pct > 0 else 0.0
        suggested_pct, risk_level = risk_adjust(grade_val, signal_status, k_pct)

        # 强制边界
        if suggested_pct > 0 and suggested_pct < MIN_STAKE_PCT:
            suggested_pct = MIN_STAKE_PCT if suggested_pct > 0 else 0.0
        if suggested_pct > MAX_STAKE_PCT:
            suggested_pct = MAX_STAKE_PCT

        stake_amount = round(suggested_pct * bankroll, 2) if suggested_pct > 0 else 0.0

        rows.append({
            "对阵": match,
            "联赛": league,
            "等级": _normalize_grade(grade_val),
            "信号状态": signal_status,
            "概率": round(p, 4) if p is not None else None,
            "赔率": round(odds, 2) if odds is not None else None,
            "kelly_pct": round(k_pct, 4),
            "half_kelly_pct": round(half_k, 4),
            "suggested_pct": round(suggested_pct, 4),
            "suggested_stake": stake_amount,
            "risk_level": risk_level,
        })

    return pd.DataFrame(rows)


def print_report(plan_df, bankroll):
    total = len(plan_df)
    if total == 0:
        print("=" * 70)
        print("📭 没有可下注的信号")
        print("=" * 70)
        return

    active = plan_df[plan_df["suggested_pct"] > 0]
    total_exposure = active["suggested_pct"].sum()
    total_stake = active["suggested_stake"].sum()

    print()
    print("=" * 70)
    print("🎰 凯利公式资金管理计划")
    print("=" * 70)
    print(f"  初始资金池：{bankroll:,.2f}")
    print(f"  总信号数：{total}   可下注：{len(active)}   今日总风险敞口：{total_exposure:.2%}")
    print(f"  今日建议总下注金额：{total_stake:,.2f}   单笔最大：MIN={MIN_STAKE_PCT:.0%} MAX={MAX_STAKE_PCT:.0%}")
    print(f"  生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 70)
    print(f"{'对阵':<24}{'等级':<6}{'赔率':<8}{'概率':<8}{'Kelly':<10}{'建议比例':<10}{'建议金额':<12}{'风险等级'}")
    print("-" * 70)
    for _, r in plan_df.iterrows():
        match_text = str(r["对阵"])[:22]
        odds_s = f"{r['赔率']:.2f}" if r["赔率"] is not None and r["赔率"] > 0 else "-"
        prob_s = f"{r['概率']:.2%}" if r["概率"] is not None else "-"
        stake_s = f"{r['suggested_stake']:,.2f}" if r["suggested_stake"] > 0 else "0.00"
        print(f"{match_text:<24}{str(r['等级']):<6}{odds_s:<8}{prob_s:<8}"
              f"{r['kelly_pct']:>7.2%}   {r['suggested_pct']:>7.2%}   {stake_s:<12}{r['risk_level']}")
    print()
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="凯利公式资金管理")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="today_signals.csv 路径")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="下注计划 CSV 输出路径")
    parser.add_argument("--bankroll", type=float, default=10000.0, help="初始资金池大小")
    args = parser.parse_args()

    plan_df = build_staking_plan(args.input, args.bankroll)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plan_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"[保存] 下注计划 → {args.output}（共 {len(plan_df)} 条）")

    print_report(plan_df, args.bankroll)


if __name__ == "__main__":
    main()
