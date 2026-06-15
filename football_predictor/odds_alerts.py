"""
odds_alerts.py —— 赔率异常检测与告警

检测以下异常：
  1) 赔率缺失或等于默认值
  2) 赔率剧烈变化（|final - init| / init > 20%）
  3) 隐含胜率（1/odds）与模型预测概率偏差过大
  4) 低赔率高风险（主胜赔率 < 1.30 且模型预测概率 < 0.70）

用法：
python odds_alerts.py
python odds_alerts.py --input fixture_with_odds.csv --threshold 0.15
python odds_alerts.py --high-only
"""

import argparse
import os
from datetime import datetime

import pandas as pd

DEFAULT_INPUT = "fixture_with_odds.csv"
DEFAULT_OUTPUT = "outputs/odds/odds_alerts.csv"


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


def detect_odds_issues(input_path, threshold=0.15):
    """扫描 fixture CSV 并返回告警 DataFrame。"""
    if not os.path.exists(input_path):
        print(f"[警告] 未找到 {input_path}")
        return pd.DataFrame(columns=[
            "match", "home_team", "away_team", "league", "date",
            "issue_type", "detail", "severity",
        ])

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    # 兼容中英列名
    col_map = {
        "主胜初始赔率": "init_home_odds",
        "主胜最终赔率": "final_home_odds",
        "平局初始赔率": "init_draw_odds",
        "平局最终赔率": "final_draw_odds",
        "客胜初始赔率": "init_away_odds",
        "客胜最终赔率": "final_away_odds",
        "主队": "home_team",
        "客队": "away_team",
        "联赛": "league",
        "对阵": "match",
        "日期": "date",
        "赛事日期": "date",
    }
    rename = {k: v for k, v in col_map.items() if k in df.columns}
    if rename:
        df = df.rename(columns=rename)

    alerts = []

    for _, row in df.iterrows():
        home_team = str(row.get("home_team", "")) if pd.notna(row.get("home_team")) else ""
        away_team = str(row.get("away_team", "")) if pd.notna(row.get("away_team")) else ""
        match = row.get("match") if pd.notna(row.get("match")) else f"{home_team} vs {away_team}"
        league = str(row.get("league", "")) if pd.notna(row.get("league")) else ""
        date_val = row.get("date", "") if pd.notna(row.get("date")) else ""

        init_h = _safe_float(row.get("init_home_odds"))
        final_h = _safe_float(row.get("final_home_odds"))
        pred_prob = _safe_float(row.get("pred_prob")) if "pred_prob" in df.columns else None
        if pred_prob is None and "home_win_prob" in df.columns:
            pred_prob = _safe_float(row.get("home_win_prob"))

        # 1) 赔率缺失 / 默认值（1.00 或 0）
        if init_h is None or final_h is None or init_h <= 1.0 or final_h <= 1.0:
            alerts.append({
                "match": match, "home_team": home_team, "away_team": away_team,
                "league": league, "date": date_val,
                "issue_type": "赔率缺失/默认值",
                "detail": f"init_home={row.get('init_home_odds')} final_home={row.get('final_home_odds')}",
                "severity": "high",
            })
            continue

        # 2) 赔率剧烈变化
        change_pct = abs(final_h - init_h) / init_h if init_h > 0 else 0
        if change_pct > 0.20:
            direction = "升" if final_h > init_h else "降"
            alerts.append({
                "match": match, "home_team": home_team, "away_team": away_team,
                "league": league, "date": date_val,
                "issue_type": "赔率剧烈变化",
                "detail": f"{init_h:.2f} → {final_h:.2f}（{direction}{change_pct:.1%}）",
                "severity": "medium",
            })

        # 3) 赔率隐含胜率 vs 模型预测概率错位
        implied_prob = 1.0 / final_h if final_h > 0 else 0
        if pred_prob is not None and abs(implied_prob - pred_prob) > threshold:
            diff = implied_prob - pred_prob
            direction = "赔率看好" if diff > 0 else "模型看好"
            alerts.append({
                "match": match, "home_team": home_team, "away_team": away_team,
                "league": league, "date": date_val,
                "issue_type": "赔率/概率错位",
                "detail": (f"隐含胜率={implied_prob:.2%} 模型预测={pred_prob:.2%} "
                           f"偏差={abs(diff):.2%}（{direction}）"),
                "severity": "medium",
            })

        # 4) 低赔率高风险
        if final_h < 1.30 and (pred_prob is None or pred_prob < 0.70):
            prob_info = f"{pred_prob:.2%}" if pred_prob is not None else "未知"
            alerts.append({
                "match": match, "home_team": home_team, "away_team": away_team,
                "league": league, "date": date_val,
                "issue_type": "低赔高风险",
                "detail": f"赔率={final_h:.2f} 模型概率={prob_info}",
                "severity": "high",
            })

    return pd.DataFrame(alerts, columns=[
        "match", "home_team", "away_team", "league", "date",
        "issue_type", "detail", "severity",
    ])


def print_report(alert_df, high_only=False):
    total = len(alert_df)
    if total == 0:
        print("=" * 70)
        print("✅ 未发现赔率异常")
        print("=" * 70)
        return

    hi = alert_df[alert_df["severity"] == "high"]
    md = alert_df[alert_df["severity"] == "medium"]
    lo = alert_df[alert_df["severity"] == "low"]

    print()
    print("=" * 70)
    print("⚠️  赔率异常告警报告")
    print("=" * 70)
    print(f"  总告警数：{total}   高优先级：{len(hi)}   中优先级：{len(md)}   低优先级：{len(lo)}")
    print(f"  生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 70)

    display = alert_df if not high_only else hi
    if display.empty:
        print("  无匹配告警")
        print("=" * 70)
        return

    # 按优先级分组输出
    sev_order = ["high", "medium", "low"]
    sev_label = {"high": "🔴 高优先级", "medium": "🟡 中优先级", "low": "🟢 低优先级"}
    for sev in sev_order:
        sub = display[display["severity"] == sev]
        if sub.empty:
            continue
        print(f"\n{sev_label[sev]}（{len(sub)} 条）")
        for _, r in sub.iterrows():
            line = f"  · {r['match']}"
            if r.get("league"):
                line += f"  [{r['league']}]"
            line += f"  - {r['issue_type']}：{r['detail']}"
            print(line)

    print()
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="赔率异常检测与告警")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="fixture_with_odds.csv 路径")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="告警 CSV 输出路径")
    parser.add_argument("--threshold", type=float, default=0.15,
                        help="赔率隐含胜率与模型概率错位阈值（默认 0.15 = 15%%）")
    parser.add_argument("--high-only", action="store_true", help="仅打印高优先级告警")
    args = parser.parse_args()

    alert_df = detect_odds_issues(args.input, threshold=args.threshold)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    alert_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"[保存] 告警清单 → {args.output}（共 {len(alert_df)} 条）")

    print_report(alert_df, high_only=args.high_only)


if __name__ == "__main__":
    main()
