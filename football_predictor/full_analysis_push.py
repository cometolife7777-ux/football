"""
full_analysis_push.py —— 胜平负三方向完整分析日报

说明：
  daily_push.py 输出"主胜信号视角"的精简推送。
  本文件输出"胜平负三方向"完整分析，每场给出：
    • 主胜 / 平局 / 客胜 三方向概率
    • 每个方向的强度评级（S/A/B/C）
    • 推断首选比分（基于主胜概率 + 泊松近似）
    • 风险提示 + 风险标签
    • 累计战绩 + 免责声明

用法：
  python full_analysis_push.py              # 打印并保存 reports/YYYY-MM-DD_full_report.md
  python full_analysis_push.py --print      # 仅打印
  python full_analysis_push.py --save       # 仅保存文件
  python full_analysis_push.py --limit 10   # 只输出前 N 场
"""

import os
import sys
import math
import argparse
from datetime import datetime
from collections import defaultdict

import pandas as pd

# ======== 路径 ========
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SIGNAL_FILE = os.path.join(PROJECT_ROOT, "outputs", "signals", "today_signals.csv")
STATS_FILE = os.path.join(PROJECT_ROOT, "outputs", "stats", "match_result.csv")
REPORT_DIR = os.path.join(PROJECT_ROOT, "outputs", "reports")

DISCLAIMER = "⚠️ 本内容仅供娱乐交流，不构成任何投注建议，理性看待！"

# ======== 三方向评级阈值 ========
# 主胜评级（概率越高越强）
HOME_WIN_THRESHOLDS = [
    (0.85, "S"),
    (0.70, "A"),
    (0.55, "B"),
    (0.40, "C"),
]
# 平局评级（平局概率越高越强）
DRAW_THRESHOLDS = [
    (0.40, "S"),
    (0.30, "A"),
    (0.25, "B"),
    (0.20, "C"),
]
# 客胜评级（客胜概率越高越强）
AWAY_WIN_THRESHOLDS = [
    (0.45, "S"),
    (0.30, "A"),
    (0.22, "B"),
    (0.15, "C"),
]

SIDE_ICONS = {"主胜": "🏠", "平局": "🤝", "客胜": "✈️"}
GRADE_COLOR = {"S": "🔥", "A": "✅", "B": "⚠️", "C": "❌"}


# ============================================================
# 工具函数
# ============================================================

def _grade(prob, thresholds):
    """根据概率返回等级 S/A/B/C"""
    for cutoff, g in thresholds:
        if prob >= cutoff:
            return g
    return "C"


def _parse_match(match_str):
    """'墨西哥 vs 南非' → ('墨西哥', '南非')"""
    if not isinstance(match_str, str):
        return "", ""
    for sep in [" vs ", " VS ", " vs. ", " - ", "——"]:
        if sep in match_str:
            parts = match_str.split(sep)
            if len(parts) >= 2:
                return parts[0].strip(), parts[1].strip()
    return match_str.strip(), ""


def _first_existing(row, candidates, default=""):
    """按候选列名读取第一个存在且非空的值。"""
    for col in candidates:
        if col in row and pd.notna(row[col]):
            return row[col]
    return default


def _normalize_prob_triplet(home_prob, draw_prob, away_prob):
    """把三方向概率修正到合理范围。"""
    h = _safe_float(home_prob)
    d = _safe_float(draw_prob)
    a = _safe_float(away_prob)
    h, d, a = max(0.0, h), max(0.0, d), max(0.0, a)
    if a <= 0 and h + d <= 1:
        a = max(0.0, 1.0 - h - d)
    total = h + d + a
    if total > 0 and abs(total - 1.0) > 0.05:
        h, d, a = h / total, d / total, a / total
    return h, d, a


def _poisson_expected_goals(win_prob, draw_prob, odds=None):
    """
    从主胜概率 + 赔率反推期望进球（基于世界杯历史数据校准）。

    新逻辑（校准后）：
      1. 总进球期望 total ≈ 2.55 - 0.6 * D + 0.2 * log10(1/odds_home)
         —— 平局概率高 → 进球少；赔率低（实力悬殊）→ 进球略多
      2. 进球比 ratio = (H / A) ^ 0.60
         —— 指数 0.60 经过校准：
            H=95% 时 ratio≈3.6 → λ=2.95, μ=0.42
            H=70% 时 ratio≈1.66 → λ=1.60, μ=0.96
            H=50% 时 ratio≈1.0 → λ≈1.28, μ≈1.28
      3. λ = total * ratio / (1 + ratio)
         μ = total - λ

    参数（可调整）：
      TOTAL_BASE = 2.55       — 世界杯平均总进球
      DRAW_DAMPEN = 0.6       — 平局概率对总进球的抑制系数
      ODDS_BOOST = 0.2        — 低赔率对总进球的轻微上调
      RATIO_EXP = 0.60        — 概率比到进球比的指数（越小越保守，越大越激进）

    返回 (lambda_home, mu_away)
    """
    H = max(0.02, min(0.98, float(win_prob)))
    D = max(0.02, min(0.90, float(draw_prob)))
    A = max(0.02, 1 - H - D)

    # 1. 总进球期望（平局多 → 进球少；低赔率 → 进球略多）
    TOTAL_BASE = 2.55
    DRAW_DAMPEN = 0.6
    ODDS_BOOST = 0.20
    home_odds = float(odds) if (odds and float(odds) > 1.01) else (1.0 / max(H, 0.02))
    odds_term = ODDS_BOOST * math.log10(home_odds) if home_odds > 1.0 else 0.0
    total = TOTAL_BASE - DRAW_DAMPEN * (D - 0.25) + odds_term
    total = max(1.5, min(4.5, total))  # 总进球限制在 [1.5, 4.5]

    # 2. 进球比（主胜概率与客胜概率的比，开方压缩）
    RATIO_EXP = 0.60
    ratio = (H / A) ** RATIO_EXP
    lam = total * ratio / (1.0 + ratio)
    mu = total - lam

    # 3. 上下界：强队 λ 不超过 3.5，弱队 μ 不低于 0.3
    lam = max(0.3, min(3.5, lam))
    mu = max(0.3, min(2.5, mu))
    return lam, mu


def _poisson_pmf(k, lam):
    """泊松分布 P(X=k)"""
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


# 比分流行度修正：真实足球比分分布偏离纯泊松
# 常见比分（如 1-1、2-1）比泊松预测更常见；极端比分（如 0-0）略少见
# key = "i-j"（主队-客队），value = 权重调整系数（>1 上调，<1 下调）
SCORE_POPULARITY_BIAS = {
    "1-1": 1.35, "2-1": 1.30, "1-2": 1.25, "2-2": 1.20,
    "1-0": 1.15, "0-1": 1.15, "2-0": 1.15, "0-2": 1.15,
    "3-1": 1.20, "1-3": 1.15, "3-0": 1.08, "0-3": 1.05,
    "3-2": 1.15, "2-3": 1.10, "3-3": 1.05,
    "0-0": 0.80,  # 0-0 实际上比泊松预测少很多
    "4-0": 0.95, "0-4": 0.90, "4-1": 1.00, "1-4": 0.95,
    "4-2": 1.00, "2-4": 0.95, "4-3": 0.90, "3-4": 0.85,
    "4-4": 0.80,
    "5-0": 0.85, "0-5": 0.80, "5-1": 0.90, "1-5": 0.85,
    "5-2": 0.90, "2-5": 0.85,
}


def _infer_top_scorelines(win_prob, draw_prob, away_prob, odds=None, n=3):
    """
    根据三方向概率 + 赔率推断最可能比分。
    改进点：
      1. 用校准后的期望进球 λ/μ（见 _poisson_expected_goals）
      2. 扩展枚举范围到 0-6（覆盖大比分）
      3. 乘以 SCORE_POPULARITY_BIAS 修正泊松偏差
      4. 返回前 n 个最可能比分，按概率排序
    """
    lam, mu = _poisson_expected_goals(win_prob, draw_prob, odds)
    combos = []
    max_goals = 6  # 枚举 0..6 每队

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            # 纯泊松概率
            p_poisson = _poisson_pmf(i, lam) * _poisson_pmf(j, mu)
            # 乘以流行度偏置
            key = f"{i}-{j}"
            bias = SCORE_POPULARITY_BIAS.get(key, 1.0)
            p_final = p_poisson * bias
            combos.append((p_final, f"{i}-{j}"))

    combos.sort(key=lambda x: x[0], reverse=True)
    return " / ".join([c[1] for c in combos[:n]])


def _expected_goal_string(win_prob, draw_prob, odds=None):
    lam, mu = _poisson_expected_goals(win_prob, draw_prob, odds)
    return f"λ={lam:.2f}, μ={mu:.2f}（期望总进球 {lam+mu:.2f}）"


# ============================================================
# 数据加载 + 归一化
# ============================================================

def load_and_normalize():
    """读取 today_signals.csv 并把中文列名映射成内部字段名"""
    if not os.path.exists(SIGNAL_FILE):
        return None, f"找不到信号文件：{SIGNAL_FILE}"

    df = pd.read_csv(SIGNAL_FILE, encoding="utf-8-sig")
    if df.empty:
        return None, "信号文件为空"

    # 中文 → 英文映射
    rename_map = {
        "日期": "date",
        "赛事日期": "match_date",
        "单子等级": "signal_level",
        "联赛": "league",
        "对阵": "match",
        "预测概率": "pred_prob",
        "主胜概率": "home_win_prob",
        "平局概率估算": "draw_prob",
        "平局概率": "draw_prob",
        "客胜概率估算": "away_win_prob",
        "客胜概率": "away_win_prob",
        "所选方向": "preferred_side",
        "首选方向": "preferred_side",
        "赔率": "home_odds",
        "主胜终赔": "home_odds",
        "信号状态": "signal_status",
        "质量评分": "quality_score",
        "风险提示": "risk_advice",
        "风险建议": "risk_advice",
        "风险标签": "risk_tags",
        "首选比分": "top_score",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # 补缺失字段
    if "home_win_prob" not in df.columns and "pred_prob" in df.columns:
        df["home_win_prob"] = df["pred_prob"]
    if "draw_prob" not in df.columns:
        # 没有平局概率的话，用 25% 兜底（不参与评级）
        df["draw_prob"] = 0.25
    if "away_win_prob" not in df.columns:
        df["away_win_prob"] = 1.0 - df["home_win_prob"].astype(float) - df["draw_prob"].astype(float)
        df["away_win_prob"] = df["away_win_prob"].clip(lower=0.01)

    # 主队/客队名：优先使用已有字段，否则从“对阵”拆分
    if "home_team" not in df.columns or "away_team" not in df.columns:
        if "match" in df.columns:
            parsed = df["match"].apply(lambda m: pd.Series(_parse_match(m)))
            df["home_team"] = parsed[0]
            df["away_team"] = parsed[1]
        else:
            df["home_team"] = ""
            df["away_team"] = ""

    # 数值字段安全归一化
    for col in ["home_win_prob", "draw_prob", "away_win_prob", "home_odds", "quality_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    prob_fixed = df.apply(
        lambda r: pd.Series(
            _normalize_prob_triplet(
                r.get("home_win_prob", 0),
                r.get("draw_prob", 0),
                r.get("away_win_prob", 0),
            ),
            index=["home_win_prob", "draw_prob", "away_win_prob"],
        ),
        axis=1,
    )
    df[["home_win_prob", "draw_prob", "away_win_prob"]] = prob_fixed

    before = len(df)
    df = df.drop_duplicates(
        subset=["match_date", "league", "home_team", "away_team", "preferred_side"],
        keep="first",
    ).reset_index(drop=True)
    removed = before - len(df)
    if removed > 0:
        print(f"🧹 完整日报去重：删除 {removed} 条重复信号")

    return df, None


# ============================================================
# 战绩统计
# ============================================================

def get_stats_summary():
    """累计战绩文本"""
    if not os.path.exists(STATS_FILE):
        return "暂无历史战绩数据"
    df = pd.read_csv(STATS_FILE, encoding="utf-8-sig")
    if df.empty:
        return "暂无历史战绩数据"
    total = len(df)
    hit = int(df["is_hit"].sum()) if "is_hit" in df.columns else 0
    rate = hit / total if total > 0 else 0
    return f"累计战绩：{total}场 | 命中{hit}场 | 命中率{rate:.1%}"


# ============================================================
# 单场分析文本
# ============================================================

def generate_full_match_analysis(row, idx=0):
    """生成单场胜平负三方向完整分析"""
    home = str(row.get("home_team", "主队"))
    away = str(row.get("away_team", "客队"))
    league = str(row.get("league", ""))

    hw = float(row.get("home_win_prob", 0))
    dp = float(row.get("draw_prob", 0))
    aw = float(row.get("away_win_prob", 0))

    hw_g = _grade(hw, HOME_WIN_THRESHOLDS)
    d_g = _grade(dp, DRAW_THRESHOLDS)
    aw_g = _grade(aw, AWAY_WIN_THRESHOLDS)

    preferred = str(row.get("preferred_side", "主胜"))
    odds = row.get("home_odds", "")
    signal_status = str(row.get("signal_status", ""))
    risk_advice = str(row.get("risk_advice", ""))
    risk_tags = str(row.get("risk_tags", ""))

    # 推断比分（如上游已给出首选比分，则保留并追加模型推断候选）
    inferred_scores = _infer_top_scorelines(hw, dp, aw, odds=odds, n=3)
    existing_score = str(row.get("top_score", "")).strip()
    top_scores = (
        f"{existing_score}（上游首选） / 候选：{inferred_scores}"
        if existing_score and existing_score != "nan"
        else inferred_scores
    )
    exp_goals = _expected_goal_string(hw, dp, odds=odds)

    # 构建
    lines = []
    lines.append(f"⚽ [{idx}] {home} vs {away}")
    if league:
        lines.append(f"   📋 {league}")
    lines.append(f"   📊 三方向概率：")
    lines.append(f"      • 🏠 主胜 {hw:.1%} [{GRADE_COLOR.get(hw_g, '')} {hw_g}]")
    lines.append(f"      • 🤝 平局 {dp:.1%} [{GRADE_COLOR.get(d_g, '')} {d_g}]")
    lines.append(f"      • ✈️ 客胜 {aw:.1%} [{GRADE_COLOR.get(aw_g, '')} {aw_g}]")
    lines.append(f"   🎯 模型首选：{SIDE_ICONS.get(preferred, '🎯')} {preferred}"
                 + (f" | 赔率 {float(odds):.2f}" if _safe_float(odds) > 0 else ""))
    lines.append(f"   📐 推断比分：{top_scores}（期望进球 {exp_goals}）")
    risk_parts = []
    if signal_status and signal_status not in ("nan", ""):
        risk_parts.append(f"状态：{signal_status}")
    if risk_advice and "无明显风险" not in risk_advice and risk_advice != "nan":
        risk_parts.append(risk_advice[:60])
    if risk_tags and risk_tags not in ("nan", ""):
        risk_parts.append(f"标签：{risk_tags[:40]}")
    if risk_parts:
        lines.append("   ⚠️ " + " | ".join(risk_parts))
    lines.append("   " + "—" * 40)
    return "\n".join(lines)


def _safe_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


# ============================================================
# 完整日报
# ============================================================

def build_full_report(limit=None):
    """
    构建完整日报文本。
    返回 (markdown, plain_text)
    """
    df, err = load_and_normalize()
    if df is None:
        return f"❌ {err}", f"❌ {err}"

    date_str = datetime.now().strftime("%Y-%m-%d")

    # Markdown 版
    md_lines = []
    md_lines.append(f"# 🎯 {date_str} 世界杯赛事完整分析\n")
    md_lines.append(get_stats_summary())
    md_lines.append("\n---\n")

    # 纯文本版
    text_lines = []
    text_lines.append("=" * 58)
    text_lines.append(f"🎯 {date_str} 世界杯赛事完整分析")
    text_lines.append("=" * 58)
    text_lines.append(get_stats_summary())
    text_lines.append("-" * 58)

    # 按联赛分组
    if "league" in df.columns:
        groups = df.groupby("league", sort=False)
    else:
        groups = [(None, df)]

    total_count = 0
    for league_name, gdf in groups:
        md_lines.append(f"\n## 📋 {league_name}（{len(gdf)}场）\n")
        text_lines.append(f"\n📋 {league_name}（{len(gdf)}场）")
        text_lines.append("-" * 58)
        for idx, (_, row) in enumerate(gdf.iterrows(), start=1):
            if limit and total_count >= limit:
                break
            total_count += 1
            an = generate_full_match_analysis(row, idx)
            md_lines.append("```\n" + an + "\n```\n")
            text_lines.append(an)

    # 免责声明
    md_lines.append(f"\n---\n\n*{DISCLAIMER}*")
    text_lines.append("")
    text_lines.append("=" * 58)
    text_lines.append(DISCLAIMER)
    text_lines.append("=" * 58)

    return "\n".join(md_lines), "\n".join(text_lines)


def save_report(md_text):
    """保存报告到 outputs/reports/YYYY-MM-DD_full_report.md"""
    os.makedirs(REPORT_DIR, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(REPORT_DIR, f"{date_str}_full_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(md_text)
    return path


# ============================================================
# 命令行入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="世界杯胜平负三方向完整分析日报")
    parser.add_argument("--print", dest="do_print", action="store_true", help="只打印到终端")
    parser.add_argument("--save", action="store_true", help="只保存文件")
    parser.add_argument("--limit", type=int, default=None, help="只输出前 N 场（0=不限制）")
    args = parser.parse_args()

    md_text, text = build_full_report(limit=args.limit)

    # 默认打印+保存；用户显式指定某一项就只做那一项
    if not args.do_print and not args.save:
        print(text)
        path = save_report(md_text)
        print(f"\n✅ 报告已保存：{path}")
    else:
        if args.do_print:
            print(text)
        if args.save:
            path = save_report(md_text)
            print(f"✅ 报告已保存：{path}")


if __name__ == "__main__":
    main()
