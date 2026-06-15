"""
generate_daily_report.py —— 根据当日信号输出生成每日分析报告

输入：
- outputs/signals/today_signals.csv
- outputs/signals/today_prediction_review.csv
- outputs/signals/today_double_combos.csv

输出：
- outputs/signals/daily_signals_report.csv
- outputs/signals/daily_analysis_report.txt
"""

import os
import math
from datetime import datetime

import pandas as pd

try:
    from handicap_totals_model import predict_handicap_totals
except Exception:
    predict_handicap_totals = None

try:
    from morale_model import compute_morale_level, predict_morale_home_prob_delta
except Exception:
    compute_morale_level = None
    predict_morale_home_prob_delta = None


SIGNAL_PATH = "outputs/signals/today_signals.csv"
REVIEW_PATH = "outputs/signals/today_prediction_review.csv"
COMBO_PATH = "outputs/signals/today_double_combos.csv"
SETTLEMENT_SUMMARY_PATH = "outputs/signals/settlement_summary.csv"
DAILY_SIGNAL_REPORT_PATH = "outputs/signals/daily_signals_report.csv"
DAILY_TEXT_REPORT_PATH = "outputs/signals/daily_analysis_report.txt"
GROUP_TABLE_PATH = "world_cup_group_table.csv"


SIGNAL_TEMPLATES = {
    "S": "🔥 S级必推",
    "A": "✅ A级推荐",
    "B": "⚠️ B级观望",
    "C": "❌ C级排除",
}


def safe_read_csv(path):
    """安全读取 CSV，文件不存在或为空时返回空表。"""
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def normalize_three_way_probs(home_prob, draw_prob, away_prob):
    """修正三方向概率，避免缺失、负数或总和明显异常。"""
    h = pd.to_numeric(home_prob, errors="coerce")
    d = pd.to_numeric(draw_prob, errors="coerce")
    a = pd.to_numeric(away_prob, errors="coerce")
    h = 0.0 if pd.isna(h) else max(0.0, float(h))
    d = 0.0 if pd.isna(d) else max(0.0, float(d))
    a = 0.0 if pd.isna(a) else max(0.0, float(a))

    if a <= 0 and h + d <= 1:
        a = max(0.0, 1.0 - h - d)

    total = h + d + a
    if total > 0 and abs(total - 1.0) > 0.05:
        h, d, a = h / total, d / total, a / total
    return h, d, a


def safe_float(value, default=0.0):
    """安全转浮点数。"""
    try:
        v = pd.to_numeric(value, errors="coerce")
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def sigmoid(x):
    """数值稳定的 sigmoid。"""
    x = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def load_group_table_for_morale():
    """读取战意模型所需的小组积分表。"""
    if not os.path.exists(GROUP_TABLE_PATH):
        return pd.DataFrame()
    df = safe_read_csv(GROUP_TABLE_PATH)
    if df.empty:
        return df
    if "goal_diff" in df.columns and "gd" not in df.columns:
        df["gd"] = df["goal_diff"]
    for col in ["played", "points", "gd", "goals_for"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    if "team" in df.columns:
        df["team"] = df["team"].astype(str).str.strip()
    return df


def apply_morale_model_adjustment(prob, draw_prob, away_prob, row, home_team, away_team, group_table):
    """用训练版战意模型对三方向概率做二次校准。"""
    if compute_morale_level is None or predict_morale_home_prob_delta is None:
        return prob, draw_prob, away_prob, 0.0, ""

    league = str(row.get("联赛", ""))
    if "世界杯" not in league or "小组赛" not in league or group_table.empty:
        return prob, draw_prob, away_prob, 0.0, ""

    home_level, _, _ = compute_morale_level(home_team, group_table)
    away_level, _, _ = compute_morale_level(away_team, group_table)
    elo_diff = safe_float(row.get("elo_diff", 0), 0.0)
    if "第3轮" in league or "末轮" in league:
        stage_code = 3
    elif "第2轮" in league:
        stage_code = 2
    else:
        stage_code = 1

    delta = predict_morale_home_prob_delta(home_level, away_level, elo_diff, stage_code)
    if abs(delta) < 0.0001:
        return prob, draw_prob, away_prob, 0.0, ""

    new_home = max(0.02, min(0.98, prob + delta))
    remain = max(0.0, 1.0 - new_home)
    old_non_home = max(0.0001, draw_prob + away_prob)
    new_draw = remain * (draw_prob / old_non_home)
    new_away = remain * (away_prob / old_non_home)
    info = f"战意模型校准：{home_level} vs {away_level}，主胜{delta:+.1%}"
    return round(new_home, 4), round(new_draw, 4), round(new_away, 4), round(delta, 4), info


def build_handicap_totals_fields(row, date=None, home_team=None, away_team=None):
    """
    调用让分/大小球模型，生成日报与回测字段；
    如果 outputs/features 里存在真实攻防+伤停数据，优先用 feature_loader 系数修正 λ
    """
    fields = {
        "预测净胜球": "",
        "预测总进球": "",
        "让球盘口": -0.5,
        "让主胜概率": "",
        "让客胜概率": "",
        "让球方向": "",
        "大小球盘口": 2.5,
        "大球2.5概率": "",
        "小球2.5概率": "",
        "大小球方向": "",
        "真实攻防系数_主": 1.0,
        "真实攻防系数_客": 1.0,
        "fixture_id": "",
        "大小球修正来源": "赔率模型",
    }

    # ---- 1. 尝试用真实攻防+伤停修正 ----
    try:
        from feature_loader import get_factor_by_match, calc_attack_coeff, calc_injury_coeff, find_fixture_id_by_match
    except Exception:
        get_factor_by_match = None
        calc_attack_coeff = None
        calc_injury_coeff = None
        find_fixture_id_by_match = None

    match_date = date or str(row.get("赛事日期", row.get("日期", ""))).strip()
    h_team = home_team or str(row.get("home_team", "")).strip()
    a_team = away_team or str(row.get("away_team", "")).strip()

    found_real_data = False
    home_factor = 1.0
    away_factor = 1.0
    fixture_id = ""
    if get_factor_by_match and match_date and h_team and a_team:
        try:
            home_factor, fid_h = get_factor_by_match(match_date, h_team)
            away_factor, fid_a = get_factor_by_match(match_date, a_team)
            fixture_id = fid_h or fid_a or ""
            if fixture_id:
                found_real_data = True
        except Exception:
            found_real_data = False

    # ---- 2. 基础赔率模型 ----
    home_odds = safe_float(row.get("feat_home_odds", row.get("赔率", 2.0)), 2.0)
    draw_odds = safe_float(row.get("feat_draw_odds", 3.2), 3.2)
    away_odds = safe_float(row.get("feat_away_odds", 3.4), 3.4)

    if predict_handicap_totals is not None:
        try:
            pred = predict_handicap_totals(home_odds, draw_odds, away_odds, handicap=-0.5, total_line=2.5)
            pred_diff = safe_float(pred.get("pred_goal_diff", 0), 0.0)
            pred_total = safe_float(pred.get("pred_total_goals", 2.5), 2.5)
        except Exception:
            pred_diff = 0.0
            pred_total = 2.5
    else:
        pred_diff = 0.0
        pred_total = 2.5

    # ---- 3. 如果有真实数据，叠加修正 ----
    if found_real_data:
        # 用主/客真实攻防+伤停系数重新计算期望进球
        base_lambda_total = max(1.5, float(pred_total))
        base_home_goals = base_lambda_total * (float(row.get("主胜概率", row.get("home_win_prob", 0.5)) or 0.5))
        base_away_goals = max(0.3, base_lambda_total - base_home_goals)
        adjusted_home = max(0.3, base_home_goals * home_factor)
        adjusted_away = max(0.3, base_away_goals * away_factor)
        adjusted_total = adjusted_home + adjusted_away
        adjusted_diff = adjusted_home - adjusted_away

        home_hc_prob = sigmoid((adjusted_diff - 0.5) * 1.35)
        over25_prob = sigmoid((adjusted_total - 2.5) * 1.20)
        fields.update({
            "预测净胜球": round(adjusted_diff, 3),
            "预测总进球": round(adjusted_total, 3),
            "让球盘口": -0.5,
            "让主胜概率": round(home_hc_prob, 4),
            "让客胜概率": round(1.0 - home_hc_prob, 4),
            "让球方向": "主胜让球" if home_hc_prob > 0.5 else "客胜让球",
            "大小球盘口": 2.5,
            "大球2.5概率": round(over25_prob, 4),
            "小球2.5概率": round(1.0 - over25_prob, 4),
            "大小球方向": "大球" if over25_prob > 0.5 else "小球",
            "真实攻防系数_主": round(home_factor, 3),
            "真实攻防系数_客": round(away_factor, 3),
            "fixture_id": fixture_id,
            "大小球修正来源": "真实攻防+伤停",
        })
        return fields

    # ---- 4. 否则沿用赔率模型 ----
    home_hc_prob = sigmoid((pred_diff - 0.5) * 1.35)
    over25_prob = sigmoid((pred_total - 2.5) * 1.20)

    fields.update({
        "预测净胜球": round(pred_diff, 3),
        "预测总进球": round(pred_total, 3),
        "让球盘口": -0.5,
        "让主胜概率": round(home_hc_prob, 4),
        "让客胜概率": round(1.0 - home_hc_prob, 4),
        "让球方向": "主胜让球" if home_hc_prob > 0.5 else "客胜让球",
        "大小球盘口": 2.5,
        "大球2.5概率": round(over25_prob, 4),
        "小球2.5概率": round(1.0 - over25_prob, 4),
        "大小球方向": "大球" if over25_prob > 0.5 else "小球",
    })
    return fields


def get_match_tendency(home_win_prob):
    """根据主胜概率给出主客倾向。"""
    if home_win_prob >= 0.65:
        return "主胜"
    if home_win_prob <= 0.35:
        return "客胜"
    return "平局/双向"


def get_top_score(home_win_prob):
    """根据概率生成首选比分。"""
    if home_win_prob >= 0.70:
        return "2-0"
    if home_win_prob >= 0.55:
        return "1-0"
    if home_win_prob <= 0.30:
        return "0-2"
    if home_win_prob <= 0.45:
        return "0-1"
    return "1-1"


def get_side_signal(prob, side):
    """根据方向概率生成简短信号强度。"""
    prob = float(prob)
    if side == "主胜":
        if prob >= 0.85:
            return "S级主胜"
        if prob >= 0.70:
            return "A级主胜"
        if prob >= 0.55:
            return "B级主胜"
    elif side == "平局":
        if prob >= 0.40:
            return "S级平局"
        if prob >= 0.30:
            return "A级平局"
        if prob >= 0.25:
            return "B级平局"
    elif side == "客胜":
        if prob >= 0.45:
            return "S级客胜"
        if prob >= 0.30:
            return "A级客胜"
        if prob >= 0.22:
            return "B级客胜"
    return "弱信号"


def get_risk_advice(home_win_prob, signal_level, signal_status):
    """生成风险建议。"""
    if signal_status == "高风险":
        return "高风险，建议人工复核或放弃"
    if signal_status == "风险":
        return "存在风险，建议降低投入"
    if signal_level == "S":
        return "低风险，优先参考"
    if signal_level == "A":
        return "中等风险，稳健参考"
    if signal_level == "B":
        return "偏高风险，谨慎入手"
    return "高风险，不建议参考"


def enrich_signal_rows(signals_df):
    """为信号表补充日报字段（含真实攻防+伤停系数修正）。"""
    extra_cols = [
        "预测净胜球", "预测总进球", "让球盘口", "让主胜概率", "让客胜概率", "让球方向",
        "大小球盘口", "大球2.5概率", "小球2.5概率", "大小球方向",
        "战意模型修正", "战意模型说明",
        "真实攻防系数_主", "真实攻防系数_客", "fixture_id", "大小球修正来源",
    ]
    if signals_df.empty:
        return pd.DataFrame(columns=[
            "date", "league", "home_team", "away_team",
            "home_win_prob", "draw_prob", "away_win_prob", "signal_level", "signal_text",
            "home_or_away", "top_score", "risk_advice",
            "signal_status", "quality_score", "risk_notes",
            "主胜概率", "主胜信号", "平局概率", "平局信号", "客胜概率", "客胜信号",
            "首选方向", "首选比分", "风险建议", "风险标签",
        ] + extra_cols)

    rows = []
    group_table = load_group_table_for_morale()
    for _, row in signals_df.iterrows():
        match = str(row.get("对阵", ""))
        if " vs " in match:
            home_team, away_team = match.split(" vs ", 1)
        else:
            home_team, away_team = match, ""

        prob, draw_prob, away_prob = normalize_three_way_probs(
            row.get("主胜概率", row.get("预测概率", 0)),
            row.get("平局概率估算", row.get("平局概率", 0)),
            row.get("客胜概率估算", row.get("客胜概率", 0)),
        )
        prob, draw_prob, away_prob, morale_delta, morale_info = apply_morale_model_adjustment(
            prob, draw_prob, away_prob, row, home_team, away_team, group_table
        )
        level = str(row.get("单子等级", "C"))
        status = str(row.get("信号状态", ""))
        risk_notes = row.get("风险提示", "")
        risk_tags = row.get("风险标签", "")
        risk_advice = get_risk_advice(prob, level, status)
        top_score = row.get("首选比分", get_top_score(prob))
        home_or_away = row.get("所选方向", get_match_tendency(prob))
        match_date_val = str(row.get("赛事日期", row.get("日期", ""))).strip()
        handicap_totals = build_handicap_totals_fields(
            row, date=match_date_val, home_team=home_team, away_team=away_team
        )

        out_row = {
            "date": match_date_val,
            "league": row.get("联赛", ""),
            "home_team": home_team,
            "away_team": away_team,
            "home_win_prob": round(prob, 4),
            "draw_prob": round(draw_prob, 4),
            "away_win_prob": round(away_prob, 4),
            "signal_level": level,
            "signal_text": SIGNAL_TEMPLATES.get(level, SIGNAL_TEMPLATES["C"]),
            "home_or_away": home_or_away,
            "top_score": top_score,
            "risk_advice": risk_advice,
            "signal_status": status,
            "quality_score": row.get("质量评分", ""),
            "risk_notes": risk_notes,
            "主胜概率": round(prob, 4),
            "主胜信号": get_side_signal(prob, "主胜"),
            "平局概率": round(draw_prob, 4),
            "平局信号": get_side_signal(draw_prob, "平局"),
            "客胜概率": round(away_prob, 4),
            "客胜信号": get_side_signal(away_prob, "客胜"),
            "首选方向": home_or_away,
            "首选比分": top_score,
            "风险建议": risk_advice,
            "风险标签": risk_tags,
            "战意模型修正": morale_delta,
            "战意模型说明": morale_info,
        }
        out_row.update(handicap_totals)
        rows.append(out_row)

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        before = len(result_df)
        result_df = result_df.drop_duplicates(
            subset=["date", "league", "home_team", "away_team", "首选方向"],
            keep="first",
        ).reset_index(drop=True)
        removed = before - len(result_df)
        if removed > 0:
            print(f"🧹 日报去重：删除 {removed} 条重复信号")
    return result_df


def build_text_report(signals_report_df, review_df, combos_df, settlement_df=None):
    """生成文本日报内容。"""
    lines = []
    lines.append("=" * 70)
    lines.append(f"📊 今日赛事信号日报｜{datetime.now().strftime('%Y-%m-%d')}")
    lines.append("=" * 70)

    total_review = len(review_df) if not review_df.empty else 0
    total_signals = len(signals_report_df)
    lines.append(f"总审查场次：{total_review} 场")
    lines.append(f"可用信号：{total_signals} 场")

    if signals_report_df.empty:
        lines.append("\n今日无可用信号，建议观望。")
    else:
        for level in ["S", "A", "B"]:
            sub_df = signals_report_df[signals_report_df["signal_level"] == level]
            if sub_df.empty:
                continue
            lines.append(f"\n{SIGNAL_TEMPLATES[level]} 共 {len(sub_df)} 场")
            for _, row in sub_df.iterrows():
                lines.append(
                    f"  {row['date']} | {row['home_team']} vs {row['away_team']} "
                    f"| 倾向:{row['home_or_away']} | 概率:{row['home_win_prob']:.1%} "
                    f"| 首选比分:{row['top_score']} | 状态:{row['signal_status']} "
                    f"| 提示:{row['risk_advice']}"
                )
                if row.get("risk_notes") and row["risk_notes"] != "无明显风险":
                    lines.append(f"    风险说明：{row['risk_notes']}")

    if not combos_df.empty:
        lines.append("\n🎯 今日二串一组合")
        for idx, row in combos_df.iterrows():
            lines.append(
                f"  {idx + 1}. {row.get('组合类型', '')} | "
                f"总赔率:{row.get('组合总赔率', '')}"
            )
            lines.append(f"     {row.get('场次1', '')}")
            lines.append(f"     {row.get('场次2', '')}")
    else:
        lines.append("\n🎯 今日暂无可用二串一组合")

    high_risk = signals_report_df[signals_report_df["signal_status"] == "高风险"] if not signals_report_df.empty else pd.DataFrame()
    if not high_risk.empty:
        names = "、".join((high_risk["home_team"] + " vs " + high_risk["away_team"]).tolist())
        lines.append(f"\n⚠️ 高风险重点复核：{names}")

    if settlement_df is not None and not settlement_df.empty:
        lines.append("\n📈 已结算命中率")
        for _, row in settlement_df.iterrows():
            lines.append(
                f"  {row.get('维度', '')}：样本{int(row.get('样本数', 0))} | "
                f"红{int(row.get('红单', 0))} | 黑{int(row.get('黑单', 0))} | "
                f"命中率{float(row.get('命中率', 0)):.1%}"
            )

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


def build_full_report():
    """生成每日信号 CSV 与文本日报。"""
    os.makedirs(os.path.dirname(DAILY_SIGNAL_REPORT_PATH), exist_ok=True)

    signals_df = safe_read_csv(SIGNAL_PATH)
    review_df = safe_read_csv(REVIEW_PATH)
    combos_df = safe_read_csv(COMBO_PATH)
    settlement_df = safe_read_csv(SETTLEMENT_SUMMARY_PATH)

    signals_report_df = enrich_signal_rows(signals_df)
    signals_report_df.to_csv(DAILY_SIGNAL_REPORT_PATH, index=False, encoding="utf-8-sig")

    report_text = build_text_report(signals_report_df, review_df, combos_df, settlement_df)
    with open(DAILY_TEXT_REPORT_PATH, "w", encoding="utf-8-sig") as f:
        f.write(report_text)

    print(report_text)
    print(f"\n✅ 完整信号文件已保存：{DAILY_SIGNAL_REPORT_PATH}")
    print(f"✅ 每日分析报告已保存：{DAILY_TEXT_REPORT_PATH}")
    return DAILY_SIGNAL_REPORT_PATH, DAILY_TEXT_REPORT_PATH


if __name__ == "__main__":
    build_full_report()
