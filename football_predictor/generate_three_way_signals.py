"""
generate_three_way_signals.py —— 胜平负三方向信号生成

在原有主胜方向的基础上，增加平局和客胜方向的信号筛选。
三个方向分别评估，互不干扰，各有独立的阈值和风控。

方向映射：
- 主胜 → 原有的 home_win_prob
- 平局 → 来自 estimate_three_way_probs()
- 客胜 → 来自 estimate_three_way_probs()

阈值（三方向各自独立）：
| 等级 | 主胜概率 | 平局概率 | 客胜概率 |
|------|----------|----------|----------|
| S    | ≥0.78    | ≥0.35    | ≥0.30    |
| A    | ≥0.60    | ≥0.28    | ≥0.25    |
| B    | ≥0.50    | ≥0.22    | ≥0.20    |

用法：
python generate_three_way_signals.py
"""

import os
from datetime import datetime

import pandas as pd

from daily_signal_filter import (
    estimate_three_way_probs,
    calc_quality_score,
    world_cup_low_odds_risk_check,
    detect_world_cup_motivation_risk,
    compute_signal_post_risk_adjustment,
    validate_s_signal,
    SIGNAL_STATUS_NORMAL,
    SIGNAL_STATUS_RISK,
    SIGNAL_STATUS_HIGH_RISK,
    classify_world_cup_stage,
)

# 信号文案（与 daily_signal_filter 保持一致）
SIGNAL_TEMPLATES = {
    "S": "🔥 S级必推",
    "A": "✅ A级推荐",
    "B": "⚠️ B级观望",
    "C": "❌ C级排除"
}

SIGNALS_INPUT = "outputs/signals/today_signals.csv"
OUTPUT_DIR = "outputs/signals"
INJURY_DB_PATH = "outputs/injury/team_injury_data.csv"


def _load_injury_db():
    """预加载伤停数据库，返回 {球队名: (injury_count, key_out)} 字典。"""
    try:
        df = pd.read_csv(INJURY_DB_PATH, encoding="utf-8-sig")
        if df.empty or "team_name" not in df.columns:
            return {}
        # 取每个球队的最后一条记录
        result = {}
        for team, g in df.groupby("team_name"):
            row = g.iloc[-1]
            ic = pd.to_numeric(row.get("injury_count", 0), errors="coerce")
            ko = pd.to_numeric(row.get("key_player_out", 0), errors="coerce")
            result[str(team)] = (
                0 if pd.isna(ic) else int(ic),
                0 if pd.isna(ko) else int(ko),
            )
        return result
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return {}


def _get_injury(team, injury_db):
    """从预加载字典中查询伤停信息。"""
    if not injury_db:
        return 0, 0
    return injury_db.get(str(team), (0, 0))
THREE_WAY_OUTPUT = f"{OUTPUT_DIR}/today_three_way_signals.csv"


# ============================================================
# 三方向阈值配置
# ============================================================

THREE_WAY_THRESHOLDS = {
    "主胜": {"S": 0.78, "A": 0.60, "B": 0.50},
    "平局": {"S": 0.35, "A": 0.28, "B": 0.22},
    "客胜": {"S": 0.30, "A": 0.25, "B": 0.20},
}


def grade_three_way(direction: str, prob: float):
    """给定方向和概率，返回信号等级。"""
    t = THREE_WAY_THRESHOLDS.get(direction, {})
    if prob >= t.get("S", 1.0):
        return "S"
    elif prob >= t.get("A", 0.9):
        return "A"
    elif prob >= t.get("B", 0.8):
        return "B"
    return "C"


def _normalize_columns(df):
    """
    将 today_signals.csv 的中文列名映射为代码内部使用的英文列名。
    返回一个新的 DataFrame，不修改原数据。
    """
    col_map = {
        "日期": "date",
        "赛事日期": "event_date",
        "单子等级": "signal_level",
        "联赛": "league",
        "对阵": "match",
        "预测概率": "pred_prob",
        "主胜概率": "home_win_prob",
        "平局概率估算": "draw_prob_est",
        "客胜概率估算": "away_prob_est",
        "所选方向": "selected_direction",
        "赔率": "odds",
        "串关类型": "combo_type",
        "组合赔率": "combo_odds",
        "赛后结果": "result",
        "信号状态": "signal_status",
        "质量评分": "quality_score",
        "风险提示": "risk_note",
        "S级复核": "s_recheck",
        "备注": "notes",
    }
    # 只映射存在的列
    rename_cols = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename_cols)

    # 解析"队伍A vs 队伍B" → home_team / away_team
    if "match" in df.columns and "home_team" not in df.columns:
        teams = df["match"].str.split(" vs ", expand=True)
        df["home_team"] = teams[0].str.strip() if 0 in teams.columns else ""
        df["away_team"] = teams[1].str.strip() if 1 in teams.columns else ""

    return df


def build_three_way_signals(signals_df):
    """
    为每一场比赛的三个方向分别生成信号。

    返回 DataFrame，字段：
    date, league, home_team, away_team,
    direction, pred_prob, signal_level, signal_text,
    signal_status, quality_score, risk_prompt, recommendation
    """
    if signals_df.empty:
        return pd.DataFrame()

    # 列名标准化（中文→英文）
    sig_df = _normalize_columns(signals_df)

    # 预加载伤停数据库
    injury_db = _load_injury_db()

    rows = []
    for _, match in sig_df.iterrows():
        raw_prob = float(match.get("pred_prob", match.get("home_win_prob", 0.5)))

        # 赔率
        home_odds = float(match.get("final_home_odds", 0)) or float(match.get("init_home_odds", 0))
        draw_odds = float(match.get("final_draw_odds", 0)) or float(match.get("init_draw_odds", 0))
        away_odds = float(match.get("final_away_odds", 0)) or float(match.get("init_away_odds", 0))

        # 伤停信息
        home_team = str(match.get("home_team", ""))
        away_team = str(match.get("away_team", ""))
        home_injury_cnt, home_key_out = _get_injury(home_team, injury_db)
        away_injury_cnt, away_key_out = _get_injury(away_team, injury_db)

        # 三项概率（传入 league 以启用淘汰赛平局+10% 调整，传入伤停以修正主胜概率）
        p_home, p_draw, p_away = estimate_three_way_probs(
            raw_prob, draw_odds, away_odds,
            league=match.get("league", ""),
            home_key_out=home_key_out, away_key_out=away_key_out,
            home_injury=home_injury_cnt, away_injury=away_injury_cnt,
        )

        for direction, prob in [("主胜", p_home), ("平局", p_draw), ("客胜", p_away)]:
            # 等级
            grade = grade_three_way(direction, prob)
            signal_text = SIGNAL_TEMPLATES.get(grade, "❌ 排除")

            # 风控：仅对主胜复用现有风控逻辑
            if direction == "主胜":
                status, risk_note, passed = _apply_home_risk(match, raw_prob, home_odds)
                quality = calc_quality_score(match, raw_prob)
                # S级复核
                if grade == "S":
                    passed, s_reason = validate_s_signal(
                        match, raw_prob, quality, status, risk_note
                    )
                    signal_text = SIGNAL_TEMPLATES.get(grade, "❌ 排除")
                    if not passed:
                        grade = "A"
                        risk_note = risk_note + " | " + s_reason if risk_note else s_reason
                        status = SIGNAL_STATUS_RISK
            else:
                # 平局/客胜：简化风控
                status, risk_note, passed = _apply_other_risk(
                    direction, prob, home_odds, draw_odds, away_odds, match
                )
                quality = _calc_simple_quality(prob, direction, match)

            # 推荐理由
            rec = _build_recommendation(direction, grade, prob, risk_note, match)

            rows.append({
                "date": match.get("date", ""),
                "league": match.get("league", ""),
                "home_team": match.get("home_team", ""),
                "away_team": match.get("away_team", ""),
                "direction": direction,
                "pred_prob": round(prob, 4),
                "signal_level": grade,
                "signal_text": signal_text,
                "signal_status": status,
                "quality_score": round(quality, 1),
                "risk_prompt": risk_note or "正常",
                "recommendation": rec,
                # 赔率（统一字段）
                "final_odds": home_odds if direction == "主胜" else (draw_odds if direction == "平局" else away_odds),
                # 其他辅助字段
                "wc_stage": match.get("wc_stage", "other"),
            })

    return pd.DataFrame(rows)


def _apply_home_risk(match, raw_prob, home_odds):
    """对主胜方向应用完整风控。"""
    status = SIGNAL_STATUS_NORMAL
    notes = []
    passed = True

    # 低赔错位
    gap_level, hint = world_cup_low_odds_risk_check(match, raw_prob)
    if gap_level != "none":
        notes.append(hint)
        if gap_level == "danger":
            status = SIGNAL_STATUS_HIGH_RISK
        elif gap_level == "warn":
            if status == SIGNAL_STATUS_NORMAL:
                status = SIGNAL_STATUS_RISK

    # 战意风险
    motiv_level, motiv_hint = detect_world_cup_motivation_risk(match, raw_prob)
    if motiv_level != "none":
        notes.append(motiv_hint)
        if status == SIGNAL_STATUS_NORMAL:
            status = SIGNAL_STATUS_RISK

    # 后处理
    _, adj_status, extra_notes, _ = compute_signal_post_risk_adjustment(
        match, raw_prob, "A", status
    )
    all_notes = notes + (list(extra_notes) if extra_notes else [])
    adj_note = "；".join(filter(None, all_notes))
    return adj_status, adj_note, passed


def _apply_other_risk(direction, prob, home_odds, draw_odds, away_odds, match):
    """对平局/客胜方向应用简化风控。"""
    status = SIGNAL_STATUS_NORMAL
    notes = []
    league = str(match.get("league", ""))

    # 淘汰赛：90分钟平局概率不高
    wc_stage = str(match.get("wc_stage", "other"))
    if wc_stage == "knockout" and direction == "平局":
        notes.append("淘汰赛90分钟内平局概率低")
        status = SIGNAL_STATUS_RISK

    # 高赔方向的风险
    if direction == "平局" and prob >= 0.30:
        # 高平局概率（≥30%）且赔率<3.00：市场共识，风险低
        if draw_odds < 3.00:
            pass  # 正常
        else:
            notes.append("高平局赔率，市场分歧")
            status = SIGNAL_STATUS_RISK

    if direction == "客胜":
        # 客胜赔率异常低（<2.50）→ 可能强队客场稳胜
        if away_odds < 2.50 and prob >= 0.30:
            notes.append("客队实力占优赔率支持")
        # 客胜赔率异常高（>5.00）→ 高赔博冷
        elif away_odds > 5.00 and prob < 0.25:
            notes.append("高赔客胜，风险较高")

    # 世界杯强队客场不稳（历史上多次出现）
    if "世界杯" in league:
        if direction == "客胜" and prob >= 0.28:
            notes.append("世界杯客胜波动大")

    risk_note = "；".join(notes) if notes else ""
    return status, risk_note, True


def _calc_simple_quality(prob, direction, match):
    """简化质量评分（用于非主胜方向）。"""
    score = 5.0

    # 概率贡献：概率越高分越高（0~4分）
    if direction == "主胜":
        score += prob * 4
    else:
        # 平局/客胜阈值较低
        score += prob * 6

    # 赔率稳定性（±10%以内为稳定）
    try:
        home_odds = float(match.get("final_home_odds", 0)) or 2.5
        draw_odds = float(match.get("final_draw_odds", 0)) or 3.0
        away_odds = float(match.get("final_away_odds", 0)) or 3.0
        if direction == "主胜":
            implied = 1 / home_odds if home_odds > 0 else 0.5
        elif direction == "平局":
            implied = 1 / draw_odds if draw_odds > 0 else 0.33
        else:
            implied = 1 / away_odds if away_odds > 0 else 0.33
        gap = abs(prob - implied)
        if gap < 0.05:
            score += 1.0  # 赔率支持
        elif gap > 0.15:
            score -= 1.0  # 赔率分歧
    except (TypeError, ValueError, ZeroDivisionError):
        pass

    # B级以下扣分
    if prob < 0.22:
        score -= 1.5

    return max(0, min(10, score))


def _build_recommendation(direction, grade, prob, risk_note, match):
    """生成推荐理由文本。"""
    league = str(match.get("league", ""))

    if grade == "C":
        return "概率不足，不建议"

    parts = [f"{grade}级信号"]

    # 核心推荐逻辑
    if direction == "主胜":
        if grade == "S":
            parts.append("主队实力占优")
        elif grade == "A":
            parts.append("主队有望取胜")
        elif grade == "B":
            parts.append("主队倾向，但需谨慎")
    elif direction == "平局":
        if prob >= 0.30:
            parts.append("双方实力接近，平局市场共识")
        elif prob >= 0.25:
            parts.append("存在平局可能性")
        else:
            parts.append("低赔率方向辅助关注")
    elif direction == "客胜":
        if prob >= 0.28:
            parts.append("客队实力或状态占优")
        elif prob >= 0.20:
            parts.append("客队有拿分机会")
        else:
            parts.append("高赔博冷方向")

    # 世界杯专项
    if "世界杯" in league:
        if direction == "平局" and float(match.get("wc_stage", "other") == "group_3"):
            parts.append("（小组赛第3轮战意复杂）")
        if direction == "客胜" and float(match.get("wc_stage", "other") == "knockout"):
            parts.append("（淘汰赛客胜需90分钟内解决）")

    if risk_note and "正常" not in risk_note:
        parts.append(f"⚠️{risk_note[:30]}")

    return " ".join(parts)


def main():
    if not os.path.exists(SIGNALS_INPUT):
        print(f"❌ 未找到信号文件：{SIGNALS_INPUT}")
        print("请先运行：python daily_signal_filter.py")
        return

    print("📊 生成三方向信号...")
    sig_df = pd.read_csv(SIGNALS_INPUT, encoding="utf-8-sig")
    print(f"读取 {len(sig_df)} 场比赛")

    three_way = build_three_way_signals(sig_df)
    if three_way.empty:
        print("⚠️ 无可用信号")
        return

    # 保存
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    three_way.to_csv(THREE_WAY_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"✅ 三方向信号已保存：{THREE_WAY_OUTPUT}")

    # 打印汇总
    print(f"\n{'='*60}")
    print("📊 三方向信号汇总")
    print(f"{'='*60}")

    for direction in ["主胜", "平局", "客胜"]:
        sub = three_way[three_way["direction"] == direction]
        print(f"\n【{direction}方向】共 {len(sub)} 个信号")
        for g in ["S", "A", "B"]:
            gsub = sub[sub["signal_level"] == g]
            if len(gsub) == 0:
                continue
            print(f"  {SIGNAL_TEMPLATES[g]}：{len(gsub)} 场")
            for _, r in gsub.iterrows():
                status_icon = "🟢" if r["signal_status"] == SIGNAL_STATUS_NORMAL else (
                    "🟡" if r["signal_status"] == SIGNAL_STATUS_RISK else "🔴"
                )
                print(
                    f"    {status_icon} {r['home_team']} vs {r['away_team']} | "
                    f"{r['pred_prob']:.1%} | {r['recommendation'][:50]}"
                )


if __name__ == "__main__":
    main()
