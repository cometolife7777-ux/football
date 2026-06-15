"""
daily_signal_filter.py —— 当日主胜信号分级、盘口异动风控与二串一组合

输入数据支持：
date, league, home_team, away_team,
init_home_odds, init_draw_odds, init_away_odds,
final_home_odds, final_draw_odds, final_away_odds,
home_recent_5p, home_recent_5gs, home_recent_5gc,
away_recent_5p, away_recent_5gs, away_recent_5gc,
h2h_home_win_rate,
home_elo, away_elo 可选；不填则默认双方 1500。

说明：
- 模型训练特征仍然使用 hda_ratio + feat_home_odds/feat_draw_odds/feat_away_odds，不使用 odds_ratio。
- 终赔 final_* 会映射成模型需要的 feat_*。
- 初赔 init_* 只用于盘口异动风控。
"""

import argparse
import csv
import os
import subprocess
import warnings
from datetime import datetime

import joblib
import pandas as pd

from world_cup_features import WORLD_CUP_FEATURE_COLS, build_world_cup_feature_dict, estimate_team_elo
from risk_utils import (
    add_risk_column,
    combo_risk_filter,
    single_match_risk,
    judge_risk_status,
    load_group_standings,
    calculate_match_morale,
    smart_morale_check,
)


warnings.filterwarnings("ignore")

MODEL_PATH = "models/home_win_lgb.pkl"
DEFAULT_INPUT_PATH = "today_matches.csv"
LOG_PATH = "outputs/signals/order_log.csv"
SIGNAL_OUTPUT_PATH = "outputs/signals/today_signals.csv"
COMBO_OUTPUT_PATH = "outputs/signals/today_double_combos.csv"
REVIEW_OUTPUT_PATH = "outputs/signals/today_prediction_review.csv"
INJURY_DB_PATH = "outputs/injury/team_injury_data.csv"
WORLD_CUP_GROUP_TABLE_PATH = "world_cup_group_table.csv"

S_THRESHOLD = 0.85
A_THRESHOLD = 0.70
B_THRESHOLD = 0.55
WORLD_CUP_S_THRESHOLD = 0.78
WORLD_CUP_A_THRESHOLD = 0.60
WORLD_CUP_B_THRESHOLD = 0.50
TOP5_S_THRESHOLD = 0.85
TOP5_A_THRESHOLD = 0.70
TOP5_B_THRESHOLD = 0.55
MAX_DAILY_COMBO = 1

# 动态阈值运行时策略（方向5）
DYNAMIC_WORLD_CUP_THRESHOLDS = {
    "S": WORLD_CUP_S_THRESHOLD,
    "A": WORLD_CUP_A_THRESHOLD,
    "B": WORLD_CUP_B_THRESHOLD,
}
DYNAMIC_POLICY_SUMMARY = "动态阈值：暂无已结算样本，使用世界杯默认阈值"
DYNAMIC_ALLOW_B_SIGNAL = True
DYNAMIC_ALLOW_S_COMBO = True
DYNAMIC_POLICY_MODE = "default"

ALLOWED_LEAGUES = ["英超", "西甲", "意甲", "德甲", "法甲", "英冠", "德乙", "法乙", "葡超"]

SIGNAL_LABEL = {
    "S": "S级必推",
    "A": "A级推荐",
    "B": "B级观望",
}
SIGNAL_TEMPLATE = {
    "S": "🔥 S级必推",
    "A": "✅ A级推荐",
    "B": "⚠️ B级观望",
}

# 信号状态（正常 / 风险 / 高风险）
SIGNAL_STATUS_NORMAL = "正常"
SIGNAL_STATUS_RISK = "风险"
SIGNAL_STATUS_HIGH_RISK = "高风险"

# B 级信号的赔率区间（模型概率不够高，但赔率区间合理时升级为 B 级）
B_GRADE_MIN_PROB = 0.55
B_GRADE_MIN_ODDS = 1.75
B_GRADE_MAX_ODDS = 4.00

# 高赔主胜提示（主胜赔率较高但模型仍看好主胜时特别标记）
HIGH_ODDS_HOME_WIN_MIN_ODDS = 3.50
HIGH_ODDS_HOME_WIN_MIN_PROB = 0.45

# 强队防冷提示（强队赔率过低或变动异常时标记）
STRONG_TEAM_HIGH_ODDS_THRESHOLD = 2.20
STRONG_TEAM_ODDS_CHANGE_WARN = 0.10

# 风险提示阈值（赔率变化/伤停等）
INJURY_RISK_SCORE = 0.5     # 主队有核心伤停时扣 0.5 分
ODDS_RISE_RISK_SCORE = 0.6  # 主胜赔率升高超过阈值时扣 0.6 分
ODDS_FALL_RISK_SCORE = 0.4  # 主胜赔率降低过热时扣 0.4 分（可能诱盘）

# 质量评分满分
QUALITY_FULL_SCORE = 10.0

# S级再过滤：只有满足这些硬条件，才保留为"必推"
S_RECHECK_MIN_QUALITY_SCORE = 8.5
S_RECHECK_MAX_ODDS_MODEL_GAP = 0.12
S_RECHECK_MAX_COMBO_TOTAL_ODDS = 2.20
S_RECHECK_MIN_COMBO_TOTAL_ODDS = 1.60

# ============================================================
# 回测优化：概率校准函数（基于 8534 场回测结果）
# ============================================================
# 回测发现：
# - 模型在 60-80% 区间过度自信（实际命中率比预测低 4-9%）
# - <50% 和 >90% 区间反而校准良好
# - S/A/B 等级命中率均超预期，说明阈值偏保守

PROB_CALIBRATION_RANGES = [
    # (min_prob, max_prob, shrink_ratio)
    # 60-70% 区间：收缩 8%（回测发现平均高估 9.16%）
    (0.60, 0.70, 0.08),
    # 70-80% 区间：收缩 5%
    (0.70, 0.80, 0.05),
    # 80-90% 区间：收缩 3%
    (0.80, 0.90, 0.03),
    # 其他区间保持不变（<60% 和 >90% 校准良好）
]


def calibrate_predicted_probability(raw_prob):
    """
    对模型输出概率做回测校准。

    原理：模型在 60-80% 区间系统性过度自信，
    需要向均值（0.5）收缩一定的比例。

    参数：
    raw_prob: 模型原始输出概率

    返回：校准后的概率
    """
    p = float(raw_prob)
    for min_p, max_p, shrink in PROB_CALIBRATION_RANGES:
        if min_p <= p < max_p:
            # 向均值收缩 shrink 比例
            calibrated = p + (0.5 - p) * shrink
            return round(max(0.01, min(0.99, calibrated)), 4)
    return p


# ============================================================
# 任务2：核心伤停量化 —— 直接调整预测概率
# 原理：主/客队核心球员缺席会显著影响胜率，
# 在模型概率输出后、信号分级前进行一次伤停方向修正。
# ============================================================

INJURY_ADJUST_KEY_OUT_HOME = -0.08    # 主队核心缺阵 → 主胜概率 -8%
INJURY_ADJUST_KEY_OUT_AWAY = +0.05    # 客队核心缺阵 → 主胜概率 +5%
INJURY_ADJUST_MULTI_INJURY_HOME = -0.03  # 主队伤停≥3人 → 额外 -3%
INJURY_ADJUST_MULTI_INJURY_AWAY = +0.02  # 客队伤停≥3人 → 额外 +2%
INJURY_ADJUST_CAP = 0.15              # 伤停调整总幅度上限 ±15%


def adjust_prob_for_injuries(raw_prob, row):
    """
    根据伤停信息调整模型输出的主胜概率。

    规则：
    - 主队核心缺阵：概率 -8%（绝对幅度，下同）
    - 客队核心缺阵：概率 +5%
    - 主队伤停人数 ≥ 3：额外 -3%
    - 客队伤停人数 ≥ 3：额外 +2%
    - 总调整幅度不超过 ±15%

    参数：
    raw_prob: 模型原始输出概率（或已进行淘汰赛/第3轮处理后的值）
    row: 包含 home_key_out / away_key_out / home_injury / away_injury 的 Series

    返回：(adjusted_prob, adjustment_amount, adjustment_desc)
    """
    p = float(raw_prob)

    home_key_out = float(row.get("home_key_out", 0))
    away_key_out = float(row.get("away_key_out", 0))
    home_injury = float(row.get("home_injury", 0))
    away_injury = float(row.get("away_injury", 0))

    delta = 0.0
    parts = []

    if home_key_out > 0:
        delta += INJURY_ADJUST_KEY_OUT_HOME
        parts.append(f"主队核心缺阵{int(home_key_out)}人({INJURY_ADJUST_KEY_OUT_HOME:+.0%})")

    if away_key_out > 0:
        delta += INJURY_ADJUST_KEY_OUT_AWAY
        parts.append(f"客队核心缺阵{int(away_key_out)}人({INJURY_ADJUST_KEY_OUT_AWAY:+.0%})")

    if home_injury >= 3:
        delta += INJURY_ADJUST_MULTI_INJURY_HOME
        parts.append(f"主队伤停{int(home_injury)}人({INJURY_ADJUST_MULTI_INJURY_HOME:+.0%})")

    if away_injury >= 3:
        delta += INJURY_ADJUST_MULTI_INJURY_AWAY
        parts.append(f"客队伤停{int(away_injury)}人({INJURY_ADJUST_MULTI_INJURY_AWAY:+.0%})")

    if not parts:
        return p, 0.0, ""

    # 限制总调整幅度
    if abs(delta) > INJURY_ADJUST_CAP:
        delta = INJURY_ADJUST_CAP if delta > 0 else -INJURY_ADJUST_CAP
        parts.append(f"(已限幅±{INJURY_ADJUST_CAP:.0%})")

    adjusted = max(0.02, min(0.98, p + delta))
    desc = f"伤停调整：{'，'.join(parts)}，概率{p:.0%}→{adjusted:.0%}"
    return round(adjusted, 4), round(delta, 4), desc


# 回测优化后建议阈值（命中率超预期 → 可适当放宽）
# 以下常量用于记录回测结论，不自动修改阈值（保持可追溯）
BACKTEST_OPTIMIZATION_NOTE = (
    "回测结论（8534场 / 近2年）："
    "S级命中率84.0%（预期78%），A级73.0%（预期60%），B级55.1%（预期50%）。"
    "60-80%区间模型过度自信，建议保持阈值不变以保持安全边际。"
)


def detect_high_odds_home_win(pred_prob, home_odds):
    """
    高赔主胜提示：赔率较高但模型仍看好主胜。
    返回 (is_high_odds, hint_text)
    """
    pred_prob = float(pred_prob)
    home_odds = float(home_odds)
    if (home_odds >= HIGH_ODDS_HOME_WIN_MIN_ODDS
            and pred_prob >= HIGH_ODDS_HOME_WIN_MIN_PROB):
        return True, (f"高赔主胜提示：赔率{home_odds:.2f}，模型概率{pred_prob:.2%}，"
                      f"属于高赔率高置信组合，可关注")
    return False, ""


def detect_strong_team_upset_warning(home_odds, init_home_odds, final_home_odds):
    """
    强队防冷提示：强队赔率过低或变动异常时标记。
    返回 (need_warn, hint_text)
    """
    home_odds = float(home_odds)
    init_home_odds = float(init_home_odds)
    final_home_odds = float(final_home_odds)

    hints = []
    if home_odds <= STRONG_TEAM_HIGH_ODDS_THRESHOLD:
        hints.append(f"强队低赔（{home_odds:.2f}），需防冷")

    if init_home_odds > 0:
        change_ratio = (final_home_odds - init_home_odds) / init_home_odds
        if abs(change_ratio) >= STRONG_TEAM_ODDS_CHANGE_WARN:
            direction = "上升" if change_ratio > 0 else "下降"
            hints.append(f"赔率{direction}{change_ratio:.1%}，存在异常波动")

    if hints:
        return True, "；".join(hints)
    return False, ""


def calc_quality_score(row, pred_prob):
    """
    计算信号质量评分（满分 QUALITY_FULL_SCORE）。
    主要考虑：概率置信、伤停影响、赔率稳定性。
    """
    score = QUALITY_FULL_SCORE

    # 1. 概率置信（概率越高，得分越高，占 5 分）
    pred_prob = float(pred_prob)
    if pred_prob >= 0.85:
        score += 0.0
    elif pred_prob >= 0.70:
        score -= 1.0
    elif pred_prob >= 0.55:
        score -= 2.5
    else:
        score -= 4.0

    # 2. 伤停影响（最多扣 2 分）
    home_key_out = float(row.get("home_key_out", 0))
    away_key_out = float(row.get("away_key_out", 0))
    if home_key_out > 0:
        score -= INJURY_RISK_SCORE * 2.0
    if away_key_out > 0:
        # 客队核心缺阵对主队有利，不扣分
        pass
    home_injury = float(row.get("home_injury", 0))
    if home_injury >= 3:
        score -= 1.0

    # 3. 赔率稳定性（最多扣 3 分）
    try:
        ih = float(row["init_home_odds"])
        fh = float(row["final_home_odds"])
        if ih > 0:
            change = abs(fh - ih) / ih
            if change >= 0.15:
                score -= ODDS_RISE_RISK_SCORE * 2.0
            elif change >= 0.08:
                score -= 1.0
    except (KeyError, ValueError, ZeroDivisionError):
        pass

    euro_h_change = float(row.get("euro_h_change", 0.0))
    if euro_h_change < -0.15:
        score -= ODDS_FALL_RISK_SCORE
    elif euro_h_change > 0.15:
        score -= ODDS_RISE_RISK_SCORE

    return round(max(0.0, min(QUALITY_FULL_SCORE, score)), 2)


def build_risk_notes(row, pred_prob):
    """综合生成风险提示文字（结合伤停、赔率异动、高赔/防冷提示）。"""
    notes = []

    # 伤停
    injury_text = build_injury_remark(row)
    if injury_text != "无明显伤停风险":
        notes.append(injury_text)

    # 赔率异动
    try:
        ih = float(row["init_home_odds"])
        fh = float(row["final_home_odds"])
        if ih > 0 and abs(fh - ih) / ih >= 0.10:
            direction = "上升" if fh > ih else "下降"
            notes.append(f"主胜赔率{direction}{abs(fh - ih) / ih:.1%}")
    except (KeyError, ValueError, ZeroDivisionError):
        pass

    # 高赔主胜
    is_high_odds, high_odds_hint = detect_high_odds_home_win(
        pred_prob, row.get("final_home_odds", 0)
    )
    if is_high_odds:
        notes.append(high_odds_hint)

    # 强队防冷
    need_warn, upset_hint = detect_strong_team_upset_warning(
        row.get("final_home_odds", 0),
        row.get("init_home_odds", 0),
        row.get("final_home_odds", 0),
    )
    if need_warn:
        notes.append(upset_hint)

    # === 接入 risk_utils：统一风控标签 ===
    risk_tags = str(row.get("risk_tags", ""))
    risk_score = 0
    try:
        risk_score = int(float(row.get("risk_score", 0)))
    except (ValueError, TypeError):
        risk_score = 0
    if risk_tags and risk_tags != "nan" and len(risk_tags) > 0:
        notes.append(f"风险标签：{risk_tags}（{risk_score}分）")

    return "；".join(notes) if notes else "无明显风险"


def determine_signal_status(row, pred_prob, quality_score):
    """
    根据伤停、赔率变化、质量评分判断信号状态。
    
    先读 risk_utils 统一打标的 risk_score / signal_status_risk，
    再叠加原有伤停、赔率异动、质量评分逻辑。
    
    返回：SIGNAL_STATUS_NORMAL / SIGNAL_STATUS_RISK / SIGNAL_STATUS_HIGH_RISK
    """
    home_key_out = float(row.get("home_key_out", 0))
    euro_h_change = float(row.get("euro_h_change", 0.0))

    risk_flags = 0

    if home_key_out > 0:
        risk_flags += 1
    if euro_h_change > 0.15 or euro_h_change < -0.15:
        risk_flags += 1
    try:
        ih = float(row["init_home_odds"])
        fh = float(row["final_home_odds"])
        if ih > 0 and abs(fh - ih) / ih >= 0.15:
            risk_flags += 1
    except (KeyError, ValueError, ZeroDivisionError):
        pass

    # === 接入 risk_utils：统一风控打分 ===
    risk_score = 0
    try:
        risk_score = int(float(row.get("risk_score", 0)))
    except (ValueError, TypeError):
        risk_score = 0

    # risk_tags 触发的额外风险标记
    signal_status_risk = str(row.get("signal_status_risk", ""))
    if signal_status_risk == "高风险":
        risk_flags += 2
    elif signal_status_risk == "风险":
        risk_flags += 1

    if quality_score < 5.0 or risk_flags >= 2 or risk_score >= 5:
        return SIGNAL_STATUS_HIGH_RISK
    if quality_score < 7.0 or risk_flags >= 1 or risk_score >= 3:
        return SIGNAL_STATUS_RISK
    return SIGNAL_STATUS_NORMAL


def get_league_type(league_name):
    """根据赛事名判断类型，返回对应的信号类型字符串。"""
    if not league_name:
        return "默认"
    name = str(league_name)
    if "世界杯" in name or "World Cup" in name:
        return "世界杯"
    for key in ["英超", "西甲", "德甲", "意甲", "法甲", "Premier", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]:
        if key in name:
            return "五大联赛"
    return "默认"


def league_thresholds(league_name):
    """返回给定联赛对应的 S/A/B 阈值。"""
    ltype = get_league_type(league_name)
    if ltype == "世界杯":
        return (
            DYNAMIC_WORLD_CUP_THRESHOLDS["S"],
            DYNAMIC_WORLD_CUP_THRESHOLDS["A"],
            DYNAMIC_WORLD_CUP_THRESHOLDS["B"],
        )
    if ltype == "五大联赛":
        return TOP5_S_THRESHOLD, TOP5_A_THRESHOLD, TOP5_B_THRESHOLD
    return S_THRESHOLD, A_THRESHOLD, B_THRESHOLD


def grade_signal(pred_prob, league, home_odds=None):
    """
    信号分级，支持 B 级信号（概率不达 A 级但赔率区间合理时）。

    世界杯特殊规则：
    - 淘汰赛阶段：最高只给 A 级，不给 S 级（不确定性高）
    - 小组赛第3轮：概率上限 0.80，最高只给 A 级

    参数：
    pred_prob: 模型预测主胜概率
    league: 联赛名
    home_odds: 可选，主胜赔率（用于 B 级信号赔率区间判断）

    返回：
    grade: S/A/B/None
    passed: True 表示进入可用信号
    reason: 分级说明
    """
    is_world_cup = get_league_type(league) == "世界杯"
    if not is_world_cup and league not in ALLOWED_LEAGUES:
        return None, False, "联赛不在白名单"

    # 判断世界杯具体阶段
    wc_stage = classify_world_cup_stage(league) if is_world_cup else None
    is_knockout = (wc_stage == "knockout")
    is_group3 = (wc_stage == "group_3")

    pred_prob = float(pred_prob)
    s_th, a_th, b_th = league_thresholds(league)

    # === 淘汰赛 / 小组赛第3轮特殊处理 ===
    if is_knockout:
        # 淘汰赛：最高只给 A 级，且阈值收紧（S 级阈值当 A 级用）
        if pred_prob >= s_th:
            return "A", True, f"淘汰赛A级信号（概率{pred_prob:.2f}，淘汰赛限制不给S级）"
        elif pred_prob >= a_th:
            return "A", True, f"淘汰赛A级信号（概率{pred_prob:.2f}）"
        elif pred_prob >= b_th:
            if not DYNAMIC_ALLOW_B_SIGNAL:
                return None, False, "动态风控禁用B级信号"
            return "B", True, f"淘汰赛B级观望信号（概率{pred_prob:.2f}）"
        else:
            return None, False, f"淘汰赛概率低于B级阈值{b_th:.2f}"

    if is_group3:
        # 小组赛第3轮：不给S级，概率上限被外部约束为0.80
        if pred_prob >= a_th:
            return "A", True, f"小组赛第3轮A级信号（概率{pred_prob:.2f}，战意因素不给S级）"
        elif pred_prob >= b_th:
            if not DYNAMIC_ALLOW_B_SIGNAL:
                return None, False, "动态风控禁用B级信号"
            return "B", True, f"小组赛第3轮B级观望信号（概率{pred_prob:.2f}）"
        else:
            return None, False, f"小组赛第3轮概率低于B级阈值{b_th:.2f}"

    # === 正常逻辑（小组赛1-2轮 + 其他联赛）===
    if pred_prob >= s_th:
        return "S", True, f"S级信号（阈值 {s_th:.2f}）"
    elif pred_prob >= a_th:
        return "A", True, f"A级信号（阈值 {a_th:.2f}）"
    elif pred_prob >= b_th:
        if not DYNAMIC_ALLOW_B_SIGNAL:
            return None, False, "动态风控禁用B级信号"
        if home_odds is not None:
            try:
                ho = float(home_odds)
                if B_GRADE_MIN_ODDS <= ho <= B_GRADE_MAX_ODDS:
                    return "B", True, (f"B级观望信号（概率{pred_prob:.2f}，"
                                       f"赔率{ho:.2f}在合理区间）")
            except (ValueError, TypeError):
                pass
        return "B", True, f"B级观望信号（概率{pred_prob:.2f}，达到B级阈值{b_th:.2f}）"
    else:
        return None, False, f"概率低于B级阈值{b_th:.2f}"

DEFAULT_ELO = 1500

# 盘口异动风控阈值
ODDS_CHANGE_RATIO = 0.8
ODDS_RISE_RATIO = 1.2

# 连黑保护：连续 3 黑自动停发
MAX_LOSE_STREAK = 3

FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds",
    "home_elo", "away_elo", "elo_diff"
] + WORLD_CUP_FEATURE_COLS

FEATURE_SNAPSHOT_COLS = FEATURE_COLS + [
    "home_injury", "home_key_out", "away_injury", "away_key_out",
    "euro_h_change", "euro_d_change", "euro_a_change",
    "asia_line_change", "asia_home_odds_change"
]

LOG_HEADER = [
    "日期", "赛事日期", "单子等级", "联赛", "对阵",
    "预测概率", "主胜概率", "平局概率估算", "客胜概率估算",
    "所选方向", "赔率", "串关类型", "组合赔率", "赛后结果",
    "信号状态", "质量评分", "风险提示", "S级复核", "备注"
] + FEATURE_SNAPSHOT_COLS


def init_log():
    """初始化或兼容升级日志文件表头。"""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    if not os.path.exists(LOG_PATH):
        pd.DataFrame(columns=LOG_HEADER).to_csv(LOG_PATH, index=False, encoding="utf-8-sig")
        return

    try:
        old_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=LOG_HEADER).to_csv(LOG_PATH, index=False, encoding="utf-8-sig")
        return

    changed = False
    for col in LOG_HEADER:
        if col not in old_df.columns:
            old_df[col] = ""
            changed = True
    if changed or list(old_df.columns) != LOG_HEADER:
        old_df = old_df[LOG_HEADER]
        old_df.to_csv(LOG_PATH, index=False, encoding="utf-8-sig")


def write_log(data):
    """写入单条信号日志。"""
    with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_HEADER)
        writer.writerow(data)


def get_injury_feature(team_name):
    """读取最新小时级采集的伤停数据。"""
    try:
        inj_df = pd.read_csv(INJURY_DB_PATH, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0, 0

    if inj_df.empty or "team_name" not in inj_df.columns:
        return 0, 0

    res = inj_df[inj_df["team_name"].astype(str) == str(team_name)]
    if len(res) == 0:
        return 0, 0

    row = res.iloc[-1]
    injury_count = pd.to_numeric(row.get("injury_count", 0), errors="coerce")
    key_player_out = pd.to_numeric(row.get("key_player_out", 0), errors="coerce")
    injury_count = 0 if pd.isna(injury_count) else int(injury_count)
    key_player_out = 0 if pd.isna(key_player_out) else int(key_player_out)
    return injury_count, key_player_out


def build_injury_remark(row):
    """根据主客队伤停情况生成备注。"""
    remarks = []
    if row.get("home_injury", 0) > 0:
        remarks.append(f"主队伤停{int(row['home_injury'])}人")
    if row.get("home_key_out", 0) == 1:
        remarks.append("主队核心缺阵")
    if row.get("away_injury", 0) > 0:
        remarks.append(f"客队伤停{int(row['away_injury'])}人")
    if row.get("away_key_out", 0) == 1:
        remarks.append("客队核心缺阵")
    return "；".join(remarks) if remarks else "无明显伤停风险"


def estimate_three_way_probs(home_prob, draw_odds, away_odds, league=None,
                              home_key_out=0, away_key_out=0, home_injury=0, away_injury=0):
    """
    用二分类主胜概率 + 平/客赔率隐含比例，估算平局和客胜概率。

    注意：当前模型只训练了"主胜/非主胜"，所以平局和客胜不是模型直接预测值。

    世界杯淘汰赛增强（任务3）：
    - 淘汰赛 90 分钟内平局概率显著更高，且可能进入加时/点球，
      因此对 non_home_prob 的分配向平局方向倾斜 +10%。

    伤停调整增强（任务4）：
    - 主/客队核心球员缺席或多人伤停会先修正主胜概率，
      修正后再按赔率比例分配平局与客胜。
    """
    # === 伤停预调整：先修正主胜概率 ===
    injury_delta = 0.0
    home_key_out = float(home_key_out)
    away_key_out = float(away_key_out)
    home_injury = float(home_injury)
    away_injury = float(away_injury)
    if home_key_out > 0:
        injury_delta += INJURY_ADJUST_KEY_OUT_HOME
    if away_key_out > 0:
        injury_delta += INJURY_ADJUST_KEY_OUT_AWAY
    if home_injury >= 3:
        injury_delta += INJURY_ADJUST_MULTI_INJURY_HOME
    if away_injury >= 3:
        injury_delta += INJURY_ADJUST_MULTI_INJURY_AWAY
    if abs(injury_delta) > INJURY_ADJUST_CAP:
        injury_delta = INJURY_ADJUST_CAP if injury_delta > 0 else -INJURY_ADJUST_CAP

    home_prob = float(home_prob)
    if injury_delta != 0:
        home_prob = max(0.02, min(0.98, home_prob + injury_delta))

    non_home_prob = max(0.0, 1.0 - home_prob)
    draw_imp = 1 / float(draw_odds) if float(draw_odds) > 0 else 0
    away_imp = 1 / float(away_odds) if float(away_odds) > 0 else 0
    total_imp = draw_imp + away_imp

    if total_imp <= 0:
        return home_prob, round(non_home_prob / 2, 4), round(non_home_prob / 2, 4)

    # === 任务3：淘汰赛平局概率上调 ===
    is_knockout = False
    if league is not None:
        is_knockout = is_world_cup_knockout(str(league))

    base_draw_share = draw_imp / total_imp
    base_away_share = away_imp / total_imp

    if is_knockout:
        # 平局占比向平局倾斜：在原有赔率隐含比例基础上，平局多拿 10% 的 non_home_prob
        boost = 0.10
        # 加权重分配
        adjusted_draw_share = base_draw_share + boost
        adjusted_away_share = base_away_share - boost
        # 确保不低于 0
        if adjusted_draw_share < 0:
            adjusted_draw_share = 0
            adjusted_away_share = 1.0
        if adjusted_away_share < 0:
            adjusted_away_share = 0
            adjusted_draw_share = 1.0
        draw_prob = non_home_prob * adjusted_draw_share
        away_prob = non_home_prob * adjusted_away_share
        return round(home_prob, 4), round(draw_prob, 4), round(away_prob, 4)

    draw_prob = non_home_prob * base_draw_share
    away_prob = non_home_prob * base_away_share
    return round(home_prob, 4), round(draw_prob, 4), round(away_prob, 4)


def get_latest_lose_streak(log_df):
    """统计日志最后一段连续黑单数量，仅统计已结算红/黑。"""
    if log_df.empty or "赛后结果" not in log_df.columns:
        return 0, pd.DataFrame()

    settled = log_df[log_df["赛后结果"].isin(["红", "黑"])].copy()
    if settled.empty:
        return 0, pd.DataFrame()

    settled["日期"] = pd.to_datetime(settled["日期"], errors="coerce")
    if "赛事日期" in settled.columns:
        settled["赛事日期"] = pd.to_datetime(settled["赛事日期"], errors="coerce")
        settled = settled.sort_values(["日期", "赛事日期"]).reset_index(drop=True)
    else:
        settled = settled.sort_values("日期").reset_index(drop=True)

    streak_rows = []
    for _, row in settled.iloc[::-1].iterrows():
        if row["赛后结果"] == "黑":
            streak_rows.append(row)
        else:
            break

    if not streak_rows:
        return 0, pd.DataFrame()

    streak_df = pd.DataFrame(streak_rows[::-1]).reset_index(drop=True)
    return len(streak_df), streak_df


def get_recent_settled_log(log_df, limit=10, world_cup_only=True):
    """读取最近已结算红/黑样本，用于动态阈值调节。"""
    if log_df.empty or "赛后结果" not in log_df.columns:
        return pd.DataFrame()

    settled = log_df[log_df["赛后结果"].isin(["红", "黑"])].copy()
    if world_cup_only and "联赛" in settled.columns:
        wc_settled = settled[settled["联赛"].astype(str).str.contains("世界杯|World Cup", regex=True, na=False)].copy()
        if not wc_settled.empty:
            settled = wc_settled

    if settled.empty:
        return pd.DataFrame()

    settled["日期"] = pd.to_datetime(settled.get("日期"), errors="coerce")
    if "赛事日期" in settled.columns:
        settled["赛事日期"] = pd.to_datetime(settled["赛事日期"], errors="coerce")
        settled = settled.sort_values(["日期", "赛事日期"]).reset_index(drop=True)
    else:
        settled = settled.sort_values("日期").reset_index(drop=True)
    return settled.tail(limit).reset_index(drop=True)


def reset_dynamic_threshold_policy():
    """重置为世界杯默认阈值。"""
    global DYNAMIC_WORLD_CUP_THRESHOLDS
    global DYNAMIC_POLICY_SUMMARY
    global DYNAMIC_ALLOW_B_SIGNAL
    global DYNAMIC_ALLOW_S_COMBO
    global DYNAMIC_POLICY_MODE

    DYNAMIC_WORLD_CUP_THRESHOLDS = {
        "S": WORLD_CUP_S_THRESHOLD,
        "A": WORLD_CUP_A_THRESHOLD,
        "B": WORLD_CUP_B_THRESHOLD,
    }
    DYNAMIC_POLICY_SUMMARY = "动态阈值：暂无已结算样本，使用世界杯默认阈值"
    DYNAMIC_ALLOW_B_SIGNAL = True
    DYNAMIC_ALLOW_S_COMBO = True
    DYNAMIC_POLICY_MODE = "default"


def update_dynamic_threshold_policy():
    """
    根据最近已结算记录动态调整世界杯阈值。

    规则：
    - 最近10单命中率 >= 70%：略放宽B级，允许更多观望单
    - 最近10单命中率 < 50%：收紧S/A/B阈值
    - 连续2黑：禁用B级
    - 连续3黑：由 check_lose_streak() 暂停发单
    - 最近S级命中率 < 60% 且样本>=5：取消S+S二串一
    """
    reset_dynamic_threshold_policy()

    global DYNAMIC_WORLD_CUP_THRESHOLDS
    global DYNAMIC_POLICY_SUMMARY
    global DYNAMIC_ALLOW_B_SIGNAL
    global DYNAMIC_ALLOW_S_COMBO
    global DYNAMIC_POLICY_MODE

    try:
        log_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return DYNAMIC_POLICY_SUMMARY

    recent = get_recent_settled_log(log_df, limit=10, world_cup_only=True)
    streak_count, _ = get_latest_lose_streak(log_df)

    if recent.empty:
        DYNAMIC_POLICY_SUMMARY = "动态阈值：无世界杯已结算样本，使用默认阈值"
        return DYNAMIC_POLICY_SUMMARY

    hit_rate = (recent["赛后结果"] == "红").mean()
    sample_count = len(recent)

    if hit_rate >= 0.70 and streak_count == 0:
        DYNAMIC_POLICY_MODE = "loose"
        DYNAMIC_WORLD_CUP_THRESHOLDS = {
            "S": WORLD_CUP_S_THRESHOLD,
            "A": max(0.56, WORLD_CUP_A_THRESHOLD - 0.02),
            "B": max(0.45, WORLD_CUP_B_THRESHOLD - 0.03),
        }
        DYNAMIC_ALLOW_B_SIGNAL = True
        DYNAMIC_POLICY_SUMMARY = (
            f"动态阈值：最近{sample_count}单命中率{hit_rate:.0%}，轻微放宽 "
            f"S/A/B={DYNAMIC_WORLD_CUP_THRESHOLDS['S']:.2f}/"
            f"{DYNAMIC_WORLD_CUP_THRESHOLDS['A']:.2f}/"
            f"{DYNAMIC_WORLD_CUP_THRESHOLDS['B']:.2f}"
        )
    elif hit_rate < 0.50:
        DYNAMIC_POLICY_MODE = "tight"
        DYNAMIC_WORLD_CUP_THRESHOLDS = {
            "S": min(0.88, WORLD_CUP_S_THRESHOLD + 0.03),
            "A": min(0.70, WORLD_CUP_A_THRESHOLD + 0.05),
            "B": min(0.60, WORLD_CUP_B_THRESHOLD + 0.05),
        }
        DYNAMIC_ALLOW_B_SIGNAL = streak_count < 2
        DYNAMIC_POLICY_SUMMARY = (
            f"动态阈值：最近{sample_count}单命中率{hit_rate:.0%}，收紧 "
            f"S/A/B={DYNAMIC_WORLD_CUP_THRESHOLDS['S']:.2f}/"
            f"{DYNAMIC_WORLD_CUP_THRESHOLDS['A']:.2f}/"
            f"{DYNAMIC_WORLD_CUP_THRESHOLDS['B']:.2f}"
        )
    else:
        DYNAMIC_POLICY_MODE = "default"
        DYNAMIC_POLICY_SUMMARY = (
            f"动态阈值：最近{sample_count}单命中率{hit_rate:.0%}，保持默认 "
            f"S/A/B={WORLD_CUP_S_THRESHOLD:.2f}/{WORLD_CUP_A_THRESHOLD:.2f}/{WORLD_CUP_B_THRESHOLD:.2f}"
        )

    if streak_count >= 2:
        DYNAMIC_ALLOW_B_SIGNAL = False
        DYNAMIC_POLICY_SUMMARY += f"；连续{streak_count}黑，临时禁用B级信号"

    if "单子等级" in log_df.columns:
        s_recent = get_recent_settled_log(log_df[log_df["单子等级"].astype(str) == "S"], limit=10, world_cup_only=True)
        if len(s_recent) >= 5:
            s_hit_rate = (s_recent["赛后结果"] == "红").mean()
            if s_hit_rate < 0.60:
                DYNAMIC_ALLOW_S_COMBO = False
                DYNAMIC_POLICY_SUMMARY += f"；最近S级命中率{s_hit_rate:.0%}，暂停S+S二串一"

    return DYNAMIC_POLICY_SUMMARY


def check_lose_streak():
    """连黑保护检查。返回 True 表示允许继续发单。"""
    try:
        log_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return True

    streak_count, _ = get_latest_lose_streak(log_df)
    return streak_count < MAX_LOSE_STREAK


def auto_diagnose_lose():
    """连黑触发时，自动诊断问题并输出报告。"""
    try:
        log_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        print("暂无历史数据，无法诊断")
        return

    streak_count, streak_df = get_latest_lose_streak(log_df)
    if streak_count < MAX_LOSE_STREAK or streak_df.empty:
        return

    print("\n" + "=" * 70)
    print("📊 【连黑自动诊断报告】")
    print(f"本次连续黑单场次：{len(streak_df)} 场")
    print("-" * 70)

    league_cnt = streak_df["联赛"].value_counts() if "联赛" in streak_df.columns else pd.Series(dtype=int)
    print("1. 问题集中联赛：")
    if league_cnt.empty:
        print("   无联赛字段，无法统计")
    else:
        for league, cnt in league_cnt.items():
            print(f"   {league}：{cnt} 场")

    level_cnt = streak_df["单子等级"].value_counts() if "单子等级" in streak_df.columns else pd.Series(dtype=int)
    print("\n2. 问题信号等级：")
    if level_cnt.empty:
        print("   无信号等级字段，无法统计")
    else:
        for level, cnt in level_cnt.items():
            print(f"   {level}级：{cnt} 场")

    print("\n3. 黑单场次预测概率分布：")
    if "预测概率" in streak_df.columns:
        prob_list = pd.to_numeric(streak_df["预测概率"], errors="coerce").dropna()
        if len(prob_list) > 0:
            print(f"   最低概率：{prob_list.min():.2%} | 最高概率：{prob_list.max():.2%}")
        else:
            print("   预测概率为空，无法统计")
    else:
        print("   无预测概率字段，无法统计")

    if "联赛" in streak_df.columns and "世界杯" in streak_df["联赛"].values:
        print("\n4. 世界杯场次检查：")
        for _, row in streak_df.iterrows():
            if row["联赛"] == "世界杯":
                match_round = row["match_round"] if "match_round" in streak_df.columns else "未知"
                print(f"   对阵：{row.get('对阵', '未知')} | 轮次：{match_round}")

    print("\n💡 诊断建议：")
    if "世界杯" in league_cnt.index:
        print("   - 世界杯冷门偏高，建议临时收紧概率阈值或扩大过滤范围")
    if "S" in level_cnt.index:
        print("   - 高置信S级出现误判，建议补充伤停/体能特征，或复盘盘口数据")
    if "A" in level_cnt.index and "S" not in level_cnt.index:
        print("   - 连黑主要来自A级单，建议临时只保留S级或提高A级阈值")
    if not league_cnt.empty:
        top_league = league_cnt.index[0]
        print(f"   - 优先复盘 {top_league} 的近期赛程密度、伤停和赔率异动")
    print("=" * 70 + "\n")


def trigger_incremental_learning():
    """连黑诊断完成后，后台触发模型增量学习。"""
    try:
        subprocess.Popen(["python", "model_incremental_train.py"], cwd=os.getcwd())
        print("🔄 已触发模型增量学习任务")
    except Exception as exc:
        print(f"模型增量学习任务触发失败：{exc}")


def normalize_input_columns(matches_df):
    """统一字段：终赔映射为模型赔率特征，初赔缺失时用终赔兜底。"""
    df = matches_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 兼容旧字段：如果没有 final_*，则尝试使用 home_odds/draw_odds/away_odds 或 feat_*。
    fallback_map = {
        "final_home_odds": ["home_odds", "feat_home_odds"],
        "final_draw_odds": ["draw_odds", "feat_draw_odds"],
        "final_away_odds": ["away_odds", "feat_away_odds"],
    }
    for final_col, candidates in fallback_map.items():
        if final_col not in df.columns:
            for candidate in candidates:
                if candidate in df.columns:
                    df[final_col] = df[candidate]
                    break

    # 初赔缺失时用终赔兜底，这样不会因为旧格式输入直接报错。
    init_defaults = {
        "init_home_odds": "final_home_odds",
        "init_draw_odds": "final_draw_odds",
        "init_away_odds": "final_away_odds",
    }
    for init_col, final_col in init_defaults.items():
        if init_col not in df.columns and final_col in df.columns:
            df[init_col] = df[final_col]

    # 模型需要的赔率特征来自终赔。
    df["feat_home_odds"] = df["final_home_odds"]
    df["feat_draw_odds"] = df["final_draw_odds"]
    df["feat_away_odds"] = df["final_away_odds"]
    df["hda_ratio"] = df["feat_home_odds"] / (df["feat_draw_odds"] + df["feat_away_odds"])

    odds_defaults = {
        "euro_h_change": 0.0,
        "euro_d_change": 0.0,
        "euro_a_change": 0.0,
        "asia_line_change": 0.0,
        "asia_home_odds_change": 0.0,
    }
    for col, default in odds_defaults.items():
        if col not in df.columns:
            df[col] = default

    if "home_elo" not in df.columns:
        df["home_elo"] = DEFAULT_ELO
    if "away_elo" not in df.columns:
        df["away_elo"] = DEFAULT_ELO

    # 世界杯/国家队实力特征：如果 today_matches.csv 已经生成则直接使用，
    # 如果旧文件没有这些列，则在这里兜底生成。
    wc_feature_rows = []
    for _, row in df.iterrows():
        wc_features = build_world_cup_feature_dict(row["home_team"], row["away_team"])
        wc_feature_rows.append(wc_features)

        if "世界杯" in str(row.get("league", "")) or "World Cup" in str(row.get("league", "")):
            if float(row.get("home_elo", DEFAULT_ELO)) == DEFAULT_ELO:
                df.loc[row.name, "home_elo"] = estimate_team_elo(row["home_team"], DEFAULT_ELO)
            if float(row.get("away_elo", DEFAULT_ELO)) == DEFAULT_ELO:
                df.loc[row.name, "away_elo"] = estimate_team_elo(row["away_team"], DEFAULT_ELO)

    wc_feature_df = pd.DataFrame(wc_feature_rows)
    for col in WORLD_CUP_FEATURE_COLS:
        if col not in df.columns:
            df[col] = wc_feature_df[col].values
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(wc_feature_df[col])

    df["elo_diff"] = df["home_elo"] - df["away_elo"]

    injury_features = df.apply(
        lambda row: pd.Series({
            "home_injury": get_injury_feature(row["home_team"])[0],
            "home_key_out": get_injury_feature(row["home_team"])[1],
            "away_injury": get_injury_feature(row["away_team"])[0],
            "away_key_out": get_injury_feature(row["away_team"])[1],
        }),
        axis=1,
    )
    df = pd.concat([df, injury_features], axis=1)

    required_cols = [
        "date", "league", "home_team", "away_team",
        "init_home_odds", "init_draw_odds", "init_away_odds",
        "final_home_odds", "final_draw_odds", "final_away_odds",
        "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
        "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
        "h2h_home_win_rate",
        "feat_home_odds", "feat_draw_odds", "feat_away_odds",
        "hda_ratio", "home_elo", "away_elo", "elo_diff",
        "home_rank_score", "away_rank_score", "rank_score_diff",
        "home_squad_score", "away_squad_score", "squad_score_diff",
        "home_injury", "home_key_out", "away_injury", "away_key_out",
        "euro_h_change", "euro_d_change", "euro_a_change",
        "asia_line_change", "asia_home_odds_change",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"当日比赛数据缺少必要字段：{missing}")

    return df


def odds_risk_filter(row):
    """
    过滤异常盘口/赔率异动场次。

    返回：
    passed: True 表示通过风控
    reason: 通过或剔除原因
    """
    ih = float(row["init_home_odds"])
    fh = float(row["final_home_odds"])
    ia = float(row["init_away_odds"])
    fa = float(row["final_away_odds"])
    idr = float(row["init_draw_odds"])
    fdr = float(row["final_draw_odds"])

    if ih <= 0 or ia <= 0 or idr <= 0:
        return False, "初赔存在异常值"

    if fh / ih < ODDS_CHANGE_RATIO:
        return False, "主胜赔率大幅下跌，疑似过热诱盘"
    if fa / ia < ODDS_CHANGE_RATIO:
        return False, "客胜赔率大幅下跌，疑似爆冷信号"
    if fdr / idr > ODDS_RISE_RATIO:
        return False, "平赔大幅拉升，疑似诱平风险"
    if float(row.get("euro_h_change", 0.0)) < -0.15:
        return False, "欧盘主胜降幅超过15%，疑似过热"
    if float(row.get("asia_line_change", 0.0)) > 0 and float(row.get("asia_home_odds_change", 0.0)) < -0.10:
        return False, "亚盘升盘且主队水位下降，疑似过热"
    return True, "盘口风控通过"


# ============================================================
# 方向4：世界杯专属赔率风控增强
# ============================================================

# 世界杯赔率-概率错位阈值
# 赔率很低但模型概率不高 → 风险信号（如德国vs库拉索：赔率1.27=隐含78%，模型仅68%）
LOW_ODDS_THRESHOLD = 1.50           # 低于此赔率视为"低赔强队场"
LOW_ODDS_MIN_PROB = 0.70            # 低赔场模型概率应至少达到此值
LOW_ODDS_GAP_WARN = 0.10            # 隐含胜率 - 模型概率 > 10% 时触发警告
LOW_ODDS_GAP_DANGER = 0.18          # 差距 > 18% 时标记为高危

# 超高赔冷门概率异常
HIGH_ODDS_THRESHOLD = 5.00          # 赔率高于此值视为冷门候选
HIGH_ODDS_MAX_PROB = 0.35           # 但模型给概率超过此值时反而要警惕（说明不看好爆冷）

# 小组赛第3轮战意风险
MOTIVATION_RISK_ODDS_MIN = 1.20     # 超低赔种子队可能轮换
MOTIVATION_RISK_ODDS_MAX = 1.60


def calc_implied_win_prob(odds):
    """从赔率计算隐含胜率（不抽水校准，只做相对判断）。"""
    try:
        o = float(odds)
        if o <= 1.0:
            return 1.0
        return 1.0 / o
    except (ValueError, TypeError):
        return 0.0


def world_cup_low_odds_risk_check(row, pred_prob):
    """
    世界杯低赔过热检测：赔率很低但模型概率不高时，标记风险。

    返回：(risk_level, hint)
    risk_level: 'none' / 'warn' / 'danger'
    """
    league = str(row.get("league", ""))
    if "世界杯" not in league:
        return "none", ""

    home_odds = float(row.get("final_home_odds", 0))
    if home_odds <= 0:
        return "none", ""

    pred_prob = float(pred_prob)

    # === 低赔强队场：赔率 < 1.50 但模型概率未跟上 ===
    if home_odds < LOW_ODDS_THRESHOLD:
        implied_prob = calc_implied_win_prob(home_odds)  # 如1.27→78.7%
        gap = implied_prob - pred_prob  # 正数表示赔率比模型更看好主队

        if gap >= LOW_ODDS_GAP_DANGER:
            return "danger", (f"⚠️ 高危低赔错位：赔率{home_odds:.2f}(隐含{implied_prob:.0%})"
                             f" vs 模型{pred_prob:.0%}，差距{gap:.0%}，疑似过热爆冷风险")
        elif gap >= LOW_ODDS_GAP_WARN:
            return "warn", (f"⚠️ 低赔错位警告：赔率{home_odds:.2f}(隐含{implied_prob:.0%})"
                           f" vs 模型{pred_prob:.0%}，差距{gap:.0%}，需警惕")

    # === 超高赔场：赔率>5但模型概率过高 ===
    if home_odds >= HIGH_ODDS_THRESHOLD and pred_prob >= HIGH_ODDS_MAX_PROB:
        return "warn", (f"高赔概率异常：赔率{home_odds:.2f}但模型概率{pred_prob:.0%}，"
                       f"市场与模型分歧，暂不建议跟")

    return "none", ""


def load_world_cup_group_table(path=WORLD_CUP_GROUP_TABLE_PATH):
    """读取世界杯小组积分表；不存在时返回空表，不影响主流程。"""
    try:
        table = pd.read_csv(path, encoding="utf-8-sig")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()

    required = ["group", "team", "played", "points", "goals_for", "goals_against", "goal_diff", "status"]
    for col in required:
        if col not in table.columns:
            table[col] = ""

    numeric_cols = ["played", "points", "goals_for", "goals_against", "goal_diff"]
    for col in numeric_cols:
        table[col] = pd.to_numeric(table[col], errors="coerce").fillna(0)

    table["team"] = table["team"].astype(str).str.strip()
    table["status"] = table["status"].astype(str).str.strip()
    return table[required]


def get_group_team_status(team_name, group_table):
    """从小组积分表中获取球队状态。"""
    if group_table is None or group_table.empty:
        return None
    team = str(team_name).strip()
    res = group_table[group_table["team"] == team]
    if res.empty:
        return None
    row = res.iloc[-1].to_dict()
    return row


def infer_motivation_from_status(team_status):
    """
    根据 status 字段推断战意。

    推荐 status：
    已出线 / 打平出线 / 必须赢 / 已淘汰 / 争第一 / 轮换风险
    """
    if not team_status:
        return "未知", "无小组积分状态"

    status = str(team_status.get("status", "")).strip()
    points = float(team_status.get("points", 0))

    if any(key in status for key in ["必须赢", "生死战", "争出线"]):
        return "强", f"状态={status}，战意增强"
    if any(key in status for key in ["打平出线", "平即可", "默契"]):
        return "平局倾向", f"状态={status}，平局风险提高"
    if any(key in status for key in ["已出线", "轮换", "锁定"]):
        return "轮换风险", f"状态={status}，可能轮换"
    if any(key in status for key in ["已淘汰", "出局"]):
        return "不稳定", f"状态={status}，战意不稳定"
    if any(key in status for key in ["争第一", "争头名"]):
        return "强", f"状态={status}，仍有争胜动力"
    if points >= 6:
        return "轮换风险", "积分≥6，可能提前出线轮换"
    return "未知", "状态未明确"


def detect_world_cup_motivation_risk(row, pred_prob, all_matches_df=None):
    """
    小组赛第3轮战意风险检测（双模式）。

    模式 1（智能）：有小组积分表数据 → 用 calculate_match_morale() 精确判断每队形势
    模式 2（回退）：无积分表数据 → 用旧逻辑（基于赔率错位的启发式）

    返回：(risk_level, hint)
    """
    league = str(row.get("league", ""))
    if classify_world_cup_stage(league) != "group_3":
        return "none", ""

    home_odds = float(row.get("final_home_odds", 0))
    pred_prob = float(pred_prob)
    home_team = str(row.get("home_team", ""))
    away_team = str(row.get("away_team", ""))

    # === 模式 1：智能战意计算 ===
    standings = load_group_standings()
    if not standings.empty:
        home_sit, away_sit, match_adj, combined_desc = calculate_match_morale(row, standings)
        if home_sit is not None and (home_sit != "未知" or away_sit != "未知"):
            # 主队轮换风险 → danger
            if "轮换" in (home_sit or "") and pred_prob < 0.80:
                return "danger", f"⚠️ 第3轮战意高危：{combined_desc}，模型{pred_prob:.0%}，需防轮换/保平"
            if "轮换" in (away_sit or "") and pred_prob > 0.65:
                return "warn", f"⚠️ 第3轮客队轮换：{combined_desc}，但模型看好主队{pred_prob:.0%}"
            # 平局倾向 → danger
            if "打平" in (home_sit or ""):
                return "danger", f"⚠️ 第3轮平局风险：{combined_desc}，主胜信号建议降级"
            # 淘汰队不稳 → warn
            if "淘汰队不稳" in (home_sit or "") or "淘汰队不稳" in (away_sit or ""):
                return "warn", f"⚠️ 第3轮淘汰队不稳：{combined_desc}，存在放手一搏风险"
            # 双方战意都极高 → 正常比赛，无额外风险
            # （争第一/必须赢 → 战意极高，不触发风险信号）

    # === 模式 2：回退到旧逻辑 + 赔率启发式 ===
    group_table = load_world_cup_group_table()
    home_status = get_group_team_status(home_team, group_table)
    away_status = get_group_team_status(away_team, group_table)
    home_motivation, home_reason = infer_motivation_from_status(home_status)
    away_motivation, away_reason = infer_motivation_from_status(away_status)

    # === 明确战意表优先：已出线/打平即可时，主胜信号风险上升 ===
    if home_motivation == "轮换风险" and pred_prob < 0.80:
        return "danger", (f"⚠️ 第3轮战意高危：{home_team}{home_reason}，模型{pred_prob:.0%}，"
                          f"需防轮换或保平")
    if home_motivation == "平局倾向":
        return "danger", f"⚠️ 第3轮平局风险：{home_team}{home_reason}，主胜信号建议降级"
    if away_motivation == "强" and pred_prob < 0.70:
        return "warn", f"⚠️ 第3轮对手战意：{away_team}{away_reason}，主胜概率{pred_prob:.0%}需复核"
    if home_motivation == "不稳定" or away_motivation == "不稳定":
        return "warn", f"⚠️ 第3轮淘汰队不稳定：{home_team}/{away_team}存在无欲无求或放手一搏风险"

    # === 种子队低赔但信心不足 ===
    if MOTIVATION_RISK_ODDS_MIN <= home_odds <= MOTIVATION_RISK_ODDS_MAX and pred_prob < 0.65:
        return "warn", (f"⚠️ 第3轮战意风险：{home_team}赔率{home_odds:.2f}但模型仅{pred_prob:.0%}，"
                       f"可能已出线轮换或{away_team}有爆冷动力")

    # === 极低赔超级热门（<1.20）+ 概率<80%：最危险 ===
    if home_odds > 0 and home_odds < MOTIVATION_RISK_ODDS_MIN and pred_prob < 0.80:
        return "danger", (f"⚠️ 第3轮高危爆冷：{home_team}赔率仅{home_odds:.2f}但模型{pred_prob:.0%}，"
                         f"极可能轮换替补/战意不足")

    return "none", ""


def compute_signal_post_risk_adjustment(row, pred_prob, current_grade, current_status,
                                        all_matches_df=None):
    """
    信号风控后处理：结合赔率错位 + 战意风险，给出最终等级建议。

    返回：(new_grade, new_status, extra_notes, should_downgrade)
    """
    extra_notes = []
    should_downgrade = False
    final_status = current_status

    # 1. 低赔错位风险
    risk1, hint1 = world_cup_low_odds_risk_check(row, pred_prob)
    if risk1 != "none":
        extra_notes.append(hint1)
        if risk1 == "danger":
            should_downgrade = True
            final_status = SIGNAL_STATUS_HIGH_RISK
        elif risk1 == "warn":
            final_status = SIGNAL_STATUS_RISK

    # 2. 小组赛第3轮战意风险
    risk2, hint2 = detect_world_cup_motivation_risk(row, pred_prob, all_matches_df)
    if risk2 != "none":
        extra_notes.append(hint2)
        if risk2 == "danger":
            should_downgrade = True
            final_status = SIGNAL_STATUS_HIGH_RISK
        elif risk2 == "warn":
            final_status = SIGNAL_STATUS_RISK

    # 决定是否降级
    new_grade = current_grade
    if should_downgrade and current_grade in ("S", "A"):
        # A 级信号降为 B 级
        new_grade = "B"
    elif should_downgrade and current_grade == "B":
        # B 级信号标记为高危（但仍保留在信号列表中，供人工筛选）
        new_grade = "B"

    if final_status == SIGNAL_STATUS_HIGH_RISK and current_grade in ("A", "S"):
        new_grade = "B"

    return new_grade, final_status, extra_notes, should_downgrade


def validate_s_signal(row, pred_prob, quality_score, signal_status, risk_notes):
    """
    S级信号再过滤。

    只有满足以下条件才保留S级：
    - 世界杯小组赛前两轮或非世界杯普通赛事
    - 信号状态为正常
    - 质量评分 >= 8.5
    - 赔率隐含胜率与模型概率错位 < 12%
    - 主队无核心伤停
    - 无明显风险提示
    """
    reasons = []
    league = str(row.get("league", ""))
    wc_stage = classify_world_cup_stage(league)
    pred_prob = float(pred_prob)
    quality_score = float(quality_score)

    if wc_stage in ("group_3", "knockout"):
        reasons.append("世界杯第3轮/淘汰赛不允许保留S级")

    if signal_status != SIGNAL_STATUS_NORMAL:
        reasons.append(f"信号状态为{signal_status}")

    if quality_score < S_RECHECK_MIN_QUALITY_SCORE:
        reasons.append(f"质量评分{quality_score:.1f}低于{S_RECHECK_MIN_QUALITY_SCORE}")

    if float(row.get("home_key_out", 0)) > 0:
        reasons.append("主队存在核心伤停")

    home_odds = float(row.get("final_home_odds", 0))
    if home_odds > 1.0:
        implied_prob = calc_implied_win_prob(home_odds)
        gap = abs(implied_prob - pred_prob)
        if gap >= S_RECHECK_MAX_ODDS_MODEL_GAP:
            reasons.append(f"赔率隐含胜率与模型概率错位{gap:.0%}")

    if risk_notes and risk_notes != "无明显风险":
        reasons.append("存在风险提示")

    if reasons:
        return False, "S级复核未通过：" + "；".join(reasons)
    return True, "S级复核通过"


def world_cup_stage_filter(row):
    """世界杯专属赛制提示：第3轮和淘汰赛保留，但标记人工复核。"""
    league = str(row.get("league", ""))
    if "世界杯" not in league:
        return True, "非世界杯赛事"

    high_risk_keywords = ["第3轮", "16强", "8强", "四分之一", "半决赛", "决赛", "淘汰赛"]
    if any(keyword in league for keyword in high_risk_keywords):
        return True, "世界杯高风险阶段，保留但需人工复核战意/轮换"
    return True, "世界杯小组前两轮通过"


# ============================================================
# 世界杯阶段分类与淘汰赛专用逻辑
# ============================================================

KNOCKOUT_KEYWORDS = ["16强", "8强", "四分之一", "半决赛", "决赛", "淘汰赛", "三四名"]
GROUP_3_KEYWORD = "第3轮"
GROUP_1_2_KEYWORDS = ["第1轮", "第2轮"]


def classify_world_cup_stage(league_name):
    """
    返回世界杯阶段类别：
    'group_12'  : 小组赛前两轮（走模型预测）
    'group_3'   : 小组赛第3轮（有战意因素，概率限制）
    'knockout'  : 淘汰赛（16强及以后，使用Elo+状态分合成，不给S级）
    None        : 非世界杯
    """
    name = str(league_name)
    if "世界杯" not in name:
        return None
    if any(kw in name for kw in KNOCKOUT_KEYWORDS):
        return "knockout"
    if GROUP_3_KEYWORD in name:
        return "group_3"
    return "group_12"


def is_world_cup_knockout(league_name):
    return classify_world_cup_stage(league_name) == "knockout"


def is_world_cup_group_3(league_name):
    return classify_world_cup_stage(league_name) == "group_3"


def calc_elo_win_prob(home_elo, away_elo, home_advantage=80):
    """
    基于 Elo 评分计算主胜概率。
    home_advantage=80 表示主场优势约 80 Elo 分（世界杯中立场地可设为0）。
    """
    h = float(home_elo) if home_elo and float(home_elo) > 1000 else 1500
    a = float(away_elo) if away_elo and float(away_elo) > 1000 else 1500
    diff = (h - a) + home_advantage
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def extract_group_stage_teams_and_form(all_matches_df):
    """
    遍历输入中所有小组赛场次，基于模型预测概率和赔率推断各队"状态分"。
    逻辑：
    - 同一支球队每出现在一场小组赛，就根据 pred_prob 或赔率获得状态加分
    - 状态分用于在淘汰赛估计其真实实力排名

    返回：{team_name: {"form_score": float, "elo": float, "matches": int}}
    """
    team_stats = {}

    if all_matches_df is None or all_matches_df.empty:
        return team_stats

    for _, row in all_matches_df.iterrows():
        league = str(row.get("league", ""))
        if "世界杯" not in league:
            continue
        stage = classify_world_cup_stage(league)
        if stage not in ("group_12", "group_3"):
            continue

        for team_key, odds_key, other_odds_key in [
            ("home_team", "final_home_odds", "final_away_odds"),
            ("away_team", "final_away_odds", "final_home_odds"),
        ]:
            team = str(row.get(team_key, ""))
            if not team or team.startswith("M") and team.upper() == team:
                continue
            try:
                odds = float(row.get(odds_key, 0))
                other_odds = float(row.get(other_odds_key, 0))
            except (ValueError, TypeError):
                odds = 0
                other_odds = 0
            if odds <= 0:
                continue
            # 用赔率隐含胜率作为状态分（低赔率 = 强队 = 高分）
            implied = 1.0 / odds
            other_implied = 1.0 / other_odds if other_odds > 0 else 0.3
            # 归一化得分
            score = implied / (implied + other_implied + 0.01)
            if team not in team_stats:
                team_stats[team] = {"form_score": 0.0, "matches": 0,
                                      "elo": float(row.get("home_elo", 1500))
                                      if team_key == "home_team"
                                      else float(row.get("away_elo", 1500))}
            team_stats[team]["form_score"] += score
            team_stats[team]["matches"] += 1

    # 归一化：按出场次数取平均，映射到 0~1 的 form_factor
    for team, stats in team_stats.items():
        if stats["matches"] > 0:
            stats["form_factor"] = stats["form_score"] / stats["matches"]
        else:
            stats["form_factor"] = 0.5

    return team_stats


def knockout_synthetic_prediction(row, team_form_map):
    """
    淘汰赛专用预测：不依赖模型输出（模型对虚拟对阵没学到东西），
    采用 Elo + 赔率隐含胜率 + 小组赛状态分的合成估计。

    返回：(pred_prob, source_method, reason)
    """
    home_team = str(row.get("home_team", ""))
    away_team = str(row.get("away_team", ""))
    home_elo = float(row.get("home_elo", 1500)) if row.get("home_elo") else 1500
    away_elo = float(row.get("away_elo", 1500)) if row.get("away_elo") else 1500
    home_odds = float(row.get("final_home_odds", 0))
    away_odds = float(row.get("final_away_odds", 0))
    draw_odds = float(row.get("final_draw_odds", 0))

    # === 1. Elo 胜率（中性场地，主场优势减半）===
    elo_prob = calc_elo_win_prob(home_elo, away_elo, home_advantage=40)

    # === 2. 赔率隐含胜率 ===
    if home_odds > 0 and away_odds > 0:
        h_implied = 1.0 / home_odds
        a_implied = 1.0 / away_odds
        total_implied = h_implied + a_implied
        odds_prob = h_implied / total_implied if total_implied > 0 else 0.5
    else:
        odds_prob = 0.5

    # === 3. 小组赛状态分加成 ===
    form_factor = 0.5
    h_info = team_form_map.get(home_team, {})
    a_info = team_form_map.get(away_team, {})
    if h_info and a_info and "form_factor" in h_info and "form_factor" in a_info:
        h_form = h_info["form_factor"]
        a_form = a_info["form_factor"]
        form_sum = h_form + a_form
        if form_sum > 0:
            form_factor = h_form / form_sum

    # === 4. 加权合成 ===
    # 淘汰赛更相信赔率（因为菠菜公司做了详细分析），同时参考Elo
    # form_factor 作为微调项
    base_prob = 0.45 * elo_prob + 0.55 * odds_prob
    # form_factor 在 0.3~0.7 之间做±10%的微调
    form_adjust = (form_factor - 0.5) * 0.20  # ±10%范围
    synthetic_prob = max(0.05, min(0.95, base_prob + form_adjust))

    # 淘汰赛给个温和的保守估计，避免极端自信
    # 把概率向 0.5 收缩 10%（回归均值）
    synthetic_prob = synthetic_prob * 0.9 + 0.5 * 0.1

    return round(synthetic_prob, 4), "knockout_synthetic", \
        f"淘汰赛合成预测（Elo{int(home_elo)}vs{int(away_elo)}，赔率{home_odds}vs{away_odds}）"


def group3_probability_cap(pred_prob):
    """小组赛第3轮：对模型输出概率做上限约束，最高不超过 0.80（避免战意因素导致冷门）"""
    p = float(pred_prob)
    if p > 0.80:
        return 0.80, True, "小组赛第3轮，概率上限约束至0.80（战意因素）"
    return p, False, ""


# ============================================================
# 二串一组合
# ============================================================


def create_double_combo(signals_df):
    """生成 S+S / S+A / S+B 二串一组合（仅允许一个 B 级，控制风险）。"""
    combo_list = []
    records = signals_df.to_dict("records")

    # 二串一只使用“正常”信号，避免把风险/高风险场次串关放大波动。
    s_pool = [s for s in records if s["单子等级"] == "S" and s.get("信号状态") == SIGNAL_STATUS_NORMAL]
    a_pool = [s for s in records if s["单子等级"] == "A" and s.get("信号状态") == SIGNAL_STATUS_NORMAL]
    b_pool = [s for s in records if s["单子等级"] == "B" and s.get("信号状态") == SIGNAL_STATUS_NORMAL]

    # 1. S+S 顶级组合
    if DYNAMIC_ALLOW_S_COMBO:
        for i in range(len(s_pool)):
            for j in range(i + 1, len(s_pool)):
                total_odds = round(float(s_pool[i]["赔率"]) * float(s_pool[j]["赔率"]), 2)
                if 1.60 <= total_odds <= 2.20:
                    combo_list.append({
                        "组合类型": "S+S 顶级二串一",
                        "场次1": f"{s_pool[i]['对阵']} | S级 | 赔率{s_pool[i]['赔率']}",
                        "场次2": f"{s_pool[j]['对阵']} | S级 | 赔率{s_pool[j]['赔率']}",
                        "组合总赔率": total_odds,
                    })

    # 2. S+A 稳健组合
    if not combo_list:
        for s in s_pool:
            for a in a_pool:
                total_odds = round(float(s["赔率"]) * float(a["赔率"]), 2)
                combo_list.append({
                    "组合类型": "S+A 稳健二串一",
                    "场次1": f"{s['对阵']} | S级 | 赔率{s['赔率']}",
                    "场次2": f"{a['对阵']} | A级 | 赔率{a['赔率']}",
                    "组合总赔率": total_odds,
                })

    # 3. S+B 进取组合（仅在没有 S/A 组合时考虑）
    if not combo_list and DYNAMIC_ALLOW_B_SIGNAL:
        for s in s_pool:
            for b in b_pool:
                total_odds = round(float(s["赔率"]) * float(b["赔率"]), 2)
                combo_list.append({
                    "组合类型": "S+B 进取二串一（含B级，风险较高）",
                    "场次1": f"{s['对阵']} | S级 | 赔率{s['赔率']}",
                    "场次2": f"{b['对阵']} | B级 | 赔率{b['赔率']}",
                    "组合总赔率": total_odds,
                })

    return combo_list[:MAX_DAILY_COMBO]


def batch_predict_and_filter(matches_df, model):
    """
    主流程：盘口风控 → 按世界杯阶段路由预测方法 → S/A/B 信号筛选

    预测方法路由：
    - 小组赛第1-2轮：模型预测（原逻辑）
    - 小组赛第3轮：模型预测 + 概率上限约束(0.80)
    - 淘汰赛（16强+）：Elo + 赔率 + 小组赛状态分合成，不给S级
    """
    df = normalize_input_columns(matches_df)

    # === 新增：统一风控打标（基于 risk_utils）===
    df = add_risk_column(df)

    # === 先计算小组赛各队的状态分（用于淘汰赛合成预测）===
    team_form_map = extract_group_stage_teams_and_form(df)

    review_rows = []
    risk_pass_indices = []
    for idx, row in df.iterrows():
        risk_passed, risk_reason = odds_risk_filter(row)
        stage_passed, stage_reason = world_cup_stage_filter(row)
        injury_remark = build_injury_remark(row)
        if risk_passed and stage_passed:
            risk_pass_indices.append(idx)
        else:
            reason = risk_reason if not risk_passed else stage_reason
            review_rows.append({
                "赛事日期": row["date"].strftime("%Y-%m-%d"),
                "联赛": row["league"],
                "对阵": f"{row['home_team']} vs {row['away_team']}",
                "预测概率": "",
                "主胜概率": "",
                "平局概率估算": "",
                "客胜概率估算": "",
                "主胜终赔": float(row["final_home_odds"]),
                "信号等级": "",
                "是否通过": False,
                "伤停备注": injury_remark,
                "原因": reason,
            })

    df_valid = df.loc[risk_pass_indices].copy().reset_index(drop=True)
    if df_valid.empty:
        return [], pd.DataFrame(review_rows), []

    # === 拆分：淘汰赛 vs 非淘汰赛 ===
    wc_stage_series = df_valid["league"].apply(classify_world_cup_stage)
    knockout_mask = (wc_stage_series == "knockout")
    group3_mask = (wc_stage_series == "group_3")
    group12_mask = (wc_stage_series == "group_12") | (wc_stage_series.isna())

    df_knockout = df_valid[knockout_mask].copy()
    df_others = df_valid[~knockout_mask].copy()

    # --- 非淘汰赛（小组赛 + 非世界杯）：走模型预测 ---
    if not df_others.empty:
        X = df_others[FEATURE_COLS]
        df_others["pred_prob"] = model.predict_proba(X)[:, 1]
        df_others["pred_source"] = "model"

        # 小组赛第3轮：概率上限约束
        for g3_idx in df_others.index:
            league_name = str(df_others.loc[g3_idx, "league"])
            if classify_world_cup_stage(league_name) == "group_3":
                original_prob = float(df_others.loc[g3_idx, "pred_prob"])
                capped, was_capped, cap_reason = group3_probability_cap(original_prob)
                df_others.loc[g3_idx, "pred_prob"] = capped
                if was_capped:
                    df_others.loc[g3_idx, "pred_source"] = "model_group3_capped"

    # --- 淘汰赛：Elo + 赔率 + 状态分合成预测 ---
    if not df_knockout.empty:
        synthetic_results = df_knockout.apply(
            lambda r: pd.Series(knockout_synthetic_prediction(r, team_form_map)[:2]),
            axis=1,
        )
        df_knockout["pred_prob"] = synthetic_results[0].values
        df_knockout["pred_source"] = synthetic_results[1].values

    # --- 合并回 df_valid ---
    if not df_others.empty and not df_knockout.empty:
        df_valid = pd.concat([df_others, df_knockout]).sort_index().reset_index(drop=True)
    elif not df_others.empty:
        df_valid = df_others.reset_index(drop=True)
    else:
        df_valid = df_knockout.reset_index(drop=True)

    # --- 三项概率估算 ---
    three_way_probs = df_valid.apply(
        lambda row: pd.Series(
            estimate_three_way_probs(
                row["pred_prob"],
                row["final_draw_odds"],
                row["final_away_odds"],
                row["league"],
            ),
            index=["prob_home", "prob_draw_est", "prob_away_est"],
        ),
        axis=1,
    )
    df_valid = pd.concat([df_valid.reset_index(drop=True), three_way_probs.reset_index(drop=True)], axis=1)

    today_str = datetime.now().strftime("%Y-%m-%d")
    signals = []
    for _, row in df_valid.iterrows():
        raw_prob = float(row["pred_prob"])

        # === 任务2：伤停量化 —— 核心球员缺席直接影响主胜概率 ===
        injury_adjusted_prob, injury_delta, injury_desc = adjust_prob_for_injuries(raw_prob, row)

        # === 回测优化：校准模型过度自信区间 ===
        pred_prob_val = calibrate_predicted_probability(injury_adjusted_prob)
        calibrated_for_grading = (pred_prob_val != injury_adjusted_prob)
        grade, passed, reason = grade_signal(
            pred_prob_val, row["league"], row.get("final_home_odds")
        )
        if injury_desc:
            reason = reason + f"（{injury_desc}）"
        if calibrated_for_grading:
            reason = reason + f"（概率校准：{injury_adjusted_prob:.2%}→{pred_prob_val:.2%}）"
        injury_remark = build_injury_remark(row)

        quality_score = calc_quality_score(row, raw_prob)
        signal_status = determine_signal_status(row, pred_prob_val, quality_score)
        risk_notes = build_risk_notes(row, pred_prob_val)

        # === 方向4：世界杯专属赔率风控后处理 ===
        post_grade = grade
        post_status = signal_status
        post_extra = []
        if "世界杯" in str(row["league"]):
            pg, ps, pextra, _ = compute_signal_post_risk_adjustment(
                row, pred_prob_val, grade, signal_status, None
            )
            post_grade = pg
            post_status = ps
            post_extra = pextra

        # 整合风险提示
        final_risk_notes_parts = []
        if risk_notes and risk_notes != "无明显风险":
            final_risk_notes_parts.append(risk_notes)
        if post_extra:
            final_risk_notes_parts.extend(post_extra)
        if is_world_cup_knockout(row["league"]):
            final_risk_notes_parts.append("淘汰赛：90分钟内可能平局/加时，信号为保守合成预测")
        final_risk_notes = "；".join(final_risk_notes_parts) if final_risk_notes_parts else "无明显风险"

        # 更新显示等级（如风控后被降级）
        final_grade = post_grade if post_grade else grade
        final_status = post_status
        if final_grade != grade and grade in ("A", "S"):
            reason = reason + f"（风控降级：{grade}→{final_grade}）"

        # === S级再过滤：不满足硬门槛时自动降为A级 ===
        s_recheck_result = ""
        if passed and final_grade == "S":
            s_ok, s_recheck_result = validate_s_signal(
                row, pred_prob_val, quality_score, final_status, final_risk_notes
            )
            if not s_ok:
                final_grade = "A"
                final_status = SIGNAL_STATUS_RISK if final_status == SIGNAL_STATUS_NORMAL else final_status
                final_risk_notes = (
                    final_risk_notes + "；" + s_recheck_result
                    if final_risk_notes and final_risk_notes != "无明显风险"
                    else s_recheck_result
                )
                reason = reason + "（S级复核降级：S→A）"
            else:
                s_recheck_result = "S级复核通过"

        review_rows.append({
            "赛事日期": row["date"].strftime("%Y-%m-%d"),
            "联赛": row["league"],
            "对阵": f"{row['home_team']} vs {row['away_team']}",
            "预测概率": round(pred_prob_val, 4),
            "主胜概率": round(float(row["prob_home"]), 4),
            "平局概率估算": round(float(row["prob_draw_est"]), 4),
            "客胜概率估算": round(float(row["prob_away_est"]), 4),
            "主胜终赔": float(row["final_home_odds"]),
            "信号等级": final_grade if final_grade else "",
            "信号状态": final_status if passed else "",
            "质量评分": quality_score if passed else "",
            "风险提示": final_risk_notes if passed else "",
            "S级复核": s_recheck_result if passed else "",
            "是否通过": passed,
            "伤停备注": injury_remark,
            "原因": reason,
        })

        if not passed:
            continue

        signal = {
            "日期": today_str,
            "赛事日期": row["date"].strftime("%Y-%m-%d"),
            "单子等级": final_grade,
            "联赛": row["league"],
            "对阵": f"{row['home_team']} vs {row['away_team']}",
            "预测概率": round(pred_prob_val, 4),
            "主胜概率": round(float(row["prob_home"]), 4),
            "平局概率估算": round(float(row["prob_draw_est"]), 4),
            "客胜概率估算": round(float(row["prob_away_est"]), 4),
            "所选方向": "主胜",
            "赔率": float(row["final_home_odds"]),
            "串关类型": "单关",
            "组合赔率": "",
            "赛后结果": "待结算",
            "信号状态": final_status,
            "质量评分": quality_score,
            "风险提示": final_risk_notes,
            "S级复核": s_recheck_result,
            "备注": f"{final_status}信号；{injury_remark}",
        }
        for col in FEATURE_SNAPSHOT_COLS:
            signal[col] = row[col]
        signals.append(signal)
        write_log(signal)

    combos = create_double_combo(pd.DataFrame(signals)) if signals else []
    return signals, pd.DataFrame(review_rows), combos


def load_input_or_example(input_path):
    """读取真实输入；没有 today_matches.csv 时使用内置示例。"""
    if os.path.exists(input_path):
        return pd.read_csv(input_path, encoding="utf-8-sig")

    print(f"未找到 {input_path}，使用内置示例数据测试。")
    return pd.DataFrame({
        "date": [datetime(2026, 6, 11)],
        "league": ["英超"],
        "home_team": ["曼联"],
        "away_team": ["阿森纳"],
        "init_home_odds": [2.05],
        "init_draw_odds": [3.35],
        "init_away_odds": [3.70],
        "final_home_odds": [1.95],
        "final_draw_odds": [3.40],
        "final_away_odds": [3.80],
        "home_recent_5p": [2.2],
        "home_recent_5gs": [1.8],
        "home_recent_5gc": [0.6],
        "away_recent_5p": [1.0],
        "away_recent_5gs": [0.8],
        "away_recent_5gc": [1.6],
        "h2h_home_win_rate": [0.6],
        "home_elo": [1560],
        "away_elo": [1500],
    })


def save_outputs(signals, combos, review_df=None):
    """保存当日单关信号、二串一组合和全量预测明细。"""
    os.makedirs(os.path.dirname(SIGNAL_OUTPUT_PATH), exist_ok=True)
    pd.DataFrame(signals, columns=LOG_HEADER).to_csv(SIGNAL_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(combos, columns=["组合类型", "场次1", "场次2", "组合总赔率"]).to_csv(
        COMBO_OUTPUT_PATH, index=False, encoding="utf-8-sig"
    )
    if review_df is not None:
        review_df.to_csv(REVIEW_OUTPUT_PATH, index=False, encoding="utf-8-sig")


def parse_args():
    parser = argparse.ArgumentParser(description="当日主胜信号分级、盘口异动风控与二串一组合")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="当日比赛 CSV 路径")
    return parser.parse_args()


def filter_signals(input_csv=DEFAULT_INPUT_PATH):
    """
    兼容外部调用的信号筛选入口。

    用法：
    from daily_signal_filter import filter_signals
    signals, review_df, combos = filter_signals()
    """
    init_log()
    print(update_dynamic_threshold_policy())

    if not check_lose_streak():
        print("⚠️  历史连续黑单达到阈值，今日暂停发单，规避风险")
        auto_diagnose_lose()
        save_outputs([], [], pd.DataFrame())
        return [], pd.DataFrame(), []

    model = joblib.load(MODEL_PATH)
    matches_df = load_input_or_example(input_csv)
    signals, review_df, combos = batch_predict_and_filter(matches_df, model)
    save_outputs(signals, combos, review_df)
    return signals, review_df, combos


def generate_ai_summary(signals, combos, review_df, total_matches):
    """生成 AI 风格的总结文字，便于快速把握今日推荐。"""
    lines = []
    lines.append("=" * 60)
    lines.append("🤖 【今日 AI 信号总结】")

    # 概览
    grade_counts = {}
    status_counts = {}
    for s in signals:
        g = s.get("单子等级", "")
        st = s.get("信号状态", "")
        grade_counts[g] = grade_counts.get(g, 0) + 1
        status_counts[st] = status_counts.get(st, 0) + 1

    lines.append(f"总场次 {total_matches} 场，筛选出 {len(signals)} 场可用信号")
    grade_text = "、".join([f"{k}级{v}场" for k, v in sorted(grade_counts.items())])
    if grade_text:
        lines.append(f"等级分布：{grade_text}")

    # 高风险信号提醒
    high_risk = [s for s in signals if s.get("信号状态") == SIGNAL_STATUS_HIGH_RISK]
    risk = [s for s in signals if s.get("信号状态") == SIGNAL_STATUS_RISK]
    if high_risk:
        names = "、".join([s["对阵"] for s in high_risk])
        lines.append(f"⚠️  高风险提醒：{names}（建议人工复核或降低投入）")
    elif risk:
        names = "、".join([s["对阵"] for s in risk])
        lines.append(f"⚠️  风险提示：{names}（存在伤停或赔率异动）")

    # 质量最高的场次
    if signals:
        best = max(signals, key=lambda s: float(s.get("质量评分", 0)))
        lines.append(f"💎 质量最优场次：{best['对阵']}（评分{best['质量评分']}/10，"
                     f"{best['单子等级']}级，概率{float(best['预测概率']):.2%}）")

    # 二串一建议
    if combos:
        c = combos[0]
        lines.append(f"🎯 推荐组合：{c['组合类型']}（总赔率{c['组合总赔率']}）")

    # 无信号时的提示
    if not signals:
        lines.append("ℹ️  今日无合适信号，建议观望或降低操作频次")

    lines.append("=" * 60)
    return "\n".join(lines)


def main():
    args = parse_args()
    init_log()
    print(update_dynamic_threshold_policy())

    if not check_lose_streak():
        print("⚠️  历史连续黑单达到阈值，今日暂停发单，规避风险")
        auto_diagnose_lose()
        trigger_incremental_learning()
        save_outputs([], [], pd.DataFrame())
        return

    model = joblib.load(MODEL_PATH)
    matches_df = load_input_or_example(args.input)
    signals, review_df, combos = batch_predict_and_filter(matches_df, model)
    save_outputs(signals, combos, review_df)

    print("=" * 60)
    print("【当日信号筛选结果】")
    print(f"输入场次：{len(matches_df)}")
    print(f"可用信号：{len(signals)} 场（含 S/A/B 级）")

    if signals:
        print("\n【今日单场信号详情】")
        for s in signals:
            status_icon = {
                SIGNAL_STATUS_NORMAL: "🟢",
                SIGNAL_STATUS_RISK: "🟡",
                SIGNAL_STATUS_HIGH_RISK: "🔴",
            }.get(s.get("信号状态"), "⚪")
            print(f"{status_icon} [{s['单子等级']}级] {s['对阵']} "
                  f"| 概率:{float(s['预测概率']):.2%} | 赔率:{s['赔率']} "
                  f"| 状态:{s['信号状态']} | 质量:{s['质量评分']}/10")
            if s.get("风险提示") and s["风险提示"] != "无明显风险":
                print(f"   ⚠️  {s['风险提示']}")
    else:
        print("\n今日无符合条件的信号")

    if combos:
        print("\n" + "=" * 60)
        print("【今日推荐二串一组合】")
        for idx, combo in enumerate(combos, 1):
            print(f"{idx}. {combo['组合类型']} | 总赔率:{combo['组合总赔率']}")
            print(f"   {combo['场次1']}")
            print(f"   {combo['场次2']}")
    else:
        print("\n【暂无可用二串一组合】")

    # AI 总结
    print()
    print(generate_ai_summary(signals, combos, review_df, len(matches_df)))

    print("\n筛选明细：")
    print(review_df.to_string(index=False))
    print(f"\n日志文件：{LOG_PATH}")
    print(f"当日单关信号文件：{SIGNAL_OUTPUT_PATH}")
    print(f"当日二串一组合文件：{COMBO_OUTPUT_PATH}")
    print(f"预测审查文件：{REVIEW_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
