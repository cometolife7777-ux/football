"""
generate_double_combos.py —— 多串组合生成（含三串一）

升级自 daily_signal_filter.py 中的 create_double_combo()，
支持生成二串一、三串一、多串一并统一管理。

组合规则：
- 只用信号状态=正常 的场次
- 动态阈值禁用时，对应等级自动排除
- 赔率区间：二串一 1.60~2.20 / 三串一 1.80~3.50
- 淘汰赛和小组赛第3轮不参与串关
- 同等级内按质量评分从高到低排列

用法：
python generate_double_combos.py
"""

import os
from datetime import datetime

import pandas as pd

from daily_signal_filter import (
    SIGNAL_STATUS_NORMAL, SIGNAL_STATUS_RISK,
    classify_world_cup_stage,
)

# 输出路径
OUTPUT_DIR = "outputs/signals"
DOUBLE_COMBO_OUTPUT = f"{OUTPUT_DIR}/today_double_combos.csv"
TRIPLE_COMBO_OUTPUT = f"{OUTPUT_DIR}/today_triple_combos.csv"
ALL_COMBO_OUTPUT = f"{OUTPUT_DIR}/today_all_combos.csv"


def _normalize_columns(df):
    """
    将 today_signals.csv 的中文列名映射为代码内部使用的英文列名。
    """
    col_map = {
        "日期": "date",
        "赛事日期": "event_date",
        "单子等级": "signal_level",
        "联赛": "league",
        "对阵": "match",
        "预测概率": "pred_prob",
        "主胜概率": "home_win_prob",
        "信号状态": "signal_status",
        "质量评分": "quality_score",
        "风险提示": "risk_prompt",
        "S级复核": "s_recheck",
        "备注": "notes",
        "赔率": "home_odds",
        "初赔主胜": "init_home_odds",
        "终赔主胜": "final_home_odds",
        "终赔平局": "final_draw_odds",
        "终赔客胜": "final_away_odds",
    }
    rename_cols = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename_cols)

    # 解析"队伍A vs 队伍B" → home_team / away_team
    if "match" in df.columns and "home_team" not in df.columns:
        teams = df["match"].str.split(" vs ", expand=True)
        df["home_team"] = teams[0].str.strip() if 0 in teams.columns else ""
        df["away_team"] = teams[1].str.strip() if 1 in teams.columns else ""

    # 补充 wc_stage（从 league 字段计算）
    if "wc_stage" not in df.columns and "league" in df.columns:
        df["wc_stage"] = df["league"].apply(lambda x: classify_world_cup_stage(str(x)))

    return df


def build_multi_combo(signals_df, max_combo_size=3, min_size=2):
    """
    从有效信号中生成所有满足条件的多串组合。

    参数：
    signals_df: 过滤后的信号 DataFrame
    max_combo_size: 最大串关数（默认3，即三串一）
    min_size: 最小串关数（默认2，即二串一）

    返回：(combo_df, combo_type)
    """
    if signals_df.empty:
        return pd.DataFrame(), []

    # 只取正常状态 + 非淘汰赛 + 非第3轮
    valid = signals_df[
        (signals_df["signal_status"] == SIGNAL_STATUS_NORMAL)
        & (~signals_df["wc_stage"].isin(["knockout", "group_3"]))
    ].copy()

    if len(valid) < min_size:
        return pd.DataFrame(), []

    # 按等级 + 质量评分排序
    grade_order = {"S": 0, "A": 1, "B": 2}
    valid["_grade_order"] = valid["signal_level"].map(grade_order).fillna(9)
    valid = valid.sort_values(["_grade_order", "quality_score"], ascending=[True, False])

    combos = []

    # 分层生成组合
    for combo_size in range(min_size, max_combo_size + 1):
        if len(valid) < combo_size:
            break

        for sel in _combination_generator(valid, combo_size):
            combo = _evaluate_combo(sel)
            if combo is not None:
                combos.append(combo)

    if not combos:
        return pd.DataFrame(), []

    # 构建 DataFrame
    records = []
    for c in combos:
        record = {
            "combo_mark": c["mark"],
            "match_count": c["size"],
            "total_odds": round(c["total_odds"], 2),
            "grades": c["grades"],
            "avg_quality": round(c["avg_quality"], 1),
            "min_quality": round(c["min_quality"], 1),
            "max_risk_pct": round(c["max_risk_pct"], 1),
            "risk_notes": c["risk_notes"],
            "recommendation": c["recommendation"],
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        for i, m in enumerate(c["matches"]):
            record[f"match{i+1}_date"] = m["date"]
            record[f"match{i+1}"] = f"{m['home_team']} vs {m['away_team']}"
            record[f"match{i+1}_grade"] = m["signal_level"]
            record[f"match{i+1}_prob"] = f"{m['home_win_prob']:.1%}"
            record[f"match{i+1}_odds"] = m.get("home_odds", m.get("final_home_odds", "N/A"))
            record[f"match{i+1}_status"] = m.get("signal_status", SIGNAL_STATUS_NORMAL)
        records.append(record)

    df = pd.DataFrame(records)
    df = df.sort_values(["match_count", "total_odds"], ascending=[False, True])
    return df, ["二串一", "三串一"] if max_combo_size >= 3 else ["二串一"]


def _combination_generator(df, size):
    """生成所有 size 元组合。"""
    indices = df.index.tolist()
    n = len(indices)
    if n < size:
        return
    for combo_indices in _nCr(indices, size):
        subset = df.loc[list(combo_indices)]
        yield [row.to_dict() for _, row in subset.iterrows()]


def _nCr(elements, r):
    """生成所有 r 元素组合。"""
    n = len(elements)
    if r > n:
        return
    if r == n:
        yield tuple(elements)
        return
    combo = []
    def backtrack(start):
        if len(combo) == r:
            yield tuple(combo)
            return
        for i in range(start, n):
            combo.append(elements[i])
            yield from backtrack(i + 1)
            combo.pop()
    yield from backtrack(0)


def _evaluate_combo(matches):
    """
    评估一个组合是否合格，返回组合信息或 None。
    """
    size = len(matches)
    grades = [m["signal_level"] for m in matches]

    # 赔率计算
    total_odds = 1.0
    for m in matches:
        odds_str = m.get("home_odds") or m.get("final_home_odds") or m.get("init_home_odds")
        try:
            odds = float(odds_str)
        except (TypeError, ValueError):
            odds = 2.20
        total_odds *= odds

    # 质量评分
    quality_scores = [float(m.get("quality_score", 5.0)) for m in matches]
    avg_quality = sum(quality_scores) / len(quality_scores)
    min_quality = min(quality_scores)

    # 风险检查
    risk_notes = []
    max_risk_pct = 0.0
    for m in matches:
        risk = str(m.get("risk_prompt", ""))
        if risk and risk not in ["nan", "正常"]:
            risk_notes.append(risk[:40])
        status = str(m.get("signal_status", SIGNAL_STATUS_NORMAL))
        if status == SIGNAL_STATUS_RISK:
            max_risk_pct = max(max_risk_pct, 0.5)
        elif status == "高风险":
            return None  # 高风险直接排除

    # 赔率区间过滤
    if size == 2:
        if total_odds < 1.60 or total_odds > 2.20:
            return None
    elif size == 3:
        if total_odds < 1.80 or total_odds > 3.50:
            return None
    elif size >= 4:
        if total_odds < 2.50 or total_odds > 5.00:
            return None

    # === 接入 risk_utils：组合风控（同赛事扎堆、高低赔搭配）===
    from risk_utils import combo_risk_filter as _combo_risk
    combo_passed, combo_hint = _combo_risk(matches)
    if not combo_passed:
        risk_notes.append(combo_hint)
        # 结构单一的组合直接排除；同赛事扎堆也直接拒绝
        return None

    # 组合标签
    grade_str = "+".join(grades)
    mark = f"串关{grade_str} {total_odds:.2f}"

    # 推荐强度
    if all(g == "S" for g in grades) and avg_quality >= 9.0:
        recommendation = "⭐⭐⭐ 强烈推荐"
    elif "S" in grades and avg_quality >= 8.5:
        recommendation = "⭐⭐ 推荐"
    elif "A" in grades and avg_quality >= 7.5:
        recommendation = "⭐ 可参考"
    else:
        recommendation = "观察"

    return {
        "mark": mark,
        "size": size,
        "total_odds": total_odds,
        "grades": grade_str,
        "avg_quality": avg_quality,
        "min_quality": min_quality,
        "max_risk_pct": max_risk_pct,
        "risk_notes": "；".join(risk_notes[:3]),
        "recommendation": recommendation,
        "matches": matches,
    }


def main():
    signals_path = f"{OUTPUT_DIR}/today_signals.csv"
    if not os.path.exists(signals_path):
        print(f"❌ 未找到信号文件：{signals_path}")
        print("请先运行：python daily_signal_filter.py")
        return

    df = pd.read_csv(signals_path, encoding="utf-8-sig")
    print(f"📂 读取信号 {len(df)} 场")

    # 列名标准化（中文→英文）
    df = _normalize_columns(df)

    # 生成多串组合
    combo_df, combo_types = build_multi_combo(df, max_combo_size=3, min_size=2)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if combo_df.empty:
        print("\n⚠️ 今日无可用串关组合（正常/正常场次不足）")
        return

    # 保存
    if len(combo_df) > 0:
        combo_df.to_csv(TRIPLE_COMBO_OUTPUT, index=False, encoding="utf-8-sig")
        print(f"\n✅ 三串一/多串一组合已保存：{TRIPLE_COMBO_OUTPUT}")

    # 也保存一份包含二串一的完整版
    double_path = DOUBLE_COMBO_OUTPUT
    if os.path.exists(double_path):
        double_df = pd.read_csv(double_path, encoding="utf-8-sig")
        all_df = pd.concat([double_df, combo_df], ignore_index=True)
        all_df.to_csv(ALL_COMBO_OUTPUT, index=False, encoding="utf-8-sig")
        print(f"✅ 全部串关组合已保存：{ALL_COMBO_OUTPUT}")

    # 打印推荐
    print(f"\n{'='*60}")
    print("🎯 今日串关推荐")
    print(f"{'='*60}")
    for _, r in combo_df.iterrows():
        stars = ""
        if "⭐⭐⭐" in str(r.get("recommendation", "")):
            stars = "🔥🔥🔥"
        elif "⭐⭐" in str(r.get("recommendation", "")):
            stars = "🔥🔥"
        elif "⭐" in str(r.get("recommendation", "")):
            stars = "🔥"
        print(f"\n{stars} {r['combo_mark']}")
        print(f"   推荐强度：{r['recommendation']}")
        for i in range(1, r['match_count'] + 1):
            m_date = r.get(f"match{i}_date", "")
            m_match = r.get(f"match{i}", "")
            m_grade = r.get(f"match{i}_grade", "")
            m_prob = r.get(f"match{i}_prob", "")
            m_status = r.get(f"match{i}_status", "")
            print(f"   [{m_grade}] {m_match} | {m_prob} | {m_status}")


if __name__ == "__main__":
    main()
