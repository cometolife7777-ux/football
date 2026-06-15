"""
result_tracker.py — 赛果录入 & 战绩统计（用户提供的逻辑适配版）

适配现有系统：
- 从 outputs/signals/today_signals.csv 读信号（中文列名：日期/赛事日期/单子等级/联赛/对阵/所选方向/赔率...）
- 把 "对阵" 拆成主队 vs 客队
- 把 "所选方向" 作为预测方向（主胜/平局/客胜）
- 存入 outputs/stats/match_result.csv
- 生成 outputs/stats/daily_stats_report.md + 推送用文本

用法：
    # 录入单场赛果
    python result_tracker.py record --date 2026-06-12 --home 墨西哥 --away 南非 --result 主胜 --score 2-0

    # 批量从 result_input.csv 录入（列: date,home,away,result，可选 score/home_goals/away_goals）
    python result_tracker.py batch --file result_input.csv

    # 生成战绩报表
    python result_tracker.py report

    # 在代码中调用
    from result_tracker import record_result, generate_stats_text
    record_result("2026-06-12", "墨西哥", "南非", "主胜")
    text = generate_stats_text()
"""

import os
import sys
import argparse
import pandas as pd
from datetime import datetime

# ===================== 路径配置 =====================

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SIGNAL_FILE = os.path.join(PROJECT_ROOT, "outputs", "signals", "today_signals.csv")
HISTORY_SIGNAL_DIR = os.path.join(PROJECT_ROOT, "outputs", "signals")
RESULT_RECORD = os.path.join(PROJECT_ROOT, "outputs", "stats", "match_result.csv")
STATS_REPORT_MD = os.path.join(PROJECT_ROOT, "outputs", "stats", "daily_stats_report.md")
STATS_REPORT_TXT = os.path.join(PROJECT_ROOT, "outputs", "stats", "daily_stats_report.txt")

STATS_DIR = os.path.join(PROJECT_ROOT, "outputs", "stats")

# 中文列名 → 内部字段名映射
COLUMN_MAP = {
    "日期": "date",
    "赛事日期": "match_date",
    "单子等级": "signal_level",
    "联赛": "league",
    "对阵": "match",
    "预测概率": "pred_prob",
    "主胜概率": "home_prob",
    "平局概率估算": "draw_prob",
    "平局概率": "draw_prob",
    "客胜概率估算": "away_prob",
    "客胜概率": "away_prob",
    "所选方向": "predict_side",
    "首选方向": "predict_side",
    "赔率": "odds",
    "串关类型": "combo_type",
    "信号状态": "signal_status",
    "质量评分": "quality_score",
    "风险提示": "risk_prompt",
    "风险建议": "risk_prompt",
    "风险标签": "risk_tags",
}

VALID_SIDES = ["主胜", "平局", "客胜"]

# ===================== 工具函数 =====================


def _ensure_dir():
    os.makedirs(STATS_DIR, exist_ok=True)


def _parse_match(match_str):
    """把 '墨西哥 vs 南非' 拆成 (home, away)。"""
    if not isinstance(match_str, str):
        return "", ""
    for sep in [" vs ", " VS ", " vs. ", " - ", "——", "--"]:
        if sep in match_str:
            parts = match_str.split(sep)
            if len(parts) >= 2:
                return parts[0].strip(), parts[1].strip()
    # 兜底：只返回原始
    return match_str.strip(), ""


def _parse_score(score=None, home_goals=None, away_goals=None):
    """解析比分，返回 (home_goals, away_goals, actual_total_goals)。"""
    if home_goals is not None and away_goals is not None:
        try:
            hg = int(float(home_goals))
            ag = int(float(away_goals))
            return hg, ag, hg + ag
        except Exception:
            return "", "", ""

    if not score:
        return "", "", ""
    text = str(score).strip().replace("：", "-").replace(":", "-").replace("–", "-").replace("—", "-")
    if "-" not in text:
        return "", "", ""
    parts = [p.strip() for p in text.split("-", 1)]
    try:
        hg = int(float(parts[0]))
        ag = int(float(parts[1]))
        return hg, ag, hg + ag
    except Exception:
        return "", "", ""


def _normalize(df_raw):
    """把 today_signals.csv 的中文列名转成内部字段名，补全 home/away。"""
    if df_raw is None or df_raw.empty:
        return df_raw
    df = df_raw.copy()
    # 列名映射
    rename = {cn: en for cn, en in COLUMN_MAP.items() if cn in df.columns}
    df = df.rename(columns=rename)
    # 补全主/客队
    if "match" in df.columns and "home_team" not in df.columns:
        parsed = df["match"].apply(lambda m: pd.Series(_parse_match(m)))
        df["home_team"] = parsed[0]
        df["away_team"] = parsed[1]
    # 默认预测方向填充
    if "predict_side" not in df.columns:
        df["predict_side"] = "主胜"
    if "pred_prob" not in df.columns and "home_prob" in df.columns:
        df["pred_prob"] = df["home_prob"]
    for col in ["pred_prob", "home_prob", "draw_prob", "away_prob", "odds", "quality_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def _find_signal(df, match_date, home, away):
    """在信号表中找对应比赛。优先匹配 赛事日期+主客队，再尝试 日期。"""
    # 先标准化主队/客队
    def norm(s):
        return str(s).strip() if s else ""
    home_n, away_n = norm(home), norm(away)

    # 先尝试 match_date 列
    for date_col in ["match_date", "date"]:
        if date_col in df.columns:
            cond = (df[date_col].astype(str).str.strip() == match_date.strip())
            if "home_team" in df.columns and "away_team" in df.columns:
                cond2 = cond & (df["home_team"].astype(str).str.strip() == home_n) & (df["away_team"].astype(str).str.strip() == away_n)
                if cond2.any():
                    return df[cond2].iloc[0]
                # 允许主客倒置（万一写反了）
                cond3 = cond & (df["home_team"].astype(str).str.strip() == away_n) & (df["away_team"].astype(str).str.strip() == home_n)
                if cond3.any():
                    return df[cond3].iloc[0]
            # 用对阵字段尝试
            if "match" in df.columns:
                mask = cond & df["match"].apply(
                    lambda m: (home_n in str(m) and away_n in str(m))
                )
                if mask.any():
                    return df[mask].iloc[0]
    return None


def _load_or_init_result_df():
    """读已有战绩表，没有则返回空 DataFrame。"""
    cols = ["date", "league", "home_team", "away_team", "signal_level",
            "predict_side", "pred_prob", "odds", "quality_score", "signal_status",
            "actual_result", "home_goals", "away_goals", "actual_total_goals",
            "is_hit", "record_time"]
    if os.path.exists(RESULT_RECORD):
        df = pd.read_csv(RESULT_RECORD, encoding="utf-8-sig")
        # 确保列齐全
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        return df
    return pd.DataFrame(columns=cols)


def _save_result_df(df):
    _ensure_dir()
    df.to_csv(RESULT_RECORD, index=False, encoding="utf-8-sig")


# ===================== 核心功能 =====================


def record_result(match_date, home, away, actual_win_side, signal_file=None,
                  score=None, home_goals=None, away_goals=None):
    """
    录入单场赛果。

    参数:
        match_date       "2026-06-12"
        home             主队名（中文）
        away             客队名（中文）
        actual_win_side  "主胜" / "平局" / "客胜"
        signal_file      可选：指定信号文件路径，默认读 today_signals.csv
        score            可选：比分字符串，如 "2-0"
        home_goals       可选：主队进球
        away_goals       可选：客队进球

    返回: (success: bool, message: str, detail: dict)
    """
    if actual_win_side not in VALID_SIDES:
        return False, f"赛果必须是：{'/'.join(VALID_SIDES)}", None

    # 优先读取历史信号目录下的所有文件（日期在前）
    signal_path = signal_file or SIGNAL_FILE
    # 尝试读取指定文件；如果不存在则在 outputs/signals/*.csv 中找
    dfs = []
    if signal_path and os.path.exists(signal_path):
        dfs.append(pd.read_csv(signal_path, encoding="utf-8-sig"))
    # 同时扫描 history 目录，以防 today_signals.csv 被更新覆盖
    if os.path.isdir(HISTORY_SIGNAL_DIR):
        for fn in sorted(os.listdir(HISTORY_SIGNAL_DIR)):
            if fn.startswith("today_signals_") and fn.endswith(".csv"):
                fp = os.path.join(HISTORY_SIGNAL_DIR, fn)
                try:
                    dfs.append(pd.read_csv(fp, encoding="utf-8-sig"))
                except Exception:
                    pass

    if not dfs:
        return False, f"找不到任何信号文件（已尝试 {signal_path}）", None

    signal_df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
    signal_df = _normalize(signal_df)

    target = _find_signal(signal_df, match_date, home, away)
    if target is None:
        return False, f"未找到对应比赛：{match_date} {home} vs {away}", None

    pred_side = str(target.get("predict_side", "主胜")).strip()
    if pred_side not in VALID_SIDES:
        pred_side = "主胜"
    is_hit = 1 if pred_side == actual_win_side else 0
    hg, ag, total_goals = _parse_score(score=score, home_goals=home_goals, away_goals=away_goals)

    new_row = {
        "date": match_date.strip(),
        "league": str(target.get("league", "")),
        "home_team": home.strip(),
        "away_team": away.strip(),
        "signal_level": str(target.get("signal_level", "")),
        "predict_side": pred_side,
        "pred_prob": float(target.get("pred_prob", target.get("home_prob", 0))),
        "odds": float(target.get("odds", 0)) if pd.notna(target.get("odds")) else 0,
        "quality_score": float(target.get("quality_score", 0)) if pd.notna(target.get("quality_score")) else 0,
        "signal_status": str(target.get("signal_status", "")),
        "actual_result": actual_win_side,
        "home_goals": hg,
        "away_goals": ag,
        "actual_total_goals": total_goals,
        "is_hit": is_hit,
        "record_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    record_df = _load_or_init_result_df()

    # 去重：同一比赛再次录入则覆盖
    dup = (record_df["date"].astype(str).str.strip() == new_row["date"]) & \
          (record_df["home_team"].astype(str).str.strip() == new_row["home_team"]) & \
          (record_df["away_team"].astype(str).str.strip() == new_row["away_team"])
    if dup.any():
        record_df = record_df[~dup].reset_index(drop=True)

    record_df = pd.concat([record_df, pd.DataFrame([new_row])], ignore_index=True)
    _save_result_df(record_df)

    detail = new_row.copy()
    detail["outcome"] = "✅ 命中" if is_hit == 1 else "❌ 未命中"
    return True, "✅ 赛果录入成功", detail


def batch_record(input_file):
    """
    从 CSV 批量录入。列：date, home, away, result，可选 score/home_goals/away_goals

    result 列值：主胜/平局/客胜
    """
    if not os.path.exists(input_file):
        return f"❌ 批量文件不存在：{input_file}"
    df = pd.read_csv(input_file, encoding="utf-8-sig")
    required = {"date", "home", "away", "result"}
    if not required.issubset(set(df.columns)):
        return f"❌ 缺少列：需要 {required}，实际 {list(df.columns)}"

    total, ok, fail = len(df), 0, []
    for _, r in df.iterrows():
        s, msg, _ = record_result(
            str(r["date"]),
            str(r["home"]),
            str(r["away"]),
            str(r["result"]),
            score=r.get("score", None),
            home_goals=r.get("home_goals", None),
            away_goals=r.get("away_goals", None),
        )
        if s:
            ok += 1
        else:
            fail.append(f"{r['date']} {r['home']} vs {r['away']}: {msg}")
    return f"✅ 批量录入完成：{ok}/{total} 成功" + (f"\n失败：\n" + "\n".join(fail) if fail else "")


def generate_stats_df():
    """读战绩表，返回标准化后的 DataFrame（可能为空）。"""
    _ensure_dir()
    df = _load_or_init_result_df()
    if df.empty:
        return df
    # 类型校正
    df["is_hit"] = pd.to_numeric(df["is_hit"], errors="coerce").fillna(0).astype(int)
    df["pred_prob"] = pd.to_numeric(df["pred_prob"], errors="coerce").fillna(0)
    df["odds"] = pd.to_numeric(df["odds"], errors="coerce").fillna(0)
    for col in ["home_goals", "away_goals", "actual_total_goals"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _rate(sub_df):
    if sub_df is None or len(sub_df) == 0:
        return 0, 0.0
    return int(len(sub_df)), float(sub_df["is_hit"].mean())


def generate_stats_text():
    """
    生成纯文本战绩报表（推送用）。
    返回 (text: str, total: int, hit_rate: float)
    """
    df = generate_stats_df()
    if df.empty:
        return "📊 暂无已结算比赛。先录入几场实际赛果再来统计。", 0, 0.0

    total = len(df)
    hit = int(df["is_hit"].sum())
    total_rate = hit / total

    s_cnt, s_rate = _rate(df[df["signal_level"].astype(str).str.upper() == "S"])
    a_cnt, a_rate = _rate(df[df["signal_level"].astype(str).str.upper() == "A"])
    b_cnt, b_rate = _rate(df[df["signal_level"].astype(str).str.upper() == "B"])

    # 按信号状态分组（正常 vs 风险 vs 高风险）
    status_lines = []
    for status in df["signal_status"].dropna().unique():
        sub = df[df["signal_status"] == status]
        sc, sr = _rate(sub)
        if sc > 0:
            status_lines.append(f"  · {status}：{sc} 场 / {sr:.1%}")

    # 近 7 场状态
    recent = df.tail(7)
    rc, rr = _rate(recent)

    lines = []
    lines.append(f"📊 整体战绩（截至 {datetime.now().strftime('%Y-%m-%d')}）")
    lines.append(f"总场次：{total} | 命中：{hit} | 命中率：{total_rate:.1%}")
    lines.append("")
    lines.append("【分级战绩】")
    lines.append(f"  · S级：{s_cnt} 场 / {s_rate:.1%}")
    lines.append(f"  · A级：{a_cnt} 场 / {a_rate:.1%}")
    lines.append(f"  · B级：{b_cnt} 场 / {b_rate:.1%}")
    if status_lines:
        lines.append("")
        lines.append("【按信号状态】")
        lines.extend(status_lines)
    if rc > 0:
        lines.append("")
        lines.append(f"【近 {rc} 场】命中率 {rr:.1%}")
    return "\n".join(lines), total, total_rate


def generate_stats_report():
    """生成 markdown + txt 两份报表。返回生成的文件路径列表。"""
    text, total, _ = generate_stats_text()

    _ensure_dir()
    # Markdown 版
    with open(STATS_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("# 📈 整体战绩统计\n\n")
        f.write(text.replace("\n", "\n\n"))
        f.write("\n\n_生成时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "_\n")

    # 纯文本版（推送用）
    with open(STATS_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(text)

    return [STATS_REPORT_MD, STATS_REPORT_TXT], total, text


# ===================== 命令行入口 =====================


def _cli():
    parser = argparse.ArgumentParser(description="赛果录入 & 战绩统计")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="录入单场赛果")
    p_rec.add_argument("--date", required=True, help='比赛日期，如 "2026-06-12"')
    p_rec.add_argument("--home", required=True, help="主队名（中文）")
    p_rec.add_argument("--away", required=True, help="客队名（中文）")
    p_rec.add_argument("--result", required=True, choices=VALID_SIDES,
                       help="实际赛果：主胜/平局/客胜")
    p_rec.add_argument("--score", default=None, help='实际比分，如 "2-0"')
    p_rec.add_argument("--home-goals", default=None, help="主队进球，可替代 --score")
    p_rec.add_argument("--away-goals", default=None, help="客队进球，可替代 --score")
    p_rec.add_argument("--file", default=None, help="指定信号文件路径（默认 today_signals.csv）")

    p_batch = sub.add_parser("batch", help="从 CSV 批量录入")
    p_batch.add_argument("--file", required=True, help="批量输入 CSV（列：date,home,away,result）")

    p_rep = sub.add_parser("report", help="生成战绩报表")

    args = parser.parse_args()

    if args.cmd == "record":
        ok, msg, detail = record_result(
            args.date,
            args.home,
            args.away,
            args.result,
            args.file,
            score=args.score,
            home_goals=args.home_goals,
            away_goals=args.away_goals,
        )
        print(msg)
        if detail:
            print(f"  · {detail['league']} | {detail['home_team']} vs {detail['away_team']}")
            print(f"  · 信号等级：{detail['signal_level']} | 预测：{detail['predict_side']} | 实际：{detail['actual_result']}")
            if detail.get("home_goals") != "":
                print(f"  · 比分：{detail['home_goals']}-{detail['away_goals']} | 总进球：{detail['actual_total_goals']}")
            print(f"  · {detail['outcome']}（概率 {detail['pred_prob']:.1%} / 赔率 {detail['odds']:.2f}）")
        sys.exit(0 if ok else 1)

    if args.cmd == "batch":
        print(batch_record(args.file))
        sys.exit(0)

    if args.cmd == "report":
        files, total, text = generate_stats_report()
        print(text)
        print()
        print("生成文件：")
        for f in files:
            print(f"  · {f}")
        sys.exit(0)


if __name__ == "__main__":
    _cli()
