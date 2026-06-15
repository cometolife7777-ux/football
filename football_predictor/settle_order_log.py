"""
settle_order_log.py —— 赛后结算发单日志

默认日志：
outputs/signals/order_log.csv

可选赛果文件：
match_results.csv

支持两种赛果格式：
1. 对阵级结果：
   赛事日期,对阵,赛后结果

2. 比分级结果：
   date,home_team,away_team,home_goals,away_goals

结算规则：
- 优先读取日志里的“所选方向”
- 主胜/平局/客胜 任一方向均可结算
- 老格式赛果文件如果直接给“红/黑”，则保持原结果
"""

import argparse
import os

import pandas as pd


LOG_PATH = "outputs/signals/order_log.csv"
RESULTS_PATH = "match_results.csv"
SUMMARY_CSV_PATH = "outputs/signals/settlement_summary.csv"
SUMMARY_TXT_PATH = "outputs/signals/settlement_summary.txt"


def normalize_date(value):
    """统一日期格式。"""
    return pd.to_datetime(value, errors="coerce").strftime("%Y-%m-%d")


def infer_actual_side(home_goals, away_goals):
    """根据比分推断赛果方向。"""
    home_goals = int(home_goals)
    away_goals = int(away_goals)
    if home_goals > away_goals:
        return "主胜"
    if home_goals == away_goals:
        return "平局"
    return "客胜"


def settle_by_direction(predict_side, actual_side):
    """根据预测方向和实际方向返回红/黑。"""
    pred = str(predict_side or "主胜").strip()
    actual = str(actual_side or "").strip()
    if pred not in ["主胜", "平局", "客胜"]:
        pred = "主胜"
    if actual in ["红", "黑"]:
        return actual
    return "红" if pred == actual else "黑"


def load_log(log_path=LOG_PATH):
    """读取发单日志。"""
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"未找到日志文件：{log_path}")
    try:
        return pd.read_csv(log_path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def build_result_map(results_df):
    """把赛果文件转成可匹配字典。"""
    result_map = {}

    if {"赛事日期", "对阵", "赛后结果"}.issubset(results_df.columns):
        for _, row in results_df.iterrows():
            key = (normalize_date(row["赛事日期"]), str(row["对阵"]).strip())
            result = str(row["赛后结果"]).strip()
            if result in ["红", "黑", "主胜", "平局", "客胜"]:
                result_map[key] = result
        return result_map

    required = {"date", "home_team", "away_team", "home_goals", "away_goals"}
    if required.issubset(results_df.columns):
        for _, row in results_df.iterrows():
            date = normalize_date(row["date"])
            duel = f"{row['home_team']} vs {row['away_team']}"
            home_goals = pd.to_numeric(row["home_goals"], errors="coerce")
            away_goals = pd.to_numeric(row["away_goals"], errors="coerce")
            if pd.isna(home_goals) or pd.isna(away_goals):
                continue
            home_goals = int(home_goals)
            away_goals = int(away_goals)
            result_map[(date, duel)] = infer_actual_side(home_goals, away_goals)
        return result_map

    if {"date", "home_team", "away_team", "result"}.issubset(results_df.columns):
        for _, row in results_df.iterrows():
            date = normalize_date(row["date"])
            duel = f"{row['home_team']} vs {row['away_team']}"
            result = str(row["result"]).strip()
            if result in ["红", "黑", "主胜", "平局", "客胜"]:
                result_map[(date, duel)] = result
        return result_map

    raise ValueError(
        "赛果文件字段不符合要求。支持："
        "1) 赛事日期,对阵,赛后结果；"
        "2) date,home_team,away_team,home_goals,away_goals；"
        "3) date,home_team,away_team,result"
    )


def build_settlement_summary(log_df):
    """生成结算统计汇总。"""
    if log_df.empty or "赛后结果" not in log_df.columns:
        return pd.DataFrame()

    settled = log_df[log_df["赛后结果"].isin(["红", "黑"])].copy()
    if settled.empty:
        return pd.DataFrame(columns=["维度", "样本数", "红单", "黑单", "命中率"])

    rows = []

    def append_row(name, sub_df):
        total = len(sub_df)
        red = int((sub_df["赛后结果"] == "红").sum())
        black = int((sub_df["赛后结果"] == "黑").sum())
        hit_rate = round(red / total, 4) if total else 0
        rows.append({
            "维度": name,
            "样本数": total,
            "红单": red,
            "黑单": black,
            "命中率": hit_rate,
        })

    append_row("全部", settled)

    if "单子等级" in settled.columns:
        for level in ["S", "A", "B"]:
            sub = settled[settled["单子等级"].astype(str) == level]
            if not sub.empty:
                append_row(f"{level}级", sub)

    if "信号状态" in settled.columns:
        for status in ["正常", "风险", "高风险"]:
            sub = settled[settled["信号状态"].astype(str) == status]
            if not sub.empty:
                append_row(f"{status}信号", sub)

    return pd.DataFrame(rows)


def save_settlement_summary(log_df, csv_path=SUMMARY_CSV_PATH, txt_path=SUMMARY_TXT_PATH):
    """保存结算统计 CSV 和文本摘要。"""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    summary_df = build_settlement_summary(log_df)
    summary_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    lines = []
    lines.append("=" * 60)
    lines.append("📊 赛后结算统计")
    lines.append("=" * 60)
    if summary_df.empty:
        lines.append("暂无已结算红/黑样本。")
    else:
        for _, row in summary_df.iterrows():
            lines.append(
                f"{row['维度']}：样本{int(row['样本数'])} | "
                f"红{int(row['红单'])} | 黑{int(row['黑单'])} | "
                f"命中率{float(row['命中率']):.1%}"
            )
    text = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8-sig") as f:
        f.write(text)
    print(text)
    print(f"✅ 结算统计已保存：{csv_path}")
    print(f"✅ 结算摘要已保存：{txt_path}")


def settle_order_log(log_path=LOG_PATH, results_path=RESULTS_PATH):
    """根据赛果文件结算 order_log.csv。"""
    log_df = load_log(log_path)
    if log_df.empty:
        print("日志为空，暂无可结算记录")
        return

    if "赛后结果" not in log_df.columns:
        log_df["赛后结果"] = "待结算"
    if "实际赛果" not in log_df.columns:
        log_df["实际赛果"] = ""

    pending_mask = log_df["赛后结果"].astype(str) == "待结算"
    pending_count = int(pending_mask.sum())
    print(f"当前待结算记录数：{pending_count}")

    if pending_count == 0:
        print("暂无待结算记录")
        return

    if not os.path.exists(results_path):
        print(f"未找到赛果文件：{results_path}")
        print("请准备 match_results.csv 后重新运行，或手动更新 order_log.csv 的赛后结果列。")
        return

    results_df = pd.read_csv(results_path, encoding="utf-8-sig")
    result_map = build_result_map(results_df)

    updated = 0
    for idx, row in log_df[pending_mask].iterrows():
        key = (normalize_date(row["赛事日期"]), str(row["对阵"]).strip())
        if key not in result_map:
            continue
        actual_side = result_map[key]
        predict_side = row.get("所选方向", "主胜")
        log_df.at[idx, "实际赛果"] = actual_side if actual_side not in ["红", "黑"] else ""
        log_df.at[idx, "赛后结果"] = settle_by_direction(predict_side, actual_side)
        updated += 1

    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"✅ 日志已更新：本次结算 {updated} 条")
    print(f"剩余待结算：{int((log_df['赛后结果'] == '待结算').sum())}")
    if os.path.abspath(log_path) == os.path.abspath(LOG_PATH):
        save_settlement_summary(log_df)
    else:
        custom_dir = os.path.dirname(log_path) or "."
        save_settlement_summary(
            log_df,
            csv_path=os.path.join(custom_dir, "settlement_summary.csv"),
            txt_path=os.path.join(custom_dir, "settlement_summary.txt"),
        )


def init_result_template(path=RESULTS_PATH):
    """根据待结算日志生成赛果文件模板。"""
    if os.path.exists(path):
        print(f"赛果模板已存在：{path}")
        return

    try:
        log_df = load_log(LOG_PATH)
        pending = log_df[log_df["赛后结果"].astype(str) == "待结算"].copy()
    except Exception:
        pending = pd.DataFrame()

    rows = []
    if not pending.empty:
        for _, row in pending.iterrows():
            duel = str(row.get("对阵", ""))
            if " vs " in duel:
                home_team, away_team = duel.split(" vs ", 1)
            else:
                home_team, away_team = duel, ""
            rows.append({
                "date": normalize_date(row.get("赛事日期")),
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": "",
                "away_goals": "",
            })

    if not rows:
        rows = [{
            "date": "2026-06-11",
            "home_team": "示例主队",
            "away_team": "示例客队",
            "home_goals": "",
            "away_goals": "",
        }]

    template = pd.DataFrame(rows).drop_duplicates()
    template.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"✅ 已生成赛果模板：{path}")


def parse_args():
    parser = argparse.ArgumentParser(description="赛后结算发单日志")
    parser.add_argument("--log", default=LOG_PATH, help="发单日志路径")
    parser.add_argument("--results", default=RESULTS_PATH, help="赛果 CSV 路径")
    parser.add_argument("--init-template", action="store_true", help="生成 match_results.csv 模板")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.init_template:
        init_result_template(args.results)
        return
    settle_order_log(args.log, args.results)


if __name__ == "__main__":
    main()
