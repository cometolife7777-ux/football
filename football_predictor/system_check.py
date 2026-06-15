# -*- coding: utf-8 -*-
"""
系统健康检查与双系统协同风控工具

功能：
1. 一键检查每日运行所需的关键文件、目录、CSV 字段与邮箱环境变量。
2. 合并系统A和系统B的下注清单，并自动标记重复赛事。
"""

import argparse
import os
from datetime import datetime

import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


CHECK_ITEMS = {
    "主胜模型文件": {
        "path": "models/home_win_lgb.pkl",
        "required": True,
    },
    "淘汰赛主胜模型": {
        "path": "models/knockout_home_vs_not.pkl",
        "required": False,
    },
    "淘汰赛平客模型": {
        "path": "models/knockout_draw_vs_away.pkl",
        "required": False,
    },
    "战意校准模型": {
        "path": "models/morale_adjustment_model.pkl",
        "required": False,
    },
    "让分大小球模型": {
        "path": "models/handicap_totals_model.pkl",
        "required": False,
    },
    "赛程赔率文件": {
        "path": "fixture_with_odds.csv",
        "required": True,
        "columns": ["date", "league", "home_team", "away_team"],
    },
    "今日比赛文件": {
        "path": "today_matches.csv",
        "required": False,
        "columns": ["date", "league", "home_team", "away_team"],
    },
    "信号文件": {
        "path": "outputs/signals/today_signals.csv",
        "required": False,
        "columns": ["赛事日期", "联赛", "对阵", "预测概率", "所选方向", "赛后结果"],
    },
    "兼容日报文件": {
        "path": "outputs/signals/daily_signals_report.csv",
        "required": False,
        "columns": [
            "home_team", "away_team", "主胜概率", "平局概率", "客胜概率", "首选方向",
            "大球2.5概率", "小球2.5概率", "让主胜概率", "让客胜概率",
        ],
    },
    "综合回测脚本": {
        "path": "world_cup_full_backtest.py",
        "required": False,
    },
    "赛果记录文件": {
        "path": "outputs/stats/match_result.csv",
        "required": False,
        "columns": ["date", "home_team", "away_team", "actual_result", "home_goals", "away_goals", "actual_total_goals"],
    },
    "伤停数据": {
        "path": "outputs/injury/team_injury_data.csv",
        "required": False,
        "columns": ["team_name", "injury_count", "key_player_out"],
    },
    "小组积分表": {
        "path": "world_cup_group_table.csv",
        "required": False,
        "columns": ["group", "team", "played", "points", "goal_diff", "status"],
    },
}


OUTPUT_DIRS = [
    "outputs/signals",
    "outputs/stats",
    "outputs/reports",
    "outputs/injury",
    "outputs/logs",
    "models",
]


EMAIL_ENV_KEYS = ["SMTP_USER", "SMTP_PASSWORD", "RECEIVER_EMAIL"]


def _abs(path):
    return os.path.join(PROJECT_ROOT, path)


def _safe_read_csv(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _check_path_item(name, item):
    """检查单个文件和字段。"""
    path = _abs(item["path"])
    required = item.get("required", False)
    columns = item.get("columns", [])

    if not os.path.exists(path):
        if required:
            return {
                "项目": name,
                "状态": "失败",
                "说明": f"缺少必需文件：{item['path']}",
            }
        return {
            "项目": name,
            "状态": "提醒",
            "说明": f"文件暂不存在：{item['path']}",
        }

    if not columns:
        return {
            "项目": name,
            "状态": "通过",
            "说明": f"文件存在：{item['path']}",
        }

    try:
        df = _safe_read_csv(path)
    except Exception as exc:
        return {
            "项目": name,
            "状态": "失败",
            "说明": f"CSV 读取失败：{item['path']} | {exc}",
        }

    missing = [c for c in columns if c not in df.columns]
    if missing:
        level = "失败" if required else "提醒"
        return {
            "项目": name,
            "状态": level,
            "说明": f"字段缺失：{missing} | 文件：{item['path']}",
        }

    if df.empty:
        return {
            "项目": name,
            "状态": "提醒",
            "说明": f"文件存在但为空：{item['path']}",
        }

    return {
        "项目": name,
        "状态": "通过",
        "说明": f"{item['path']} | {len(df)} 行",
    }


def run_health_check(strict=False, save_path="outputs/logs/system_health_check.csv"):
    """
    运行系统健康检查。

    strict=True 时，只要有“失败”项就返回非 0 状态。
    """
    rows = []

    for d in OUTPUT_DIRS:
        path = _abs(d)
        if os.path.isdir(path):
            rows.append({"项目": f"目录：{d}", "状态": "通过", "说明": "目录存在"})
        else:
            rows.append({"项目": f"目录：{d}", "状态": "失败", "说明": "目录不存在"})

    for name, item in CHECK_ITEMS.items():
        rows.append(_check_path_item(name, item))

    missing_env = [k for k in EMAIL_ENV_KEYS if not os.environ.get(k)]
    if missing_env:
        rows.append({
            "项目": "邮件环境变量",
            "状态": "提醒",
            "说明": f"未配置：{missing_env}；不影响本地预测，但邮件推送会跳过",
        })
    else:
        rows.append({
            "项目": "邮件环境变量",
            "状态": "通过",
            "说明": "SMTP_USER / SMTP_PASSWORD / RECEIVER_EMAIL 已配置",
        })

    report_df = pd.DataFrame(rows)
    report_df.insert(0, "检查时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    os.makedirs(os.path.dirname(_abs(save_path)), exist_ok=True)
    report_df.to_csv(_abs(save_path), index=False, encoding="utf-8-sig")

    print("=" * 70)
    print("系统健康检查")
    print("=" * 70)
    for _, row in report_df.iterrows():
        status = row["状态"]
        icon = "✅" if status == "通过" else ("⚠️" if status == "提醒" else "❌")
        print(f"{icon} {row['项目']}：{row['说明']}")
    print("=" * 70)
    print(f"检查结果已保存：{save_path}")

    failed = int((report_df["状态"] == "失败").sum())
    warned = int((report_df["状态"] == "提醒").sum())
    print(f"汇总：失败 {failed} 项，提醒 {warned} 项")

    if strict and failed > 0:
        raise SystemExit(1)
    return report_df

def merge_two_systems(
    list_a_path: str = "outputs/bet_templates/标准下注清单.csv",
    list_b_path: str = "outputs/system_b/系统B_下注清单.csv",
    save_dir: str = "outputs/combined/",
    save_name: str = "双系统汇总清单.csv",
) -> pd.DataFrame:
    """
    合并系统A和系统B的下注清单，自动标记重复赛事。
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_name)

    if not os.path.exists(list_a_path):
        raise FileNotFoundError(f"找不到系统A下注清单：{list_a_path}")
    if not os.path.exists(list_b_path):
        raise FileNotFoundError(f"找不到系统B下注清单：{list_b_path}")

    df_a = pd.read_csv(list_a_path, encoding="utf-8-sig")
    df_b = pd.read_csv(list_b_path, encoding="utf-8-sig")

    key_cols = ["比赛日期", "联赛", "主队", "客队"]
    for name, df in [("系统A", df_a), ("系统B", df_b)]:
        missing = set(key_cols) - set(df.columns)
        if missing:
            raise ValueError(f"{name}下注清单缺少必要字段：{missing}")

    df_a = df_a.copy()
    df_b = df_b.copy()
    df_a["唯一标识"] = df_a[key_cols].astype(str).agg("|".join, axis=1)
    df_b["唯一标识"] = df_b[key_cols].astype(str).agg("|".join, axis=1)

    repeat_keys = set(df_a["唯一标识"]) & set(df_b["唯一标识"])
    df_a["是否重复"] = df_a["唯一标识"].isin(repeat_keys)
    df_b["是否重复"] = df_b["唯一标识"].isin(repeat_keys)

    df_a["来源系统"] = "系统A"
    df_b["来源系统"] = "系统B"

    total = pd.concat([df_a, df_b], ignore_index=True)
    total.to_csv(save_path, index=False, encoding="utf-8-sig")

    print("=" * 50)
    print("✅ 双系统协同风控结果")
    print(f"系统A投注数: {len(df_a)}")
    print(f"系统B投注数: {len(df_b)}")
    print(f"重复赛事数: {len(repeat_keys)}")
    print(f"合并后总投注数: {len(total)}")
    print(f"输出文件: {save_path}")
    print("=" * 50)

    return total


def parse_args():
    parser = argparse.ArgumentParser(description="系统健康检查与双系统协同风控工具")
    parser.add_argument("--health", action="store_true", help="运行系统健康检查")
    parser.add_argument("--strict", action="store_true", help="健康检查失败时返回非 0 状态")
    parser.add_argument("--merge", action="store_true", help="执行系统A/系统B下注清单合并")
    parser.add_argument("--list-a", default="outputs/bet_templates/标准下注清单.csv", help="系统A下注清单路径")
    parser.add_argument("--list-b", default="outputs/system_b/系统B_下注清单.csv", help="系统B下注清单路径")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.merge:
        merge_two_systems(list_a_path=args.list_a, list_b_path=args.list_b)
    else:
        run_health_check(strict=args.strict)
