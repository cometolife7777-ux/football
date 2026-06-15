"""
analyze_30d_performance.py —— 近30天发单表现复盘

统计内容：
1. 近30天总发单数
2. 已结算红/黑数量
3. 已结算胜率
4. 最大连黑
5. S/A 分级表现

说明：
- “待结算”不会纳入胜率和连黑统计
- 默认读取 outputs/signals/order_log.csv
"""

import argparse
import os
from datetime import datetime, timedelta

import pandas as pd


DEFAULT_LOG_PATH = "outputs/signals/order_log.csv"
LOG_PATH = DEFAULT_LOG_PATH
VALID_RESULT_VALUES = ["红", "黑"]


def calc_max_streak(series, target="黑"):
    """计算最大连续指定结果。"""
    max_streak = 0
    current = 0
    for val in series:
        if val == target:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def summarize_performance(df, title):
    """输出一组发单记录的表现统计。"""
    settled_df = df[df["赛后结果"].isin(VALID_RESULT_VALUES)].copy()

    total = len(df)
    settled = len(settled_df)
    pending = total - settled
    red = (settled_df["赛后结果"] == "红").sum()
    black = (settled_df["赛后结果"] == "黑").sum()
    win_rate = red / settled if settled > 0 else 0
    max_lose_streak = calc_max_streak(settled_df["赛后结果"], "黑") if settled > 0 else 0

    print(title)
    print(f"总单数：{total} | 已结算：{settled} | 待结算：{pending}")
    print(f"红单：{red} | 黑单：{black}")
    print(f"综合胜率：{win_rate:.2%} | 历史最大连黑：{max_lose_streak} 场")


def analyze_30d_performance(log_path=DEFAULT_LOG_PATH, days=30):
    """分析近 N 天发单表现。"""
    if not os.path.exists(log_path):
        print(f"未找到日志文件：{log_path}")
        return

    df = pd.read_csv(log_path, encoding="utf-8-sig")
    if df.empty:
        print("日志文件为空，暂无发单记录")
        return

    required_cols = ["日期", "单子等级", "赛后结果"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"日志文件缺少必要字段：{missing}")

    df["日期"] = pd.to_datetime(df["日期"], errors="coerce")
    df = df.dropna(subset=["日期"]).sort_values("日期").reset_index(drop=True)

    today = datetime.now()
    start_date = today - timedelta(days=days)
    df_period = df[df["日期"] >= start_date].copy()

    if len(df_period) == 0:
        print(f"近{days}天暂无发单记录")
        return

    print("=" * 50)
    print(f"【近{days}天 整体表现统计】")
    print(f"统计区间：{start_date.strftime('%Y-%m-%d')} ~ {today.strftime('%Y-%m-%d')}")
    summarize_performance(df_period, "")
    print("=" * 50)

    for level in ["S", "A"]:
        sub = df_period[df_period["单子等级"] == level]
        if len(sub) == 0:
            print(f"【{level}级单】近{days}天暂无记录")
            continue
        summarize_performance(sub, f"【{level}级单】")


def run_30d_stat():
    """兼容用户代码中的函数名，默认统计近30天。"""
    analyze_30d_performance(log_path=LOG_PATH, days=30)


def parse_args():
    parser = argparse.ArgumentParser(description="近30天发单表现复盘")
    parser.add_argument("--log", default=DEFAULT_LOG_PATH, help="发单日志 CSV 路径")
    parser.add_argument("--days", type=int, default=30, help="统计最近多少天")
    return parser.parse_args()


def main():
    args = parse_args()
    analyze_30d_performance(log_path=args.log, days=args.days)


if __name__ == "__main__":
    main()
