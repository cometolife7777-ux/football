"""
auto_main.py —— 足球主胜信号系统总入口

默认全流程：
1. 同步根目录兼容文件
2. odds_crawler.py 自动补齐欧盘/亚盘和赔率变化
3. generate_today_matches.py 基于 fixture_with_odds.csv 生成 today_matches.csv
4. 单次采集伤停数据
5. 执行当日信号筛选

常用命令：
python auto_main.py
python auto_main.py --skip-generate
python auto_main.py --settle
python auto_main.py --crawler-once
"""

import argparse
import os
import shutil
import subprocess
from datetime import datetime

import pandas as pd


ROOT_HISTORY = "history_matches.csv"
ROOT_INJURY = "team_injury_data.csv"
ROOT_ORDER_LOG = "order_log.csv"
ROOT_ODDS_HISTORY = "odds_history.csv"

SYSTEM_HISTORY = "data/raw/matches.csv"
SYSTEM_INJURY = "outputs/injury/team_injury_data.csv"
SYSTEM_ORDER_LOG = "outputs/signals/order_log.csv"
SYSTEM_ODDS_HISTORY = "outputs/odds/odds_history.csv"


def run_command(cmd, allow_fail=False):
    """执行命令。"""
    print(f"\n--- 执行：{cmd} ---")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0 and not allow_fail:
        raise RuntimeError(f"命令执行失败：{cmd}")
    return result.returncode


def ensure_parent(path):
    """确保父目录存在。"""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def copy_if_exists(src, dst):
    """如果源文件存在，则复制到目标文件。"""
    if os.path.exists(src):
        ensure_parent(dst)
        shutil.copyfile(src, dst)
        return True
    return False


def init_empty_csv(path, columns):
    """文件不存在时初始化空 CSV。"""
    if not os.path.exists(path):
        ensure_parent(path)
        pd.DataFrame(columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def sync_root_files():
    """同步你指定目录结构里的根目录兼容文件。"""
    copy_if_exists(SYSTEM_HISTORY, ROOT_HISTORY)
    copy_if_exists(SYSTEM_INJURY, ROOT_INJURY)
    copy_if_exists(SYSTEM_ORDER_LOG, ROOT_ORDER_LOG)
    copy_if_exists(SYSTEM_ODDS_HISTORY, ROOT_ODDS_HISTORY)

    init_empty_csv(ROOT_INJURY, ["team_name", "injury_count", "key_player_out", "update_time", "source", "remark"])
    init_empty_csv(ROOT_ORDER_LOG, [
        "日期", "赛事日期", "单子等级", "联赛", "对阵",
        "预测概率", "所选方向", "赔率", "串关类型", "组合赔率", "赛后结果", "备注"
    ])


def parse_args():
    parser = argparse.ArgumentParser(description="足球主胜信号系统总入口")
    parser.add_argument("--skip-generate", action="store_true", help="跳过 today_matches.csv 自动生成")
    parser.add_argument("--skip-injury", action="store_true", help="跳过伤停采集")
    parser.add_argument("--settle", action="store_true", help="先执行赛后结算")
    parser.add_argument("--crawler-once", action="store_true", help="只执行一次伤停采集并退出")
    parser.add_argument("--sync-only", action="store_true", help="只同步根目录兼容文件并退出")
    parser.add_argument("--health-check", action="store_true", help="只运行系统健康检查并退出")
    parser.add_argument("--preflight", action="store_true", help="正式流程前先运行系统健康检查")
    parser.add_argument(
        "--injury-source",
        choices=["template", "manual", "api", "auto", "leisu", "win007", "dsz"],
        default="auto",
        help="伤停数据源",
    )
    parser.add_argument("--odds-source", choices=["fixture", "7m"], default="fixture", help="赔率数据源")
    parser.add_argument("--skip-three-way", action="store_true", help="跳过三方向信号")
    parser.add_argument("--skip-combos", action="store_true", help="跳过串关组合")
    parser.add_argument("--skip-report", action="store_true", help="跳过每日分析报告生成")
    parser.add_argument("--skip-push", action="store_true", help="跳过消息推送")
    parser.add_argument("--push-full", action="store_true", help="推送三方向完整日报")
    parser.add_argument("--push-email", action="store_true", help="仅使用邮件推送")
    parser.add_argument("--push-print", action="store_true", help="仅打印推送内容")
    parser.add_argument("--skip-learn", action="store_true", help="跳过安全增量学习")
    parser.add_argument("--backtest-report", action="store_true", help="流程结束后生成综合回测报告")
    # 战绩录入与统计
    parser.add_argument("--record", nargs=4, metavar=("DATE", "HOME", "AWAY", "RESULT"),
                        help="录入单场赛果，例：--record 2026-06-12 墨西哥 南非 主胜")
    parser.add_argument("--record-score", default=None, help='录入赛果时附带比分，例："2-0"')
    parser.add_argument("--stats-report", action="store_true", help="生成战绩报表并打印")
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"===== 足球主胜信号系统启动：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")

    sync_root_files()

    # 战绩录入/统计（独立模式，执行后直接退出）
    if args.record:
        date_s, home_s, away_s, res_s = args.record
        cmd = f'python result_tracker.py record --date "{date_s}" --home "{home_s}" --away "{away_s}" --result "{res_s}"'
        if args.record_score:
            cmd += f' --score "{args.record_score}"'
        run_command(cmd, allow_fail=True)
        return
    if args.stats_report:
        run_command("python result_tracker.py report", allow_fail=True)
        return

    if args.sync_only:
        print("✅ 根目录兼容文件同步完成")
        return

    if args.health_check:
        run_command("python system_check.py --health", allow_fail=False)
        return

    if args.preflight:
        run_command("python system_check.py --health", allow_fail=False)

    if args.crawler_once:
        run_command(f"python injury_crawler.py --once --source {args.injury_source}")
        sync_root_files()
        print("✅ 单次伤停采集完成")
        return

    if args.settle:
        run_command("python settle_order_log.py", allow_fail=True)

    if not args.skip_generate:
        run_command(f"python odds_crawler.py --source {args.odds_source}")
        run_command("python generate_today_matches.py --fixtures fixture_with_odds.csv")
    else:
        print("\n--- 跳过：生成 today_matches.csv ---")

    if not args.skip_injury:
        run_command(f"python injury_crawler.py --once --source {args.injury_source}")
    else:
        print("\n--- 跳过：伤停采集 ---")

    run_command("python daily_signal_filter.py")

    if not args.skip_three_way:
        run_command("python generate_three_way_signals.py", allow_fail=True)
    else:
        print("\n--- 跳过：三方向信号 ---")

    if not args.skip_combos:
        run_command("python generate_double_combos.py", allow_fail=True)
    else:
        print("\n--- 跳过：串关组合 ---")

    if not args.skip_report:
        run_command("python generate_daily_report.py", allow_fail=True)
    else:
        print("\n--- 跳过：每日分析报告 ---")

    if not args.skip_push:
        push_cmd = "python daily_push.py"
        push_flags = []
        if args.push_full:
            push_flags.append("--full")
        if args.push_email:
            push_flags.append("--email")
        if args.push_print:
            push_flags.append("--print")
        if push_flags:
            push_cmd += " " + " ".join(push_flags)
        run_command(push_cmd, allow_fail=True)
    else:
        print("\n--- 跳过：消息推送 ---")

    if not args.skip_learn:
        run_command("python model_incremental_train.py", allow_fail=True)
    else:
        print("\n--- 跳过：安全增量学习 ---")

    if args.backtest_report:
        run_command("python world_cup_full_backtest.py", allow_fail=True)
    else:
        print("\n--- 跳过：综合回测报告 ---")
    sync_root_files()

    print(f"\n===== 全流程执行完成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")


if __name__ == "__main__":
    main()
