"""
daily_run_suite.py —— 每日信号系统一键执行

默认执行顺序：
1. python generate_today_matches.py
2. python injury_crawler.py --once
3. python daily_signal_filter.py
4. python generate_daily_report.py
5. 可选：python daily_push.py --full / --email / --print

如果你已经手动准备好 today_matches.csv，可以使用：
python daily_run_suite.py --skip-generate
"""

import argparse
import subprocess
from datetime import datetime


def run_command(cmd, allow_fail=False):
    """执行命令并打印结果。"""
    print(f"\n--- 执行：{cmd} ---")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0 and not allow_fail:
        raise RuntimeError(f"命令执行失败：{cmd}")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="每日信号系统一键执行")
    parser.add_argument("--skip-generate", action="store_true", help="跳过 today_matches.csv 自动生成")
    parser.add_argument("--skip-injury", action="store_true", help="跳过伤停采集")
    parser.add_argument("--skip-report", action="store_true", help="跳过每日分析报告生成")
    parser.add_argument("--settle", action="store_true", help="先执行赛后结算")
    parser.add_argument("--push", action="store_true", help="执行日报推送")
    parser.add_argument("--push-full", action="store_true", help="推送三方向完整日报")
    parser.add_argument("--push-email", action="store_true", help="仅使用邮件推送")
    parser.add_argument("--push-print", action="store_true", help="仅打印推送内容")
    args = parser.parse_args()

    print(f"===== 每日信号系统执行开始：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")

    if args.settle:
        run_command("python settle_order_log.py", allow_fail=True)

    if not args.skip_generate:
        run_command("python generate_today_matches.py")
    else:
        print("\n--- 跳过：生成 today_matches.csv ---")

    if not args.skip_injury:
        run_command("python injury_crawler.py --once")
    else:
        print("\n--- 跳过：伤停采集 ---")

    run_command("python daily_signal_filter.py")

    if not args.skip_report:
        run_command("python generate_daily_report.py", allow_fail=True)
    else:
        print("\n--- 跳过：每日分析报告 ---")

    if args.push:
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
        print("\n--- 跳过：日报推送（如需推送，使用 --push）---")

    print(f"\n===== 每日执行完成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")


if __name__ == "__main__":
    main()
