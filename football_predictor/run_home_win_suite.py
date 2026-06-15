# -*- coding: utf-8 -*-
"""
===============================================================================
主胜策略 · 全自动运行套件
===============================================================================

一键执行：
    1. 生成增强特征
    2. 训练全联赛主胜模型
    3. 运行英超/西甲高级过滤
    4. 多策略效果对比
    5. 生成标准下注清单

运行方式：
    python run_home_win_suite.py
===============================================================================
"""

import subprocess
import sys
import time


PYTHON = sys.executable

SCRIPTS = [
    (
        "增强特征工程",
        [PYTHON, "feature_engineering.py"],
    ),
    (
        "模型训练",
        [PYTHON, "home_win_model.py", "--prob", "0.55", "--edge", "0.03"],
    ),
    (
        "高级条件过滤",
        [PYTHON, "advanced_filter_bets.py", "--esp-prob", "0.55", "--esp-edge", "0.02"],
    ),
    (
        "多策略效果对比",
        [PYTHON, "compare_strategies.py"],
    ),
    (
        "生成下注清单",
        [PYTHON, "generate_bet_template.py"],
    ),
]


def run_task(name, cmd):
    """执行单个任务。"""
    print(f"\n{'=' * 70}", flush=True)
    print(f"【开始执行】{name}", flush=True)
    print(f"命令：{' '.join(cmd)}", flush=True)
    print(f"{'=' * 70}", flush=True)

    try:
        subprocess.run(cmd, encoding="utf-8", check=True)
        print(f"\n【完成】{name} 执行成功", flush=True)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"\n【错误】{name} 执行失败，退出码：{exc.returncode}", flush=True)
        return False
    except Exception as exc:
        print(f"\n【错误】{name} 执行失败：{exc}", flush=True)
        return False


def main():
    print("🚀 主胜策略 全自动运行套件 启动", flush=True)
    start_time = time.time()

    success_count = 0
    fail_count = 0

    for task_name, command in SCRIPTS:
        ok = run_task(task_name, command)
        if ok:
            success_count += 1
        else:
            fail_count += 1
            print("⚠️ 当前任务失败，后续任务仍会继续尝试执行。", flush=True)
        time.sleep(1)

    total_time = round(time.time() - start_time, 2)

    print(f"\n{'=' * 70}", flush=True)
    print(f"✅ 全部流程执行完毕！总耗时：{total_time} 秒", flush=True)
    print(f"成功任务：{success_count} | 失败任务：{fail_count}", flush=True)
    print("📁 输出文件位置汇总：", flush=True)
    print("  1. 模型回测数据 → outputs/home_win_model/", flush=True)
    print("  2. 单策略过滤结果 → outputs/advanced_filtered_bets/", flush=True)
    print("  3. 多策略对比报表 → outputs/strategy_comparison/", flush=True)
    print("  4. 标准下注清单 → outputs/bet_templates/", flush=True)
    print(f"{'=' * 70}", flush=True)


if __name__ == "__main__":
    main()
