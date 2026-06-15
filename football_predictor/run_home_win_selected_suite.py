# -*- coding: utf-8 -*-
"""
===============================================================================
主胜策略 · 全自动运行套件（精简模型版）
===============================================================================

运行方式：
    python run_home_win_selected_suite.py

流程：
    1. 重新生成增强特征，并保证 home_score / away_score 与 home_goals / away_goals 同时存在
    2. 训练精简版主胜模型
    3. 基于精简版模型输出做系统A高级过滤
    4. 多策略效果对比
    5. 生成系统A标准下注清单
    6. 运行系统B独立入口
    7. 合并系统A和系统B清单，输出双系统协同风控结果
===============================================================================
"""

import os
import subprocess
import time


BACKTEST_FILE = "outputs/home_win_model_selected/回测明细.csv"

SCRIPTS = [
    (
        "特征工程（双比分列兼容）",
        [
            "python",
            "feature_engineering.py",
        ],
    ),
    (
        "模型训练（精简版）",
        [
            "python",
            "home_win_model_selected.py",
            "--prob",
            "0.60",
            "--edge",
            "0.05",
            "--bet",
            "20",
        ],
    ),
    (
        "高级条件过滤",
        [
            "python",
            "advanced_filter_bets.py",
            "--file",
            BACKTEST_FILE,
        ],
    ),
    (
        "多策略效果对比",
        [
            "python",
            "compare_strategies.py",
            "--file",
            BACKTEST_FILE,
        ],
    ),
    (
        "生成系统A下注清单",
        [
            "python",
            "generate_bet_template.py",
        ],
    ),
    (
        "运行系统B",
        [
            "python",
            "system_b_main.py",
            "--input",
            BACKTEST_FILE,
        ],
    ),
    (
        "双系统协同风控",
        [
            "python",
            "system_check.py",
        ],
    ),
]


def run_task(name, cmd):
    print(f"\n{'=' * 70}")
    print(f"【开始执行】{name}")
    print(f"{'=' * 70}")
    print("命令：", " ".join(cmd))

    try:
        subprocess.run(cmd, encoding="utf-8", check=True)
        print(f"\n【完成】{name} 执行成功")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n【错误】{name} 执行失败，退出码：{e.returncode}")
        return False
    except Exception as e:
        print(f"\n【错误】{name} 执行失败：{str(e)}")
        return False


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("🚀 主胜策略全自动运行套件（精简模型版）启动")
    start_time = time.time()

    for task_name, command in SCRIPTS:
        success = run_task(task_name, command)
        if not success:
            print("\n流程已中止，请先修复上面的错误后再运行。")
            return
        time.sleep(1)

    total_time = round(time.time() - start_time, 2)
    print(f"\n{'=' * 70}")
    print(f"✅ 全部流程执行完毕！总耗时：{total_time} 秒")
    print("📁 输出文件位置汇总：")
    print("  1. 增强特征数据 → data/processed/matches_with_features.csv")
    print("  2. 模型回测数据 → outputs/home_win_model_selected/回测明细.csv")
    print("  3. 单策略过滤结果 → outputs/advanced_filtered_bets/高级过滤下注清单.csv")
    print("  4. 多策略对比报表 → outputs/strategy_comparison/strategy_comparison.csv")
    print("  5. 系统A标准下注清单 → outputs/bet_templates/标准下注清单.csv")
    print("  6. 系统B下注清单 → outputs/system_b/系统B_下注清单.csv")
    print("  7. 双系统汇总清单 → outputs/combined/双系统汇总清单.csv")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
