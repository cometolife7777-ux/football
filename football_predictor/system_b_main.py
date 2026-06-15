# -*- coding: utf-8 -*-
"""
系统B · 唯一启动入口

职责：
    1. 读取系统A输出的模型信号明细
    2. 执行系统B规则过滤
    3. 执行分级风控与单日上限控制
    4. 生成统一格式下注清单
    5. 执行系统B多维度回测

运行方式：
    python system_b_main.py

也可以指定输入 / 输出：
    python system_b_main.py --input outputs/home_win_model_selected/回测明细.csv --output outputs/system_b/系统B_下注清单.csv
"""

import argparse
import os

import pandas as pd

from backtest_utils import system_b_extended_backtest
from filter_logic import filter_by_systemA_signal
from generate_bet_template import generate_bet_list
from risk_controller import apply_risk_control, get_current_daily_stats
from rule_config import ACTIVE_MODE, RULE_SWITCH, SIGNAL_CONFIG


DEFAULT_INPUT = "outputs/home_win_model_selected/回测明细.csv"
DEFAULT_OUTPUT = "outputs/system_b/系统B_下注清单.csv"


def main():
    parser = argparse.ArgumentParser(description="系统B唯一启动入口")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="系统A输出的模型信号明细 CSV")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="系统B统一下注清单输出路径")
    args = parser.parse_args()

    print("=" * 70)
    print("🚦 系统B启动：规则驱动信号筛选")
    print("=" * 70)
    print(f"读取系统A信号文件：{args.input}")
    print(f"当前模式：{ACTIVE_MODE} / {SIGNAL_CONFIG.get('mode_name', '未命名模式')}")
    print(f"模式说明：{SIGNAL_CONFIG.get('description', '')}")
    print(f"规则开关：{RULE_SWITCH}")
    print(f"当前核心联赛：{SIGNAL_CONFIG['league']}")
    print(
        "核心规则："
        f"pred_home_p >= {SIGNAL_CONFIG['prob_thresh']:.0%}, "
        f"edge >= {SIGNAL_CONFIG['edge_thresh']:.1%}, "
        f"home_odds [{SIGNAL_CONFIG['odds_min']}, {SIGNAL_CONFIG['odds_max']}]"
    )

    if not os.path.exists(args.input):
        print(f"❌ 找不到系统A输出明细：{args.input}")
        print("请先运行：python home_win_model_selected.py --prob 0.60 --edge 0.05 --bet 20")
        return

    # 1. 读取系统A输出的模型信号文件
    signal_df = pd.read_csv(args.input, parse_dates=["date"], encoding="utf-8-sig")
    print(f"读取到 {len(signal_df)} 条原始信号")

    # 2. 执行规则过滤
    print(f"\n=== 执行系统B规则过滤（模式: {ACTIVE_MODE}） ===")
    target_df = filter_by_systemA_signal(signal_df)
    print(f"规则过滤后场次: {len(target_df)}")
    if len(target_df) == 0:
        print("⚠️  暂无符合规则的赛事")
        return

    # 3. 执行分级风控与单日上限控制
    print("\n=== 执行分级风控过滤 ===")
    daily_stats = get_current_daily_stats()
    filtered_df, risk_report = apply_risk_control(
        target_df,
        active_mode=ACTIVE_MODE,
        current_daily_stats=daily_stats,
    )

    print(f"风控模式: {risk_report['mode']}")
    print(f"原始场次: {risk_report['original_count']}")
    print(f"过滤后场次: {risk_report['filtered_count']}")
    print(f"单日上限: {risk_report['max_daily_bets']}")
    print(f"今日已用额度: {risk_report['used_bets']}")
    if risk_report["reasons"]:
        print("过滤原因:", risk_report["reasons"])

    if len(filtered_df) == 0:
        print("\n⚠️  风控过滤后无有效场次，未生成清单")
        return

    # 4. 生成统一格式下注清单（和系统A共用一套模板）
    generate_bet_list(filtered_df, save_path=args.output)

    # 5. 执行多维度回测
    print("\n=== 执行系统B回测统计 ===")
    system_b_extended_backtest(filtered_df)
    print("\n✅ 系统B执行完成")
    print(f"💾 系统B下注清单已保存：{args.output}")


if __name__ == "__main__":
    main()
