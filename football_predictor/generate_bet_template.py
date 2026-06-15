# -*- coding: utf-8 -*-
"""
===============================================================================
主胜策略 · 标准下注清单生成器
===============================================================================

用途：
    读取高级过滤后的下注清单：
        outputs/advanced_filtered_bets/高级过滤下注清单.csv

    生成一份更适合人工查看/导入表格的标准下注模板。

输出：
    outputs/bet_templates/标准下注清单.csv
===============================================================================
"""

import os

import pandas as pd


INPUT_FILE = "outputs/advanced_filtered_bets/高级过滤下注清单.csv"
OUTPUT_DIR = "outputs/bet_templates"
UNIT_BET = 20.0


def generate_bet_list(bet_df: pd.DataFrame, save_path: str = "bet_list.csv") -> pd.DataFrame:
    """生成统一版下注 & 复盘清单。"""
    required_cols = {
        "date", "league", "home_team", "away_team",
        "home_odds", "draw_odds", "away_odds",
        "pred_home_p", "edge",
    }
    missing = required_cols - set(bet_df.columns)
    if missing:
        raise ValueError(f"生成统一投注清单失败，缺少必要列：{missing}")

    output_df = pd.DataFrame()
    output_df["比赛日期"] = pd.to_datetime(bet_df["date"]).dt.strftime("%Y-%m-%d")
    output_df["联赛"] = bet_df["league"]
    output_df["主队"] = bet_df["home_team"]
    output_df["客队"] = bet_df["away_team"]
    output_df["推荐方向"] = "主胜"
    output_df["主胜赔率"] = bet_df["home_odds"]
    output_df["平局赔率"] = bet_df["draw_odds"]
    output_df["客胜赔率"] = bet_df["away_odds"]
    output_df["模型预测概率"] = bet_df["pred_home_p"]
    output_df["价值差(edge)"] = bet_df["edge"]

    if "implied_home_p" in bet_df.columns:
        output_df["庄家隐含主胜概率"] = bet_df["implied_home_p"]

    # 初始化风控 / 复盘字段。若上游已有风控结果，则直接带入。
    output_df["建议投注档位"] = bet_df["风控档位"] if "风控档位" in bet_df.columns else ""
    output_df["实际投注金额"] = bet_df["实际投注金额"] if "实际投注金额" in bet_df.columns else ""
    if "建议投注金额" in bet_df.columns:
        output_df["建议投注金额"] = bet_df["建议投注金额"]
    if "风控模式" in bet_df.columns:
        output_df["风控模式"] = bet_df["风控模式"]
    if "风控说明" in bet_df.columns:
        output_df["风控说明"] = bet_df["风控说明"]
    output_df["赛果"] = ""
    output_df["盈亏"] = ""
    output_df["失误原因"] = ""
    output_df["备注"] = ""
    output_df["投注时间"] = ""

    # 如果是历史回测数据，则额外带上赛后字段，方便复盘对照
    if "y_home_win" in bet_df.columns:
        output_df["回测是否命中"] = bet_df["y_home_win"].map({1: "命中", 0: "未命中"})
    if "profit" in bet_df.columns:
        output_df["回测盈亏"] = bet_df["profit"]

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    output_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"✅ 统一投注清单已生成：{save_path}")
    return output_df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到高级过滤下注清单：{INPUT_FILE}")
        print("请先运行：python advanced_filter_bets.py --esp-prob 0.55 --esp-edge 0.02")
        return

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"], encoding="utf-8-sig")

    if df.empty:
        print("❌ 高级过滤下注清单为空，无法生成模板")
        return

    required_cols = {
        "date", "league", "home_team", "away_team",
        "home_odds", "draw_odds", "away_odds",
        "pred_home_p", "implied_home_p",
        "edge", "y_home_win", "profit",
    }
    missing = required_cols - set(df.columns)
    if missing:
        print(f"❌ 输入文件缺少必要列：{missing}")
        return

    output_path = os.path.join(OUTPUT_DIR, "标准下注清单.csv")
    template = generate_bet_list(df, save_path=output_path)

    total_profit = float(df["profit"].sum())
    total_stake = len(template) * UNIT_BET
    roi = total_profit / total_stake if total_stake else 0.0
    win_rate = (df["y_home_win"] == 1).mean()

    print("=" * 70)
    print("📋 标准下注清单生成完成")
    print("=" * 70)
    print(f"下注笔数: {len(template)}")
    print(f"胜率: {win_rate:.2%}")
    print(f"总盈亏: {total_profit:.2f} 元")
    print(f"ROI: {roi:.2%}")
    print(f"💾 文件已保存：{output_path}")


if __name__ == "__main__":
    main()
