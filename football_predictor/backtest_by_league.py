# -*- coding: utf-8 -*-
"""
===============================================================================
足球预测系统 · 按联赛回测脚本
===============================================================================
作者：你
用途：
    1) 用 main.py 里已经训练好的 LightGBM 模型，给每场比赛预测主胜/平局/客胜概率
    2) 按联赛分别跑回测（英超 / 西甲 / 德甲 / 意甲 / 法甲）
    3) 输出每个联赛的：投注笔数 / 胜率 / 总盈亏 / ROI / 最大回撤
    4) 画一张"按联赛的累计盈亏曲线图"

依赖：
    pandas, numpy, matplotlib, lightgbm  (main.py 已经装齐)

使用方法（只需一行）：
    python backtest_by_league.py

可选参数（跟 fetch_data.py 一样的风格）：
    python backtest_by_league.py --bet 20 --prob 0.55 --edge 0.03
    --bet   每注金额（默认 20 元）
    --prob  触发概率阈值：只有模型预测概率 > 这个值才考虑下注（默认 0.55）
    --edge  价值阈值：模型概率 - 庄家隐含概率 > 这个值才真正下注（默认 0.03）
    --mode  single=只下主胜 / full=主胜+平局+客胜都下（默认 single）

===============================================================================
"""
import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# —— 让脚本可以直接 import main.py ——
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import main as core
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


# ============================================================
# 1. 回测核心函数（按联赛）
# ============================================================
def backtest_one_league(df_league: pd.DataFrame,
                        league_name: str,
                        unit_bet: float,
                        prob_threshold: float,
                        edge_threshold: float,
                        mode: str) -> dict:
    """
    对单个联赛做回测。

    策略 A —— mode="single"（默认，简单直观）：
        只在"主胜"这一个结果上考虑下注
        条件 1：模型预测主胜概率  > prob_threshold  （例如 0.55 = 55%）
        条件 2：模型概率 - 庄家隐含概率 > edge_threshold  （例如 0.03 = 3%）
        两个条件都满足 → 下 unit_bet 元主胜
        命中 → 赢 unit_bet × (home_odds - 1)
        没中 → 亏 unit_bet

    策略 B —— mode="full"（更激进，三端都看）：
        对主胜/平局/客胜都按同样逻辑判断，有价值就下注
        同一场比赛可能下 1~3 笔

    返回统计字典（后续汇总用），并返回每笔下注的明细 DataFrame。
    """
    df = df_league.copy().sort_values("date").reset_index(drop=True)

    bets_rows = []  # 每场（可能多笔）下注的明细

    for _, row in df.iterrows():
        # 构造候选：(结果名, 模型概率, 庄家隐含概率, 赔率, 真实结果是否命中)
        if mode == "full":
            candidates = [
                ("home", row["pred_home_p"], row["implied_home_p"], row["home_odds"], row["result"] == 1),
                ("draw", row["pred_draw_p"], row["implied_draw_p"], row["draw_odds"], row["result"] == 0),
                ("away", row["pred_away_p"], row["implied_away_p"], row["away_odds"], row["result"] == -1),
            ]
        else:  # single
            candidates = [
                ("home", row["pred_home_p"], row["implied_home_p"], row["home_odds"], row["result"] == 1),
            ]

        for name, pred_p, implied_p, odds, hit in candidates:
            if pred_p > prob_threshold and (pred_p - implied_p) > edge_threshold:
                # 满足条件，下注
                if hit:
                    profit = unit_bet * (odds - 1.0)
                else:
                    profit = -unit_bet
                bets_rows.append({
                    "league": league_name,
                    "date": row["date"],
                    "home_team": row.get("home_team", ""),
                    "away_team": row.get("away_team", ""),
                    "bet_on": name,
                    "model_prob": float(pred_p),
                    "implied_prob": float(implied_p),
                    "odds": float(odds),
                    "hit": bool(hit),
                    "profit": float(profit),
                })

    if len(bets_rows) == 0:
        return {
            "league": league_name,
            "n_bets": 0,
            "win_rate": 0.0,
            "total_profit": 0.0,
            "total_stake": 0.0,
            "roi": 0.0,
            "max_drawdown": 0.0,
        }, pd.DataFrame()

    bets = pd.DataFrame(bets_rows).sort_values("date").reset_index(drop=True)
    bets["cumulative"] = bets["profit"].cumsum()

    # —— 统计 ——
    n_bets = len(bets)
    win_rate = (bets["hit"]).mean()
    total_profit = bets["profit"].sum()
    total_stake = n_bets * unit_bet
    roi = total_profit / max(total_stake, 1.0)

    # 最大回撤 = 历史最高点 - 当前累计盈亏 的最大值
    cumulative = bets["cumulative"].values
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = drawdown.max() if len(drawdown) > 0 else 0.0

    stats = {
        "league": league_name,
        "n_bets": n_bets,
        "win_rate": float(win_rate),
        "total_profit": float(total_profit),
        "total_stake": float(total_stake),
        "roi": float(roi),
        "max_drawdown": float(max_drawdown),
    }
    return stats, bets


# ============================================================
# 2. 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="按联赛回测：看每个联赛各赚各亏多少",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  python backtest_by_league.py\n"
               "  python backtest_by_league.py --bet 20 --prob 0.55 --edge 0.03\n"
               "  python backtest_by_league.py --mode full\n"
    )
    parser.add_argument("--bet", type=float, default=20.0, help="每注金额（默认 20 元）")
    parser.add_argument("--prob", type=float, default=0.55, help="触发概率阈值（默认 55%%）")
    parser.add_argument("--edge", type=float, default=0.03, help="价值阈值 - 模型概率-隐含概率（默认 3%%）")
    parser.add_argument("--mode", type=str, default="single", choices=["single", "full"],
                        help="single=只下主胜，full=主胜+平局+客胜都下（默认 single）")
    args = parser.parse_args()

    print("=" * 60)
    print(" 足球预测系统 · 按联赛回测")
    print(f"   每注金额  = {args.bet} 元")
    print(f"   概率阈值  = {args.prob:.1%}")
    print(f"   价值阈值  = {args.edge:.1%}")
    print(f"   下注模式  = {args.mode}  (single=只主胜, full=主胜/平局/客胜)")
    print("=" * 60)

    # —— 步骤 1：加载数据 + 走完整管线（算 Elo + 特征 + 训练模型 + 给每场预测概率）——
    df_raw = core.load_or_generate_data()
    print(f"\n[准备] 共 {len(df_raw)} 场比赛")

    # 1a) 打胜/平/负标签  1=主胜, 0=平局, -1=客胜
    df_labeled = core.add_result_label(df_raw)

    # 1b) 按日期算 Elo 评分
    elo_ratings, df_elo = core.compute_elo_ratings(df_labeled)

    # 1c) 做特征工程（Poisson 概率 + 赔率隐含概率）
    df_feats = core.build_features(df_elo)

    # 1d) 定义模型使用的特征列（和 main.py 训练时保持一致）
    feature_cols = [
        "home_elo", "away_elo", "elo_diff",
        "poisson_home_p", "poisson_draw_p", "poisson_away_p",
        "poisson_lambda_home", "poisson_lambda_away",
        "implied_home_p", "implied_draw_p", "implied_away_p", "overround",
        "home_odds", "draw_odds", "away_odds",
    ]

    # 1e) 训练 LightGBM + 给所有比赛预测概率
    model, metrics = core.train_lightgbm(df_feats, feature_cols)
    df_pred = core.predict_with_model(model, df_feats, feature_cols)
    # 现在 df_pred 里有：league, date, home_team, away_team, result,
    # home_odds, draw_odds, away_odds,
    # implied_home_p, implied_draw_p, implied_away_p,
    # pred_home_p, pred_draw_p, pred_away_p

    # —— 步骤 2：按联赛分别跑回测 ——
    leagues = sorted(df_pred["league"].dropna().unique().tolist())
    print(f"\n[准备] 检测到 {len(leagues)} 个联赛: {leagues}")

    all_stats = []
    all_bets_list = []

    for lg in leagues:
        df_league = df_pred[df_pred["league"] == lg]
        stats, bets = backtest_one_league(
            df_league,
            league_name=lg,
            unit_bet=args.bet,
            prob_threshold=args.prob,
            edge_threshold=args.edge,
            mode=args.mode,
        )
        all_stats.append(stats)
        all_bets_list.append(bets)

        # —— 打印单联赛摘要 ——
        print(f"\n{'='*40}")
        print(f" 联赛: {stats['league']}")
        print(f" 投注笔数: {stats['n_bets']}")
        print(f" 胜率    : {stats['win_rate']:.1%}")
        print(f" 总盈亏  : {stats['total_profit']:.0f} 元")
        print(f" 投入本金: {stats['total_stake']:.0f} 元")
        print(f" ROI     : {stats['roi']:.1%}")
        print(f" 最大回撤: {stats['max_drawdown']:.0f} 元")
        print(f"{'='*40}")

    # —— 步骤 3：整体汇总 ——
    stats_df = pd.DataFrame(all_stats)
    total_bets = stats_df["n_bets"].sum()
    total_profit = stats_df["total_profit"].sum()
    total_stake = stats_df["total_stake"].sum()
    overall_roi = total_profit / max(total_stake, 1.0)

    print("\n" + "=" * 60)
    print(" 📊 整体汇总（所有联赛合计）")
    print("=" * 60)
    print(stats_df.to_string(index=False,
                             formatters={
                                 "win_rate": "{:.1%}".format,
                                 "total_profit": "{:>8.0f}".format,
                                 "total_stake": "{:>8.0f}".format,
                                 "roi": "{:.1%}".format,
                                 "max_drawdown": "{:>8.0f}".format,
                                 "n_bets": "{:>5}".format,
                             }))
    print("-" * 60)
    print(f" 总投注笔数  : {total_bets}")
    print(f" 总盈亏      : {total_profit:.0f} 元")
    print(f" 总投入本金  : {total_stake:.0f} 元")
    print(f" 整体 ROI    : {overall_roi:.1%}")
    print("=" * 60)

    # —— 步骤 4：保存明细 & 画图 ——
    out_dir = PROJECT_ROOT / "outputs" / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / f"league_summary_bet{int(args.bet)}_prob{int(args.prob*100)}_edge{int(args.edge*100)}_{args.mode}.csv"
    detail_path = out_dir / f"league_detail_bet{int(args.bet)}_prob{int(args.prob*100)}_edge{int(args.edge*100)}_{args.mode}.csv"

    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    if len(all_bets_list) > 0:
        pd.concat(all_bets_list, ignore_index=True).to_csv(detail_path, index=False, encoding="utf-8-sig")
        print(f"\n[保存] 联赛汇总: {stats_path}")
        print(f"[保存] 每笔下注明细: {detail_path}")

    # 画图：一张图叠所有联赛的累计盈亏曲线
    if HAS_MATPLOTLIB and len(all_bets_list) > 0:
        plt.figure(figsize=(11, 5))
        all_detail = pd.concat([b for b in all_bets_list if len(b) > 0], ignore_index=True)
        for lg in leagues:
            subset = all_detail[all_detail["league"] == lg].sort_values("date")
            if len(subset) > 0:
                cum = subset["profit"].cumsum().values
                plt.plot(cum, linewidth=1.5, label=f"{lg} ({subset['profit'].sum():.0f}元)")
        plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        plt.xlabel("下注序号（按时间）")
        plt.ylabel("累计盈亏（元）")
        plt.title("按联赛累计盈亏曲线")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        fig_path = PROJECT_ROOT / "outputs" / "figures" / f"league_pnl_bet{int(args.bet)}_prob{int(args.prob*100)}_edge{int(args.edge*100)}_{args.mode}.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=120)
        plt.close()
        print(f"[保存] 累计盈亏曲线图: {fig_path}")

    print("\n✅ 完成！")


if __name__ == "__main__":
    main()
