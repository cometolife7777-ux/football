"""
tune_thresholds.py —— 基于回测结果自动搜索最优 S/A/B 分级阈值

用法：
python tune_thresholds.py                           # 全量调参
python tune_thresholds.py --league "世界杯"          # 只看某一联赛
python tune_thresholds.py --min-sample 200           # 最低样本量
python tune_thresholds.py --input outputs/backtest/signal_backtest_result.csv
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

BACKTEST_INPUT = "outputs/backtest/signal_backtest_result.csv"
BACKTEST_SCRIPT = "backtest_signal_rules.py"
OUTPUT_DIR = "outputs/backtest"
OUTPUT_CSV = f"{OUTPUT_DIR}/tuning_result.csv"


def ensure_backtest(input_path):
    """如不存在回测结果，调用 backtest_signal_rules.py 生成。"""
    if os.path.exists(input_path):
        return
    print(f"[提示] 未找到 {input_path}，尝试运行 {BACKTEST_SCRIPT} 先生成回测数据...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(script_dir, BACKTEST_SCRIPT)
    if not os.path.exists(script_path):
        print(f"[错误] 找不到 {BACKTEST_SCRIPT}，无法生成回测数据。")
        sys.exit(1)
    ret = subprocess.run([sys.executable, script_path, "--output", input_path],
                         cwd=script_dir)
    if ret.returncode != 0 or not os.path.exists(input_path):
        print(f"[错误] 回测脚本执行失败或未输出 {input_path}。")
        sys.exit(1)


def regrade(df, s_th, a_th, b_th):
    """按给定阈值对样本重新分级（S >= s_th, A >= a_th, B >= b_th, 其他 C）。"""
    probs = df["pred_prob"].to_numpy(dtype=float)
    grades = np.full(len(probs), "C", dtype=object)
    grades[probs >= b_th] = "B"
    grades[probs >= a_th] = "A"
    grades[probs >= s_th] = "S"
    return grades


def score_thresholds(df, s_th, a_th, b_th, min_sample=100):
    """对一组阈值计算统计指标。"""
    grades = regrade(df, s_th, a_th, b_th)
    is_red = df["is_red"].to_numpy()

    def stat(grade_val):
        mask = grades == grade_val
        n = int(mask.sum())
        hits = int(is_red[mask].sum()) if n > 0 else 0
        rate = (hits / n) if n > 0 else 0.0
        return n, hits, rate

    s_n, s_hits, s_rate = stat("S")
    a_n, a_hits, a_rate = stat("A")
    b_n, b_hits, b_rate = stat("B")
    c_n, c_hits, c_rate = stat("C")

    total_sab = s_n + a_n + b_n
    overall_rate = ((s_hits + a_hits + b_hits) / total_sab) if total_sab > 0 else 0.0
    expected_profit = (overall_rate - 0.5) * total_sab if total_sab > 0 else 0.0

    s_ratio = (s_n / total_sab) if total_sab > 0 else 0.0
    # 综合评分：S*0.5 + A*0.3 + B*0.2，要求 S 级占比 > 5%
    composite = s_rate * 0.5 + a_rate * 0.3 + b_rate * 0.2
    if s_ratio <= 0.05 or total_sab < min_sample:
        composite = 0.0  # 样本量不足或 S 占比不够，惩罚

    return {
        "s_th": round(s_th, 2),
        "a_th": round(a_th, 2),
        "b_th": round(b_th, 2),
        "s_count": s_n,
        "s_hit_rate": round(s_rate, 4),
        "a_count": a_n,
        "a_hit_rate": round(a_rate, 4),
        "b_count": b_n,
        "b_hit_rate": round(b_rate, 4),
        "c_count": c_n,
        "c_hit_rate": round(c_rate, 4),
        "total_sab": total_sab,
        "overall_hit_rate": round(overall_rate, 4),
        "expected_profit": round(expected_profit, 2),
        "s_ratio": round(s_ratio, 4),
        "composite_score": round(composite, 4),
    }


def grid_search(df, min_sample=100):
    """在 S/A/B 三维阈值空间上做网格搜索。"""
    s_range = np.arange(0.70, 0.95 + 1e-9, 0.01)
    a_range = np.arange(0.50, 0.80 + 1e-9, 0.01)
    b_range = np.arange(0.40, 0.60 + 1e-9, 0.01)

    total_combos = len(s_range) * len(a_range) * len(b_range)
    print(f"[调参] 网格搜索范围：S={len(s_range)} × A={len(a_range)} × B={len(b_range)} = {total_combos} 组")

    results = []
    count = 0
    for s in s_range:
        for a in a_range:
            if a >= s:
                continue
            for b in b_range:
                if b >= a:
                    continue
                row = score_thresholds(df, s, a, b, min_sample)
                results.append(row)
                count += 1
                if count % 5000 == 0:
                    print(f"  已评估 {count}/{total_combos} 组...")

    print(f"  完成：共 {count} 组有效阈值组合")
    return pd.DataFrame(results)


def ascii_bar(label, rate, width=40):
    filled = int(round(rate * width)) if rate > 0 else 0
    filled = min(filled, width)
    bar = "█" * filled + "░" * (width - filled)
    return f"  {label:<10} |{bar}| {rate:>7.2%}"


def print_text_report(result_df, source_df, league_filter, min_sample):
    total = len(source_df)
    hr = source_df["is_red"].mean() if total > 0 else 0

    print()
    print("=" * 72)
    print("🎯 S/A/B 阈值自动调优报告")
    print("=" * 72)
    print(f"样本总数：{total} | 整体主胜率：{hr:.2%}")
    print(f"联赛筛选：{league_filter or '全部'} | 最低样本量：{min_sample}")
    print(f"调参范围：S ∈ [0.70, 0.95]  A ∈ [0.50, 0.80]  B ∈ [0.40, 0.60] 步长 0.01")
    print()

    top = result_df.sort_values("composite_score", ascending=False).head(10).reset_index(drop=True)
    if top.empty:
        print("  ❌ 没有任何组合满足条件（请降低 --min-sample 或扩大数据）")
        return

    print("🏆 Top 10 推荐阈值（按综合评分 S*0.5 + A*0.3 + B*0.2 排序）")
    print("-" * 72)
    header = f"{'排名':>4} {'S阈值':>6} {'A阈值':>6} {'B阈值':>6} {'S命中':>7} {'A命中':>7} {'B命中':>7} {'SAB总':>6} {'综合':>6}"
    print(header)
    print("-" * 72)
    for i, r in top.iterrows():
        print(f"{i+1:>4} {r['s_th']:>6.2f} {r['a_th']:>6.2f} {r['b_th']:>6.2f} "
              f"{r['s_hit_rate']:>7.2%} {r['a_hit_rate']:>7.2%} {r['b_hit_rate']:>7.2%} "
              f"{r['total_sab']:>6} {r['composite_score']:>6.3f}")

    print()
    print("📊 Top 1 阈值下各等级命中率柱状图")
    print("-" * 72)
    best = top.iloc[0]
    print(f"  推荐阈值：S ≥ {best['s_th']:.2f}   A ≥ {best['a_th']:.2f}   B ≥ {best['b_th']:.2f}")
    print(ascii_bar("S级", best["s_hit_rate"]))
    print(ascii_bar("A级", best["a_hit_rate"]))
    print(ascii_bar("B级", best["b_hit_rate"]))
    print(ascii_bar("综合", best["overall_hit_rate"]))
    print()
    print(f"  样本分布：S={int(best['s_count'])} | A={int(best['a_count'])} | B={int(best['b_count'])} | 其他={int(best['c_count'])}")
    print(f"  期望净收益（代理）：{best['expected_profit']:.2f}   S占比：{best['s_ratio']:.2%}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="S/A/B 分级阈值自动调优")
    parser.add_argument("--input", default=BACKTEST_INPUT, help="回测结果 CSV 路径")
    parser.add_argument("--output", default=OUTPUT_CSV, help="调参结果输出 CSV 路径")
    parser.add_argument("--league", default=None, help="只看包含该关键字的联赛（如 世界杯）")
    parser.add_argument("--min-sample", type=int, default=100, help="总样本量下限")
    parser.add_argument("--top", type=int, default=50, help="CSV 中保留多少个高分组合")
    args = parser.parse_args()

    ensure_backtest(args.input)

    print(f"[加载] 回测数据：{args.input}")
    df = pd.read_csv(args.input, encoding="utf-8-sig")
    required = {"pred_prob", "is_red"}
    missing = required - set(df.columns)
    if missing:
        print(f"[错误] 缺少必要列：{missing}")
        sys.exit(1)

    if args.league:
        if "league" in df.columns:
            df = df[df["league"].astype(str).str.contains(args.league, case=False, na=False)].reset_index(drop=True)
        print(f"[筛选] 联赛包含 '{args.league}' 的样本：{len(df)}")

    if len(df) < args.min_sample:
        print(f"[警告] 样本量 {len(df)} 低于 --min-sample {args.min_sample}，仍继续")

    result_df = grid_search(df, min_sample=args.min_sample)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    top_n = result_df.sort_values("composite_score", ascending=False).head(args.top)
    top_n.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"[保存] 前 {len(top_n)} 名阈值组合 → {args.output}")

    print_text_report(result_df, df, args.league, args.min_sample)


if __name__ == "__main__":
    main()
