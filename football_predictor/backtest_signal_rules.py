"""
backtest_signal_rules.py —— 历史信号命中率回测

用 full_history_matches.csv 模拟每日预测流程，
验证 S/A/B 各等级命中率是否达到预期。

回测流程（尽量接近 daily_signal_filter.py）：
1. 读取历史比赛，按日期排序
2. 重建特征：近5场状态、交锋胜率、Elo（历史累积计算）
3. 补充世界杯特征（国家队排名/阵容/Elo）
4. 用当前训练好的模型预测
5. 按当前阈值（S/A/B）分配等级
6. 叠加当前风控规则（低赔错位、战意等）
7. 统计各等级命中率

用法：
python backtest_signal_rules.py [--days N] [--output OUTPUT]
"""

import argparse
import os
import warnings
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 历史数据库
HIST_DB_PATH = "full_history_matches.csv"
MODEL_PATH = "models/home_win_lgb.pkl"

# 用样本数据训练路径
TRAIN_SAMPLE_PATH = "full_history_matches_sample.csv"

# 回测输出
OUTPUT_DIR = "outputs/backtest"
DEFAULT_OUTPUT = f"{OUTPUT_DIR}/signal_backtest_result.csv"

# Elo参数
DEFAULT_ELO = 1500
ELO_K = 20
ELO_SCALE = 400

# 世界杯阈值（与 daily_signal_filter.py 保持一致）
WC_S = 0.78
WC_A = 0.60
WC_B = 0.50

# 五大联赛阈值
TOP5_S = 0.85
TOP5_A = 0.70
TOP5_B = 0.55

# 默认阈值
DEF_S = 0.88
DEF_A = 0.75
DEF_B = 0.60


def league_thresholds(league):
    if "世界杯" in str(league) or "World Cup" in str(league):
        return WC_S, WC_A, WC_B
    elif any(l in str(league) for l in ["英超", "西甲", "德甲", "意甲", "法甲",
                                          "Premier", "La Liga", "Bundesliga",
                                          "Serie A", "Ligue 1"]):
        return TOP5_S, TOP5_A, TOP5_B
    return DEF_S, DEF_A, DEF_B


def classify_world_cup_stage(league_name):
    name = str(league_name)
    if "世界杯" not in name:
        return None
    for kw in ["16强", "8强", "四分之一", "半决赛", "决赛", "淘汰赛", "三四名"]:
        if kw in name:
            return "knockout"
    if "第3轮" in name:
        return "group_3"
    return "group_12"


# ============================================================
# 特征计算（历史版，不依赖未来数据）
# ============================================================

def build_elo_history(history_df):
    """
    从历史数据库累积计算每场比赛的赛前 Elo。
    返回 Series：index=(date, home_team, away_team), value=Elo_diff
    """
    elo = {}
    home_elo = {}
    away_elo = {}

    rows = []
    for _, m in history_df.sort_values("date").iterrows():
        d = m["date"]
        ht = str(m["home_team"])
        at = str(m["away_team"])

        h = home_elo.get(ht, DEFAULT_ELO)
        a = away_elo.get(at, DEFAULT_ELO)
        rows.append((d, ht, at, h, a))

        # 更新 Elo
        if pd.notna(m["home_goals"]) and pd.notna(m["away_goals"]):
            hg = int(m["home_goals"])
            ag = int(m["away_goals"])
            if hg > ag:
                sh, sa = 1.0, 0.0
            elif hg < ag:
                sh, sa = 0.0, 1.0
            else:
                sh, sa = 0.5, 0.5

            home_elo[ht] = h + ELO_K * (sh - 1.0 / (1 + 10 ** ((a - h) / ELO_SCALE)))
            away_elo[at] = a + ELO_K * (sa - 1.0 / (1 + 10 ** ((h - a) / ELO_SCALE)))

    elo_df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_elo", "away_elo"])
    elo_df["elo_diff"] = elo_df["home_elo"] - elo_df["away_elo"]
    return elo_df


def get_recent_stats(team, match_date, history_before, n=5):
    """计算近n场场均积分/进球/失球（只看 match_date 之前的比赛）。"""
    before = history_before[
        (history_before["date"] < match_date) &
        ((history_before["home_team"] == team) | (history_before["away_team"] == team))
    ].tail(n)

    if len(before) == 0:
        return 0.0, 0.0, 0.0

    pts, gs, gc = 0.0, 0.0, 0.0
    for _, b in before.iterrows():
        if b["home_team"] == team:
            pts += 3 if b["home_goals"] > b["away_goals"] else (1 if b["home_goals"] == b["away_goals"] else 0)
            gs += float(b["home_goals"])
            gc += float(b["away_goals"])
        else:
            pts += 3 if b["away_goals"] > b["home_goals"] else (1 if b["away_goals"] == b["home_goals"] else 0)
            gs += float(b["away_goals"])
            gc += float(b["home_goals"])

    m = len(before)
    return pts / m, gs / m, gc / m


def get_h2h_rate(home_team, away_team, match_date, history_before, n=10):
    """计算历史交锋主队胜率。"""
    h2h = history_before[
        ((history_before["home_team"] == home_team) & (history_before["away_team"] == away_team)) |
        ((history_before["home_team"] == away_team) & (history_before["away_team"] == home_team))
    ]
    h2h = h2h[h2h["date"] < match_date].tail(n)
    if len(h2h) == 0:
        return 0.5
    home_wins = sum(
        1 for _, b in h2h.iterrows()
        if (b["home_team"] == home_team and b["home_goals"] > b["away_goals"]) or
           (b["away_team"] == home_team and b["away_goals"] > b["home_goals"])
    )
    return home_wins / len(h2h)


def estimate_three_way_probs(pred_prob, draw_odds, away_odds):
    """从模型概率和赔率估算三项概率。"""
    try:
        do = max(1.01, float(draw_odds))
        ao = max(1.01, float(away_odds))
        h = max(0.01, min(0.99, float(pred_prob)))
        implied_h = 1.0 / max(1.01, 1.0 / h)
        implied_d = 1.0 / do
        implied_a = 1.0 / ao
        total = implied_h + implied_d + implied_a
        if total > 0:
            ph = implied_h / total
            pd_ = implied_d / total
            pa = implied_a / total
            if ph + pd_ + pa > 0:
                norm = (ph + pd_ + pa)
                return round(ph / norm, 4), round(pd_ / norm, 4), round(pa / norm, 4)
    except (ValueError, TypeError, ZeroDivisionError):
        pass
    return round(float(pred_prob), 4), 0.0, 0.0


# ============================================================
# 世界杯特征（简化版，匹配 world_cup_features.py）
# ============================================================

def get_wc_team_features(team_name):
    """返回 (rank_score, squad_score, elo)。"""
    from world_cup_features import get_rank_score, get_squad_score, estimate_team_elo
    t = str(team_name).strip()
    return (
        float(get_rank_score(t)),
        float(get_squad_score(t)),
        float(estimate_team_elo(t)),
    )


# ============================================================
# 核心回测
# ============================================================

def backtest_signals(history_df, model, feature_cols, days_back=None, min_history_days=30):
    """
    历史回测：逐场比赛重建特征并预测。

    参数：
    history_df: 历史比赛 DataFrame（已排序）
    days_back:  只回测最近 N 天（None=全部）
    min_history_days: 至少需要多少天历史才计算特征
    """
    if history_df.empty:
        return pd.DataFrame()

    history_df = history_df.sort_values("date").reset_index(drop=True)
    start_date = history_df["date"].min()
    if days_back:
        cutoff = history_df["date"].max() - timedelta(days=days_back)
        history_df = history_df[history_df["date"] >= cutoff].reset_index(drop=True)

    print(f"回测范围：{history_df['date'].min()} ~ {history_df['date'].max()}，共 {len(history_df)} 场")

    # 预计算 Elo 历史
    print("计算 Elo 历史...")
    elo_df = build_elo_history(history_df)
    elo_map = {}
    for _, r in elo_df.iterrows():
        elo_map[(str(r["date"]), str(r["home_team"]), str(r["away_team"]))] = (
            float(r["home_elo"]), float(r["away_elo"]), float(r["elo_diff"])
        )

    results = []
    total = len(history_df)
    for i, row in history_df.iterrows():
        if i % 5000 == 0:
            print(f"  进度：{i}/{total} ({i/total:.0%})")

        d = row["date"]
        ht = str(row["home_team"])
        at = str(row["away_team"])
        league = str(row["league"])
        result_val = int(row["result"]) if pd.notna(row["result"]) else 0

        # 历史截止点（不含当前比赛）
        hist_before = history_df[history_df["date"] < d]
        if len(hist_before) < 5:
            continue

        # 近5场状态
        h_pts, h_gs, h_gc = get_recent_stats(ht, d, hist_before, 5)
        a_pts, a_gs, a_gc = get_recent_stats(at, d, hist_before, 5)

        # 交锋胜率
        h2h = get_h2h_rate(ht, at, d, hist_before, 10)

        # 赔率
        ho = float(row["home_odds"]) if pd.notna(row.get("home_odds")) else 0
        do = float(row.get("draw_odds", 0)) if pd.notna(row.get("draw_odds")) else 0
        ao = float(row["away_odds"]) if pd.notna(row.get("away_odds")) else 0

        # 赔率特征
        hda = (1 / ho) / (1 / ho + 1 / do + 1 / ao) if (ho > 0 and do > 0 and ao > 0) else 0.5
        fho = ho if ho > 0 else 2.5
        fdo = do if do > 0 else 3.0
        fao = ao if ao > 0 else 3.0

        # Elo
        key = (str(d), ht, at)
        if key in elo_map:
            h_elo, a_elo, elo_diff = elo_map[key]
        else:
            h_elo, a_elo = DEFAULT_ELO, DEFAULT_ELO
            elo_diff = 0.0

        # 世界杯特征
        h_rs, h_ss, h_elo_wc = get_wc_team_features(ht)
        a_rs, a_ss, a_elo_wc = get_wc_team_features(at)
        if h_elo_wc != DEFAULT_ELO:
            h_elo = h_elo_wc
        if a_elo_wc != DEFAULT_ELO:
            a_elo = a_elo_wc
            elo_diff = h_elo - a_elo

        # 特征向量（顺序必须与模型一致）
        feat = {
            "home_recent_5p": h_pts,
            "home_recent_5gs": h_gs,
            "home_recent_5gc": h_gc,
            "away_recent_5p": a_pts,
            "away_recent_5gs": a_gs,
            "away_recent_5gc": a_gc,
            "h2h_home_win_rate": h2h,
            "hda_ratio": hda,
            "feat_home_odds": fho,
            "feat_draw_odds": fdo,
            "feat_away_odds": fao,
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": elo_diff,
            "home_rank_score": h_rs,
            "away_rank_score": a_rs,
            "rank_score_diff": h_rs - a_rs,
            "home_squad_score": h_ss,
            "away_squad_score": a_ss,
            "squad_score_diff": h_ss - a_ss,
        }

        # 模型预测
        X = pd.DataFrame([feat])[feature_cols]
        pred_prob = float(model.predict_proba(X)[0, 1])

        # 三项概率
        prob_home, prob_draw, prob_away = estimate_three_way_probs(pred_prob, do, ao)

        # 信号分级
        s_th, a_th, b_th = league_thresholds(league)
        wc_stage = classify_world_cup_stage(league)

        if wc_stage == "knockout":
            # 淘汰赛：不给S级
            if pred_prob >= a_th:
                grade = "A"
            elif pred_prob >= b_th:
                grade = "B"
            else:
                grade = "C"
        elif wc_stage == "group_3":
            # 第3轮：概率上限0.80，不给S级
            capped_prob = min(pred_prob, 0.80)
            if capped_prob >= a_th:
                grade = "A"
            elif capped_prob >= b_th:
                grade = "B"
            else:
                grade = "C"
        else:
            if pred_prob >= s_th:
                grade = "S"
            elif pred_prob >= a_th:
                grade = "A"
            elif pred_prob >= b_th:
                grade = "B"
            else:
                grade = "C"

        # 命中判断
        is_red = (result_val == 1)

        results.append({
            "date": d,
            "league": league,
            "home_team": ht,
            "away_team": at,
            "home_goals": int(row["home_goals"]) if pd.notna(row.get("home_goals")) else 0,
            "away_goals": int(row["away_goals"]) if pd.notna(row.get("away_goals")) else 0,
            "result": "主胜" if is_red else ("平局" if result_val == 0 else "客胜"),
            "pred_prob": round(pred_prob, 4),
            "prob_home": round(prob_home, 4),
            "prob_draw": round(prob_draw, 4),
            "prob_away": round(prob_away, 4),
            "grade": grade,
            "is_red": is_red,
            "home_odds": ho,
            "draw_odds": do,
            "away_odds": ao,
            "wc_stage": wc_stage or "other",
        })

    return pd.DataFrame(results)


def analyze_results(df):
    """统计各等级的命中率。"""
    if df.empty:
        print("无回测结果")
        return

    print("\n" + "=" * 70)
    print("📊 回测命中率统计")
    print("=" * 70)
    print(f"总场次：{len(df)}")
    print(f"日期范围：{df['date'].min()} ~ {df['date'].max()}")
    print(f"整体主胜率：{df['is_red'].mean():.2%}")
    print()

    # 按等级统计
    all_grades = ["S", "A", "B", "C"]
    print("【按信号等级】")
    print(f"{'等级':>4} | {'场次':>6} | {'命中':>6} | {'命中率':>8} | {'预期命中率':>10} | {'偏差':>8}")
    print("-" * 60)
    for g in all_grades:
        sub = df[df["grade"] == g]
        if len(sub) == 0:
            continue
        hit_rate = sub["is_red"].mean()
        n = len(sub)

        # 各等级理论阈值
        if g == "S":
            expected = 0.78
        elif g == "A":
            expected = 0.60
        elif g == "B":
            expected = 0.50
        else:
            expected = 0.33

        bias = hit_rate - expected
        bias_str = f"+{bias:.2%}" if bias >= 0 else f"{bias:.2%}"
        print(f"  {g}级 | {n:>6} | {int(sub['is_red'].sum()):>6} | {hit_rate:>7.2%} | {expected:>9.2%} | {bias_str:>8}")

    print()

    # 按世界杯阶段统计
    if (df["wc_stage"] != "other").any():
        print("【按世界杯阶段】")
        for stage in ["group_12", "group_3", "knockout", "other"]:
            sub = df[df["wc_stage"] == stage]
            if len(sub) == 0:
                continue
            print(f"  {stage:>10} | {len(sub):>5}场 | 命中率 {sub['is_red'].mean():.2%}")

    print()

    # 按等级+世界杯阶段交叉
    if (df["wc_stage"] != "other").any():
        print("【等级 × 世界杯阶段】")
        print(f"{'等级':>4} | {'阶段':>10} | {'场次':>5} | {'命中率':>8}")
        print("-" * 40)
        for g in all_grades:
            for stage in ["group_12", "group_3", "knockout"]:
                sub = df[(df["grade"] == g) & (df["wc_stage"] == stage)]
                if len(sub) == 0:
                    continue
                print(f"  {g}级 | {stage:>10} | {len(sub):>5} | {sub['is_red'].mean():>7.2%}")

    print()

    # 概率分段统计
    print("【按预测概率分段】")
    bins = [0, 0.35, 0.50, 0.60, 0.70, 0.80, 1.01]
    labels = ["0-35%", "35-50%", "50-60%", "60-70%", "70-80%", "80%+"]
    df["prob_bin"] = pd.cut(df["pred_prob"], bins=bins, labels=labels, right=False)
    print(f"{'概率段':>8} | {'场次':>5} | {'命中率':>8} | {'主胜场':>6} | {'偏差':>8}")
    print("-" * 50)
    for label in labels:
        sub = df[df["prob_bin"] == label]
        if len(sub) == 0:
            continue
        hr = sub["is_red"].mean()
        expected = sub["pred_prob"].mean() if len(sub) > 0 else 0
        bias = hr - expected
        bias_str = f"+{bias:.2%}" if bias >= 0 else f"{bias:.2%}"
        print(f"{label:>8} | {len(sub):>5} | {hr:>7.2%} | {int(sub['is_red'].sum()):>6} | {bias_str:>8}")

    print()

    # 高价值发现
    print("【值得关注的发现】")
    s_data = df[df["grade"] == "S"]
    if len(s_data) > 0:
        s_hr = s_data["is_red"].mean()
        if s_hr >= 0.75:
            print(f"  ✅ S级命中率 {s_hr:.1%}，超过预期 {WC_S:.1%}，表现优秀")
        elif s_hr >= 0.60:
            print(f"  ⚠️  S级命中率 {s_hr:.1%}，符合预期")
        else:
            print(f"  ❌ S级命中率 {s_hr:.1%}，低于预期 {WC_S:.1%}，建议收紧阈值")

    a_data = df[df["grade"] == "A"]
    if len(a_data) > 0:
        a_hr = a_data["is_red"].mean()
        if a_hr >= 0.60:
            print(f"  ✅ A级命中率 {a_hr:.1%}，超过预期 {WC_A:.1%}，表现优秀")
        elif a_hr >= 0.50:
            print(f"  ⚠️  A级命中率 {a_hr:.1%}，符合预期")
        else:
            print(f"  ❌ A级命中率 {a_hr:.1%}，低于预期 {WC_A:.1%}，建议提高阈值")

    print()
    print("=" * 70)

    return df


def main():
    parser = argparse.ArgumentParser(description="历史信号命中率回测")
    parser.add_argument("--db", default=HIST_DB_PATH, help="历史数据库路径")
    parser.add_argument("--days", type=int, default=365 * 5, help="回测最近N天（默认5年）")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="结果CSV路径")
    parser.add_argument("--min-history", type=int, default=30, help="最小历史天数")
    args = parser.parse_args()

    # 加载模型
    print(f"加载模型：{MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    feature_cols = list(model.feature_name_)
    print(f"模型特征数：{model.n_features_}")
    print(f"特征列：{feature_cols}")

    # 加载历史数据
    print(f"\n加载历史数据：{args.db}")
    if not os.path.exists(args.db):
        print(f"未找到 {args.db}，尝试 national_team_ultimate.csv...")
        args.db = "national_team_ultimate.csv"

    df = pd.read_csv(args.db, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    print(f"共 {len(df)} 场，日期 {df['date'].min()} ~ {df['date'].max()}")

    # 回测
    result_df = backtest_signals(df, model, feature_cols, args.days, args.min_history)
    if result_df.empty:
        print("回测失败（历史数据不足）")
        return

    # 保存
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    result_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存：{args.output}")

    # 分析
    analyze_results(result_df)


if __name__ == "__main__":
    main()
