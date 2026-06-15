"""
world_cup_full_backtest.py —— 世界杯预测系统综合回测打卡脚本

覆盖：
1. 胜平负命中率
2. 2.5球大小球命中率（需要实际总进球字段）
3. 让球玩法命中率（需要实际比分字段）
4. 风险标签对命中率的影响

说明：
- 当前赛果文件如果只有 actual_result / is_hit，脚本会正常计算胜平负。
- 大小球和让球模块需要 home_goals / away_goals 或 actual_total_goals 等赛果字段。
"""

from datetime import datetime
import os

import numpy as np
import pandas as pd


SIGNAL_FILE = "outputs/signals/daily_signals_report.csv"
RESULT_FILE = "outputs/stats/match_result.csv"
REPORT_TXT = "outputs/stats/world_cup_full_backtest_report.txt"
REPORT_CSV = "outputs/stats/world_cup_full_backtest_detail.csv"
DISCLAIMER = "⚠️ 本内容仅供娱乐交流，不构成任何投注建议，理性看待！"


RESULT_MAP = {
    "主胜": "H",
    "平局": "D",
    "客胜": "A",
    "H": "H",
    "D": "D",
    "A": "A",
    "home": "H",
    "draw": "D",
    "away": "A",
    "HOME": "H",
    "DRAW": "D",
    "AWAY": "A",
}


def _read_csv(path):
    """读取 CSV，兼容 utf-8-sig。"""
    return pd.read_csv(path, encoding="utf-8-sig")


def _normalize_result(value):
    """把中文/英文赛果统一为 H/D/A。"""
    if pd.isna(value):
        return np.nan
    return RESULT_MAP.get(str(value).strip(), np.nan)


def _pick_first_existing(df, candidates):
    """从候选列中选择第一个存在的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_data():
    """加载信号和赛果数据，并按日期、主队、客队合并。"""
    if not os.path.exists(SIGNAL_FILE):
        raise FileNotFoundError(f"信号文件不存在：{SIGNAL_FILE}")
    if not os.path.exists(RESULT_FILE):
        raise FileNotFoundError(f"结果文件不存在：{RESULT_FILE}")

    df_signals = _read_csv(SIGNAL_FILE)
    df_results = _read_csv(RESULT_FILE)

    required_keys = ["date", "home_team", "away_team"]
    missing_signal = [col for col in required_keys if col not in df_signals.columns]
    missing_result = [col for col in required_keys if col not in df_results.columns]
    if missing_signal:
        raise ValueError(f"信号文件缺少匹配字段：{missing_signal}")
    if missing_result:
        raise ValueError(f"赛果文件缺少匹配字段：{missing_result}")

    df_signals["date"] = df_signals["date"].astype(str).str[:10]
    df_results["date"] = df_results["date"].astype(str).str[:10]
    for col in ["home_team", "away_team"]:
        df_signals[col] = df_signals[col].astype(str).str.strip()
        df_results[col] = df_results[col].astype(str).str.strip()

    df_merged = pd.merge(
        df_signals,
        df_results,
        on=required_keys,
        how="inner",
        suffixes=("_signal", "_result"),
    )
    return df_merged


def calc_win_draw_loss_hit(df):
    """计算胜平负预测命中率。"""
    pred_col = _pick_first_existing(df, ["首选方向", "predict_side", "home_or_away", "selected_direction"])
    actual_col = _pick_first_existing(df, ["result", "actual_result", "赛果", "实际结果"])

    if pred_col is None:
        return {"error": "缺少胜平负预测字段：首选方向 / predict_side"}
    if actual_col is None:
        return {"error": "缺少胜平负赛果字段：result / actual_result"}

    df["predicted_result"] = df[pred_col].map(RESULT_MAP)
    df["actual_result_norm"] = df[actual_col].map(_normalize_result)
    df_valid = df.dropna(subset=["predicted_result", "actual_result_norm"]).copy()
    if df_valid.empty:
        return {"error": "胜平负预测和赛果无法匹配为 H/D/A"}

    df.loc[df_valid.index, "is_hwdl_hit"] = (
        df_valid["predicted_result"] == df_valid["actual_result_norm"]
    ).astype(int)

    total = len(df_valid)
    hit = int(df.loc[df_valid.index, "is_hwdl_hit"].sum())
    return {
        "total": total,
        "hit": hit,
        "rate": hit / total * 100 if total else 0.0,
    }


def calc_over_under_hit(df):
    """计算2.5球大小球命中率。"""
    over_col = _pick_first_existing(df, ["大球2.5概率", "over25_prob", "over_25_prob"])
    under_col = _pick_first_existing(df, ["小球2.5概率", "under25_prob", "under_25_prob"])
    total_col = _pick_first_existing(df, ["actual_total_goals", "total_goals"])

    if total_col is None:
        home_goals_col = _pick_first_existing(df, ["home_goals", "FTHG", "主队进球"])
        away_goals_col = _pick_first_existing(df, ["away_goals", "FTAG", "客队进球"])
        if home_goals_col and away_goals_col:
            df["actual_total_goals"] = pd.to_numeric(df[home_goals_col], errors="coerce") + pd.to_numeric(
                df[away_goals_col], errors="coerce"
            )
            total_col = "actual_total_goals"

    if over_col is None or under_col is None:
        return {"error": "缺少大小球预测字段：大球2.5概率 / 小球2.5概率"}
    if total_col is None:
        return {"error": "缺少大小球赛果字段：actual_total_goals 或 home_goals/away_goals"}

    df_valid = df.dropna(subset=[over_col, under_col, total_col]).copy()
    if df_valid.empty:
        return {"error": "大小球字段存在，但没有有效样本"}

    df_valid["predicted_over25"] = np.where(df_valid[over_col] > df_valid[under_col], "OVER", "UNDER")
    df_valid["actual_over25"] = np.where(pd.to_numeric(df_valid[total_col], errors="coerce") >= 3, "OVER", "UNDER")
    df_valid["is_ou_hit"] = (df_valid["predicted_over25"] == df_valid["actual_over25"]).astype(int)

    total = len(df_valid)
    hit = int(df_valid["is_ou_hit"].sum())
    return {
        "total": total,
        "hit": hit,
        "rate": hit / total * 100 if total else 0.0,
    }


def calc_handicap_hit(df, handicap=-0.5):
    """计算让球玩法命中率（默认主让0.5）。"""
    home_hc_col = _pick_first_existing(df, ["让主胜概率", "home_hc_prob", "handicap_home_prob"])
    away_hc_col = _pick_first_existing(df, ["让客胜概率", "away_hc_prob", "handicap_away_prob"])
    home_goals_col = _pick_first_existing(df, ["home_goals", "FTHG", "主队进球"])
    away_goals_col = _pick_first_existing(df, ["away_goals", "FTAG", "客队进球"])

    if home_hc_col is None or away_hc_col is None:
        return {"error": "缺少让球预测字段：让主胜概率 / 让客胜概率"}
    if home_goals_col is None or away_goals_col is None:
        return {"error": "缺少让球赛果字段：home_goals / away_goals"}

    df_valid = df.dropna(subset=[home_hc_col, away_hc_col, home_goals_col, away_goals_col]).copy()
    if df_valid.empty:
        return {"error": "让球字段存在，但没有有效样本"}

    df_valid["predicted_handicap"] = np.where(df_valid[home_hc_col] > df_valid[away_hc_col], "HOME_HC", "AWAY_HC")
    df_valid["net_goals"] = pd.to_numeric(df_valid[home_goals_col], errors="coerce") - pd.to_numeric(
        df_valid[away_goals_col], errors="coerce"
    )
    if handicap < 0:
        df_valid["actual_handicap"] = np.where(df_valid["net_goals"] > abs(handicap), "HOME_HC", "AWAY_HC")
    else:
        df_valid["actual_handicap"] = np.where(df_valid["net_goals"] + handicap > 0, "HOME_HC", "AWAY_HC")

    df_valid["is_hc_hit"] = (df_valid["predicted_handicap"] == df_valid["actual_handicap"]).astype(int)
    total = len(df_valid)
    hit = int(df_valid["is_hc_hit"].sum())
    return {
        "total": total,
        "hit": hit,
        "rate": hit / total * 100 if total else 0.0,
    }


def calc_risk_impact(df):
    """分析风险标签对胜平负命中率的影响。"""
    if "is_hwdl_hit" not in df.columns:
        return None
    risk_col = _pick_first_existing(df, ["风险标签", "risk_notes", "risk_advice", "风险建议"])
    if risk_col is None:
        return None

    valid = df.dropna(subset=["is_hwdl_hit"]).copy()
    if valid.empty:
        return None
    valid[risk_col] = valid[risk_col].fillna("无风险标签").replace("", "无风险标签")
    risk_groups = valid.groupby(risk_col)["is_hwdl_hit"].agg(["count", "mean"]).reset_index()
    risk_groups["mean"] = risk_groups["mean"] * 100
    risk_groups = risk_groups.rename(columns={risk_col: "风险标签"})
    return risk_groups


def build_report_lines(hwdl_stats, ou_stats, hc_stats, risk_impact):
    """构建回测报告文本。"""
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    lines.append("=" * 60)
    lines.append(f"📊 世界杯预测系统回测报告 | {date}")
    lines.append("=" * 60)

    lines.append("\n🏆 胜平负预测表现")
    if "error" not in hwdl_stats:
        lines.append(f"  总场次：{hwdl_stats['total']} 场")
        lines.append(f"  命中场次：{hwdl_stats['hit']} 场")
        lines.append(f"  命中率：{hwdl_stats['rate']:.1f}%")
    else:
        lines.append(f"  错误：{hwdl_stats['error']}")

    lines.append("\n⚽ 2.5球大小球表现")
    if "error" not in ou_stats:
        lines.append(f"  总场次：{ou_stats['total']} 场")
        lines.append(f"  命中场次：{ou_stats['hit']} 场")
        lines.append(f"  命中率：{ou_stats['rate']:.1f}%")
    else:
        lines.append(f"  数据不足：{ou_stats['error']}")

    lines.append("\n🎯 让球玩法表现（默认主让-0.5）")
    if "error" not in hc_stats:
        lines.append(f"  总场次：{hc_stats['total']} 场")
        lines.append(f"  命中场次：{hc_stats['hit']} 场")
        lines.append(f"  命中率：{hc_stats['rate']:.1f}%")
    else:
        lines.append(f"  数据不足：{hc_stats['error']}")

    if risk_impact is not None and not risk_impact.empty:
        lines.append("\n⚠️ 风险标签影响分析")
        for _, row in risk_impact.iterrows():
            label = str(row["风险标签"])[:80]
            lines.append(f"  {label}: 场次{int(row['count'])} | 命中率{row['mean']:.1f}%")

    lines.append("\n" + DISCLAIMER)
    lines.append("=" * 60)
    return lines


def print_and_save_report(lines, df):
    """打印并保存报告。"""
    os.makedirs(os.path.dirname(REPORT_TXT), exist_ok=True)
    text = "\n".join(lines)
    print(text)
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    df.to_csv(REPORT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ 回测报告已保存：{REPORT_TXT}")
    print(f"✅ 回测明细已保存：{REPORT_CSV}")


def main():
    try:
        df = load_data()
        if len(df) == 0:
            print("❌ 没有匹配的信号和结果数据")
            return

        hwdl_stats = calc_win_draw_loss_hit(df)
        ou_stats = calc_over_under_hit(df)
        hc_stats = calc_handicap_hit(df, handicap=-0.5)
        risk_impact = calc_risk_impact(df)

        lines = build_report_lines(hwdl_stats, ou_stats, hc_stats, risk_impact)
        print_and_save_report(lines, df)

    except Exception as exc:
        print(f"❌ 回测失败：{exc}")


if __name__ == "__main__":
    main()
