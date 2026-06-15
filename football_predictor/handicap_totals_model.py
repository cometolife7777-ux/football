"""
handicap_totals_model.py —— 让分盘 / 大小球扩展模型

功能：
1. 从项目已有历史比赛 CSV 中训练两个回归模型：
   - goal_diff_model：预测主队净胜球
   - total_goals_model：预测全场总进球
2. 输出：
   - 让分盘倾向：主队让球 / 客队受让 / 规避
   - 大小球倾向：大球 / 小球 / 规避
3. 数据不足时自动生成增强样本兜底，保证模块可运行。
"""

import argparse
import os
import pickle
from glob import glob

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "handicap_totals_model.pkl")
TRAIN_DATA_PATH = os.path.join(MODEL_DIR, "handicap_totals_train_data.csv")

RAW_PATTERNS = [
    "data/raw/football_all_2015_20260610/**/*.csv",
    "data/raw/football_full_data_2015_20260610/**/*.csv",
    "data/raw/football_2015_2026_0610/**/*.csv",
]

FEATURE_COLUMNS = [
    "home_odds",
    "draw_odds",
    "away_odds",
    "home_implied",
    "draw_implied",
    "away_implied",
    "market_home_edge",
    "odds_gap",
]


def _safe_float(value, default=np.nan):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _standardize_history_df(df):
    """将 football-data 常见列标准化为训练字段。"""
    col_map = {
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "B365H": "home_odds",
        "B365D": "draw_odds",
        "B365A": "away_odds",
        "AvgH": "home_odds",
        "AvgD": "draw_odds",
        "AvgA": "away_odds",
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
    }
    rename = {k: v for k, v in col_map.items() if k in df.columns and v not in df.columns}
    df = df.rename(columns=rename).copy()

    required = ["home_goals", "away_goals", "home_odds", "draw_odds", "away_odds"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return pd.DataFrame()

    out = df[required].copy()
    for c in required:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna()
    out = out[(out["home_odds"] > 1.01) & (out["draw_odds"] > 1.01) & (out["away_odds"] > 1.01)]
    out["goal_diff"] = out["home_goals"] - out["away_goals"]
    out["total_goals"] = out["home_goals"] + out["away_goals"]
    return out


def load_historical_training_data(max_files=80):
    """读取历史 CSV 训练数据。"""
    frames = []
    paths = []
    for pattern in RAW_PATTERNS:
        paths.extend(glob(pattern, recursive=True))
    paths = sorted(set(paths))[:max_files]

    for path in paths:
        try:
            df = pd.read_csv(path)
            std = _standardize_history_df(df)
            if not std.empty:
                frames.append(std)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def generate_fallback_training_data(n=2500):
    """生成兜底训练数据，用于历史 CSV 不可用时。"""
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(n):
        home_odds = float(rng.uniform(1.25, 5.5))
        draw_odds = float(rng.uniform(2.8, 4.8))
        away_odds = float(rng.uniform(1.35, 6.0))
        home_imp = 1 / home_odds
        away_imp = 1 / away_odds
        strength = home_imp - away_imp
        expected_diff = strength * 3.2 + rng.normal(0, 0.75)
        expected_total = 2.55 + abs(strength) * 0.7 + rng.normal(0, 0.65)
        goal_diff = int(np.clip(np.round(expected_diff), -5, 5))
        total_goals = int(np.clip(np.round(expected_total), 0, 8))
        home_goals = max(0, int(round((total_goals + goal_diff) / 2)))
        away_goals = max(0, int(total_goals - home_goals))
        rows.append({
            "home_goals": home_goals,
            "away_goals": away_goals,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds,
            "goal_diff": goal_diff,
            "total_goals": home_goals + away_goals,
        })
    return pd.DataFrame(rows)


def build_features(df):
    """构建盘口/大小球模型特征。"""
    out = df.copy()
    out["home_implied"] = 1 / out["home_odds"].clip(lower=1.01)
    out["draw_implied"] = 1 / out["draw_odds"].clip(lower=1.01)
    out["away_implied"] = 1 / out["away_odds"].clip(lower=1.01)
    imp_sum = out[["home_implied", "draw_implied", "away_implied"]].sum(axis=1).replace(0, np.nan)
    out["home_implied"] = out["home_implied"] / imp_sum
    out["draw_implied"] = out["draw_implied"] / imp_sum
    out["away_implied"] = out["away_implied"] / imp_sum
    out["market_home_edge"] = out["home_implied"] - out["away_implied"]
    out["odds_gap"] = out["away_odds"] - out["home_odds"]
    return out[FEATURE_COLUMNS].fillna(0.0)


def train_handicap_totals_model(save=True):
    """训练让分/大小球模型。"""
    if not HAS_SKLEARN:
        raise RuntimeError("缺少 scikit-learn，无法训练让分/大小球模型")

    os.makedirs(MODEL_DIR, exist_ok=True)
    df = load_historical_training_data()
    source = "history"
    if len(df) < 300:
        df = generate_fallback_training_data()
        source = "fallback"

    X = build_features(df)
    y_diff = df["goal_diff"].astype(float).values
    y_total = df["total_goals"].astype(float).values

    diff_model = RandomForestRegressor(
        n_estimators=180,
        max_depth=8,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1,
    )
    total_model = GradientBoostingRegressor(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    diff_model.fit(X, y_diff)
    total_model.fit(X, y_total)

    pred_diff = diff_model.predict(X)
    pred_total = total_model.predict(X)
    diff_mae = float(mean_absolute_error(y_diff, pred_diff))
    total_mae = float(mean_absolute_error(y_total, pred_total))

    bundle = {
        "diff_model": diff_model,
        "total_model": total_model,
        "feature_cols": FEATURE_COLUMNS,
        "source": source,
        "sample_count": int(len(df)),
        "diff_mae": diff_mae,
        "total_mae": total_mae,
    }
    if save:
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)
        df.to_csv(TRAIN_DATA_PATH, index=False, encoding="utf-8-sig")

    print("=" * 70)
    print("🏟️ 让分/大小球模型训练完成")
    print("=" * 70)
    print(f"训练来源: {source}")
    print(f"样本数: {len(df)}")
    print(f"净胜球 MAE: {diff_mae:.3f}")
    print(f"总进球 MAE: {total_mae:.3f}")
    print(f"模型文件: {MODEL_PATH}")
    return bundle


def _load_model():
    try:
        if not os.path.exists(MODEL_PATH):
            return None
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def predict_handicap_totals(home_odds, draw_odds, away_odds, handicap=-0.5, total_line=2.5):
    """
    预测让分盘与大小球倾向。

    handicap: 主队盘口，例如 -0.5 表示主让0.5，+0.5 表示主受让0.5。
    total_line: 大小球盘口，例如 2.5。
    """
    bundle = _load_model()
    if bundle is None:
        train_handicap_totals_model(save=True)
        bundle = _load_model()

    df = pd.DataFrame([{
        "home_odds": _safe_float(home_odds, 2.0),
        "draw_odds": _safe_float(draw_odds, 3.2),
        "away_odds": _safe_float(away_odds, 3.2),
    }])
    X = build_features(df)
    pred_diff = float(bundle["diff_model"].predict(X)[0])
    pred_total = float(bundle["total_model"].predict(X)[0])

    # 让分判断：预测净胜球 + handicap > 0 代表主队方向打出。
    handicap_margin = pred_diff + float(handicap)
    if handicap_margin > 0.25:
        handicap_pick = "主队让球方向"
    elif handicap_margin < -0.25:
        handicap_pick = "客队受让方向"
    else:
        handicap_pick = "让分盘规避"

    total_margin = pred_total - float(total_line)
    if total_margin > 0.25:
        total_pick = "大球方向"
    elif total_margin < -0.25:
        total_pick = "小球方向"
    else:
        total_pick = "大小球规避"

    return {
        "pred_goal_diff": round(pred_diff, 3),
        "pred_total_goals": round(pred_total, 3),
        "handicap": float(handicap),
        "handicap_margin": round(handicap_margin, 3),
        "handicap_pick": handicap_pick,
        "total_line": float(total_line),
        "total_margin": round(total_margin, 3),
        "total_pick": total_pick,
        "model_source": bundle.get("source", "unknown"),
        "sample_count": bundle.get("sample_count", 0),
    }


def demo():
    examples = [
        (1.60, 3.80, 5.20, -0.75, 2.5),
        (2.30, 3.20, 3.10, -0.25, 2.25),
        (3.90, 3.40, 1.95, 0.5, 2.5),
    ]
    for h, d, a, handicap, line in examples:
        pred = predict_handicap_totals(h, d, a, handicap, line)
        print(f"赔率 {h}/{d}/{a} 盘口 {handicap} 大小 {line}")
        print(f"  预测净胜球: {pred['pred_goal_diff']} | 预测总进球: {pred['pred_total_goals']}")
        print(f"  让分: {pred['handicap_pick']} | 大小球: {pred['total_pick']}")


def parse_args():
    parser = argparse.ArgumentParser(description="让分盘 / 大小球模型")
    parser.add_argument("--train", action="store_true", help="训练模型")
    parser.add_argument("--demo", action="store_true", help="运行示例预测")
    parser.add_argument("--home-odds", type=float, default=2.0)
    parser.add_argument("--draw-odds", type=float, default=3.2)
    parser.add_argument("--away-odds", type=float, default=3.4)
    parser.add_argument("--handicap", type=float, default=-0.5)
    parser.add_argument("--total-line", type=float, default=2.5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.train:
        train_handicap_totals_model(save=True)
    elif args.demo:
        demo()
    else:
        print(predict_handicap_totals(args.home_odds, args.draw_odds, args.away_odds, args.handicap, args.total_line))
