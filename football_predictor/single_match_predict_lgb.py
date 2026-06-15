"""
single_match_predict_lgb.py —— LightGBM 主胜模型单场赛前预测

使用 models/home_win_lgb.pkl，对单场比赛输入赔率和近期状态后输出主胜概率与信号建议。
"""

import argparse
import joblib
import pandas as pd


MODEL_PATH = "models/home_win_lgb.pkl"

# 必须和 train_home_win_lgb.py 训练时保持一致
FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds",
    "home_elo", "away_elo", "elo_diff"
]


def build_single_match_features(
    home_odds: float,
    draw_odds: float,
    away_odds: float,
    home_recent_5p: float,
    home_recent_5gs: float,
    home_recent_5gc: float,
    away_recent_5p: float,
    away_recent_5gs: float,
    away_recent_5gc: float,
    h2h_home_win_rate: float = 0.5,
    home_elo: float = 1500,
    away_elo: float = 1500,
) -> pd.DataFrame:
    """构建单场比赛预测特征。"""
    hda_ratio = home_odds / (draw_odds + away_odds)
    elo_diff = home_elo - away_elo

    features = pd.DataFrame({
        "home_recent_5p": [home_recent_5p],
        "home_recent_5gs": [home_recent_5gs],
        "home_recent_5gc": [home_recent_5gc],
        "away_recent_5p": [away_recent_5p],
        "away_recent_5gs": [away_recent_5gs],
        "away_recent_5gc": [away_recent_5gc],
        "h2h_home_win_rate": [h2h_home_win_rate],
        "hda_ratio": [hda_ratio],
        "feat_home_odds": [home_odds],
        "feat_draw_odds": [draw_odds],
        "feat_away_odds": [away_odds],
        "home_elo": [home_elo],
        "away_elo": [away_elo],
        "elo_diff": [elo_diff],
    })

    return features[FEATURE_COLS]


def predict_home_win(features_df: pd.DataFrame, prob_threshold: float = 0.70) -> dict:
    """预测主胜概率并给出建议。"""
    model = joblib.load(MODEL_PATH)

    prob = float(model.predict_proba(features_df)[:, 1][0])
    pred = int(model.predict(features_df)[0])

    if prob >= prob_threshold:
        suggestion = "✅ 高置信信号，建议主胜"
    elif prob >= 0.65:
        suggestion = "⚠️ 中等置信，谨慎关注"
    else:
        suggestion = "❌ 低置信，不建议投注"

    return {
        "主胜概率": round(prob, 4),
        "预测结果": "主胜" if pred == 1 else "非主胜",
        "建议": suggestion,
    }


def run_example() -> None:
    """运行默认示例。"""
    features = build_single_match_features(
        home_odds=1.90,
        draw_odds=3.40,
        away_odds=3.80,
        home_recent_5p=2.2,
        home_recent_5gs=1.8,
        home_recent_5gc=0.6,
        away_recent_5p=1.0,
        away_recent_5gs=0.8,
        away_recent_5gc=1.6,
        h2h_home_win_rate=0.6,
        home_elo=1560,
        away_elo=1500,
    )
    result = predict_home_win(features)
    print_result(result)


def print_result(result: dict) -> None:
    """打印预测结果。"""
    print("===== 赛前预测结果 =====")
    print(f"主胜概率: {result['主胜概率']:.2%}")
    print(f"预测结果: {result['预测结果']}")
    print(f"投注建议: {result['建议']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 主胜模型单场预测")
    parser.add_argument("--home-odds", type=float, default=1.90, help="主胜赔率")
    parser.add_argument("--draw-odds", type=float, default=3.40, help="平局赔率")
    parser.add_argument("--away-odds", type=float, default=3.80, help="客胜赔率")
    parser.add_argument("--home-5p", type=float, default=2.2, help="主队近5场场均积分")
    parser.add_argument("--home-5gs", type=float, default=1.8, help="主队近5场场均进球")
    parser.add_argument("--home-5gc", type=float, default=0.6, help="主队近5场场均失球")
    parser.add_argument("--away-5p", type=float, default=1.0, help="客队近5场场均积分")
    parser.add_argument("--away-5gs", type=float, default=0.8, help="客队近5场场均进球")
    parser.add_argument("--away-5gc", type=float, default=1.6, help="客队近5场场均失球")
    parser.add_argument("--h2h", type=float, default=0.6, help="近3次交手主队胜率")
    parser.add_argument("--home-elo", type=float, default=1500, help="主队赛前 Elo")
    parser.add_argument("--away-elo", type=float, default=1500, help="客队赛前 Elo")
    parser.add_argument("--threshold", type=float, default=0.70, help="高置信信号阈值")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_single_match_features(
        home_odds=args.home_odds,
        draw_odds=args.draw_odds,
        away_odds=args.away_odds,
        home_recent_5p=args.home_5p,
        home_recent_5gs=args.home_5gs,
        home_recent_5gc=args.home_5gc,
        away_recent_5p=args.away_5p,
        away_recent_5gs=args.away_5gs,
        away_recent_5gc=args.away_5gc,
        h2h_home_win_rate=args.h2h,
        home_elo=args.home_elo,
        away_elo=args.away_elo,
    )
    result = predict_home_win(features, prob_threshold=args.threshold)
    print_result(result)


if __name__ == "__main__":
    main()
