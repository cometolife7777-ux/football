import pandas as pd
import joblib
from datetime import datetime

MODEL_PATH = "models/home_win_lgb.pkl"
FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds",
    "home_elo", "away_elo", "elo_diff"
]


def single_match_test():
    print("=" * 60)
    print(" 模型单场预测验证")
    print("=" * 60)

    model = joblib.load(MODEL_PATH)
    print(f" 模型加载成功 | 特征数量: {model.n_features_}")
    print(f" 特征列表: {model.feature_name_}")
    print()

    test_feature = {
        "home_recent_5p": 2.2,
        "home_recent_5gs": 1.8,
        "home_recent_5gc": 0.9,
        "away_recent_5p": 1.4,
        "away_recent_5gs": 1.1,
        "away_recent_5gc": 1.6,
        "h2h_home_win_rate": 0.65,
        "hda_ratio": 0.42,
        "feat_home_odds": 2.10,
        "feat_draw_odds": 3.30,
        "feat_away_odds": 3.40,
        "home_elo": 1500,
        "away_elo": 1500,
        "elo_diff": 0
    }

    feat_df = pd.DataFrame([test_feature])[FEATURE_COLS]

    pred_proba = model.predict_proba(feat_df)
    prob_home = round(pred_proba[0, 1], 4)
    prob_away = round(pred_proba[0, 0], 4)
    prob_draw = round(1 - prob_home - prob_away, 4)

    print(" 单场模拟预测结果")
    print("-" * 50)
    print(f" 主队近期: 场均{test_feature['home_recent_5p']}分, 进{test_feature['home_recent_5gs']}丢{test_feature['home_recent_5gc']}")
    print(f" 客队近期: 场均{test_feature['away_recent_5p']}分, 进{test_feature['away_recent_5gs']}丢{test_feature['away_recent_5gc']}")
    print(f" H2H主队胜率: {test_feature['h2h_home_win_rate']:.0%}")
    print(f" 赔率: 主{test_feature['feat_home_odds']} / 平{test_feature['feat_draw_odds']} / 客{test_feature['feat_away_odds']}")
    print(f" hda_ratio: {test_feature['hda_ratio']}")
    print("-" * 50)
    print(f" 主胜概率: {prob_home:.2%}")
    print(f" 平局概率: {prob_draw:.2%}")
    print(f" 客胜概率: {prob_away:.2%}")
    print("-" * 50)

    if prob_home >= 0.85:
        level = "S级信号"
    elif prob_home >= 0.70:
        level = "A级信号"
    else:
        level = "无有效信号"
    print(f" 信号等级判定: {level}")
    print("=" * 60)
    print(" 生产代码兼容检查")

    feature_names_in_model = model.feature_name_
    if feature_names_in_model == FEATURE_COLS:
        print("  特征列顺序与 daily_signal_filter.py 完全一致")
    else:
        print(f"  警告: 特征列顺序不一致!")
        print(f"  模型: {feature_names_in_model}")
        print(f"  预期: {FEATURE_COLS}")
    print("=" * 60)


if __name__ == "__main__":
    single_match_test()
