import pandas as pd
import joblib

MODEL_PATH = "models/home_win_lgb.pkl"
FIXTURE_FILE = "fixture_with_odds.csv"
FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds",
    "home_elo", "away_elo", "elo_diff"
]

model = joblib.load(MODEL_PATH)
df = pd.read_csv(FIXTURE_FILE, encoding="utf-8-sig")

features = []
for idx, row in df.iterrows():
    h = row["final_home_odds"]
    d = row["final_draw_odds"]
    a = row["final_away_odds"]
    hda_ratio = h / (d + a) if (d + a) > 0 else 0.5
    features.append({
        "home_recent_5p": 0,
        "home_recent_5gs": 0,
        "home_recent_5gc": 0,
        "away_recent_5p": 0,
        "away_recent_5gs": 0,
        "away_recent_5gc": 0,
        "h2h_home_win_rate": 0.5,
        "hda_ratio": round(hda_ratio, 4),
        "feat_home_odds": h,
        "feat_draw_odds": d,
        "feat_away_odds": a,
        "home_elo": 1500,
        "away_elo": 1500,
        "elo_diff": 0
    })

feat_df = pd.DataFrame(features)[FEATURE_COLS]
df["home_win_prob"] = model.predict_proba(feat_df)[:, 1]

rank_df = df.sort_values("home_win_prob", ascending=False)[
    ["date", "league", "home_team", "away_team", "final_home_odds", "final_draw_odds", "final_away_odds", "home_win_prob"]
]

print("  世界杯主胜概率TOP20（按模型预测排序）")
print("=" * 80)
for i, (_, row) in enumerate(rank_df.head(20).iterrows(), 1):
    print(f"#{i:2} | {row['home_team']:12} vs {row['away_team']:12} | 欧赔 {row['final_home_odds']:.2f}/{row['final_draw_odds']:.2f}/{row['final_away_odds']:.2f} | 主胜概率 {row['home_win_prob']:.2%}")

rank_df.to_csv("today_match_rank.csv", index=False, encoding="utf-8-sig")
print(f"\n  完整排序已保存到 today_match_rank.csv（共 {len(rank_df)} 场）")
