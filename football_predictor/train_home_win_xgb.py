"""
train_home_win_xgb.py —— LightGBM 主胜预测模型训练脚本

使用合并后的 matches.csv 数据，构建赛前特征，训练二分类模型预测主胜。
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import lightgbm as lgb
import warnings
import joblib

warnings.filterwarnings("ignore")

# --------------------------
# 1. 加载并清洗数据
# --------------------------
print("=" * 60)
print("📦 加载数据...")
df = pd.read_csv("data/raw/matches.csv")

# 日期处理
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 处理缺失值（仅1条，直接删除）
df = df.dropna()
print(f"数据清洗后: {len(df)} 条记录")

# --------------------------
# 2. 构建核心赛前特征
# --------------------------
def build_team_features(df):
    """构建球队近期状态和交锋历史特征"""
    # 主客场队列表
    teams = pd.concat([df["home_team"], df["away_team"]]).unique()
    team_stats = {}

    # 初始化球队状态
    for team in teams:
        team_stats[team] = {
            "recent_5_points": [],
            "recent_5_goals_scored": [],
            "recent_5_goals_conceded": []
        }

    features = []
    for idx, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]

        # 主队特征
        if len(team_stats[home]["recent_5_points"]) >= 5:
            home_5p = np.mean(team_stats[home]["recent_5_points"][-5:])
            home_5gs = np.mean(team_stats[home]["recent_5_goals_scored"][-5:])
            home_5gc = np.mean(team_stats[home]["recent_5_goals_conceded"][-5:])
        else:
            home_5p = home_5gs = home_5gc = 0

        # 客队特征
        if len(team_stats[away]["recent_5_points"]) >= 5:
            away_5p = np.mean(team_stats[away]["recent_5_points"][-5:])
            away_5gs = np.mean(team_stats[away]["recent_5_goals_scored"][-5:])
            away_5gc = np.mean(team_stats[away]["recent_5_goals_conceded"][-5:])
        else:
            away_5p = away_5gs = away_5gc = 0

        # 交锋历史特征（近3次交手）
        head_to_head = df[
            (((df["home_team"] == home) & (df["away_team"] == away)) |
            ((df["home_team"] == away) & (df["away_team"] == home))) &
            (df["date"] < date)
        ].tail(3)

        h2h_home_win_rate = 0
        if not head_to_head.empty:
            # 主队在交锋中获胜的次数
            h2h_home_win = ((head_to_head["home_team"] == home) & (head_to_head["result"] == 1)).sum()
            h2h_home_win += ((head_to_head["away_team"] == home) & (head_to_head["result"] == -1)).sum()
            h2h_home_win_rate = h2h_home_win / len(head_to_head)

        # 赔率衍生特征
        h = row["home_odds"]
        d = row["draw_odds"]
        a = row["away_odds"]
        hda_ratio = h / (d + a)  # 主胜赔率相对平客赔率之和的比值

        features.append({
            "home_recent_5p": home_5p,
            "home_recent_5gs": home_5gs,
            "home_recent_5gc": home_5gc,
            "away_recent_5p": away_5p,
            "away_recent_5gs": away_5gs,
            "away_recent_5gc": away_5gc,
            "h2h_home_win_rate": h2h_home_win_rate,
            "hda_ratio": hda_ratio,
            "feat_home_odds": h,
            "feat_draw_odds": d,
            "feat_away_odds": a
        })

        # 更新球队状态（用本场比赛结果）
        home_goals = row["home_goals"]
        away_goals = row["away_goals"]
        home_points = 3 if home_goals > away_goals else 1 if home_goals == away_goals else 0
        away_points = 3 if away_goals > home_goals else 1 if away_goals == home_goals else 0

        team_stats[home]["recent_5_points"].append(home_points)
        team_stats[home]["recent_5_goals_scored"].append(home_goals)
        team_stats[home]["recent_5_goals_conceded"].append(away_goals)

        team_stats[away]["recent_5_points"].append(away_points)
        team_stats[away]["recent_5_goals_scored"].append(away_goals)
        team_stats[away]["recent_5_goals_conceded"].append(home_goals)

    return pd.DataFrame(features)

print("\n" + "=" * 60)
print("🔧 构建特征...")
feature_df = build_team_features(df)
df = pd.concat([df.reset_index(drop=True), feature_df.reset_index(drop=True)], axis=1)
print(f"特征构建完成: {len(df)} 条, {len(df.columns)} 列")

# --------------------------
# 3. 时间序列划分（避免数据泄露）
# --------------------------
# 按时间切分：2015-2024训练，2025-2026测试
train_df = df[df["date"] < "2025-01-01"]
test_df = df[df["date"] >= "2025-01-01"]

print(f"\n训练集: {len(train_df)} 条 ({train_df['date'].min().strftime('%Y-%m-%d')} ~ {train_df['date'].max().strftime('%Y-%m-%d')})")
print(f"测试集: {len(test_df)} 条 ({test_df['date'].min().strftime('%Y-%m-%d')} ~ {test_df['date'].max().strftime('%Y-%m-%d')})")

# 特征列
FEATURE_COLS = [
    "home_recent_5p", "home_recent_5gs", "home_recent_5gc",
    "away_recent_5p", "away_recent_5gs", "away_recent_5gc",
    "h2h_home_win_rate", "hda_ratio",
    "feat_home_odds", "feat_draw_odds", "feat_away_odds"
]

# 目标变量：主胜为1，非主胜为0
train_df["home_win"] = (train_df["result"] == 1).astype(int)
test_df["home_win"] = (test_df["result"] == 1).astype(int)

X_train = train_df[FEATURE_COLS]
y_train = train_df["home_win"]
X_test = test_df[FEATURE_COLS]
y_test = test_df["home_win"]

# --------------------------
# 4. 训练模型（LightGBM）
# --------------------------
print("\n" + "=" * 60)
print("🚀 开始训练模型...")
model = lgb.LGBMClassifier(
    objective="binary",
    learning_rate=0.05,
    max_depth=6,
    n_estimators=200,
    random_state=42,
    verbose=-1
)

model.fit(X_train, y_train)
print("✅ 模型训练完成")

# --------------------------
# 5. 模型评估（含分区间命中率）
# --------------------------
# 预测概率
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

# 基础指标
print("\n" + "=" * 60)
print("📊 模型整体评估")
print("=" * 60)
auc = roc_auc_score(y_test, y_proba)
print(f"测试集 AUC: {auc:.4f}")
print(f"测试集整体准确率: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=["非主胜", "主胜"]))

# 分区间命中率评估
print("\n" + "=" * 60)
print("🎯 分概率区间命中率")
print("=" * 60)
bins = [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 1.0)]
for low, high in bins:
    mask = (y_proba >= low) & (y_proba < high)
    if mask.sum() == 0:
        continue
    hit_rate = y_test[mask].mean()  # 实际主胜率
    pred_rate = y_proba[mask].mean()  # 预测概率均值
    print(f"区间 [{low:.2f}, {high:.2f}) | 样本数: {mask.sum()} | 预测均值: {pred_rate:.3f} | 实际命中率: {hit_rate:.4f}")

# 特征重要性
print("\n" + "=" * 60)
print("📈 特征重要性排名")
print("=" * 60)
importance = pd.DataFrame({
    "feature": FEATURE_COLS,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)
print(importance.to_string(index=False))

# 保存模型
joblib.dump(model, "models/home_win_xgb.pkl")
print("\n✅ 模型已保存为 models/home_win_xgb.pkl")