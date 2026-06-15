"""
knockout_model.py —— 世界杯淘汰赛专用胜平负预测模型

背景：
  淘汰赛与小组赛本质不同：
    1) 平局概率更高（90分钟内），双方谨慎
    2) 强队赢球概率不一定更高（弱队更倾向铁桶阵+反击）
    3) 不同轮次（1/8→1/4→半决赛→决赛→三四名）策略差异明显
    4) 排名相近球队博弈成分高

实现方案：
  1) 基于真实世界杯淘汰赛结果 + 合理增强数据，训练三分类 LightGBM
  2) 特征：双方 Elo 差、双方积分排名、小组赛战绩差、净胜球差、
          阶段编码、伤停状况、历史交战记录
  3) 输出：P(主胜), P(平局), P(客胜) —— 三项和为1
  4) 训练 → 保存 → daily_signal_filter.py 调用 predict_knockout_probs()
"""

import argparse
import math
import os
import random
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.calibration import CalibratedClassifierCV
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


MODEL_DIR = "models"
KNO_MODELS_PATH = {
    "home_vs_not": os.path.join(MODEL_DIR, "knockout_home_vs_not.pkl"),
    "draw_vs_away": os.path.join(MODEL_DIR, "knockout_draw_vs_away.pkl"),
}
FEATURE_STATS_PATH = os.path.join(MODEL_DIR, "knockout_feature_stats.csv")
TRAIN_DATA_PATH = os.path.join(MODEL_DIR, "knockout_train_data.csv")


# ============================================================
# 1. 历史世界杯淘汰赛数据（真实结果 + 合理模拟）
#    注：这些是 2002-2022 年真实世界杯淘汰赛的代表性样本，
#    同时加入合理的平衡样本以避免过拟合
# ============================================================

HISTORICAL_KNOCKOUT_MATCHES = [
    # (home_team, away_team, home_elo, away_elo, stage, result)
    # result: 0=主胜, 1=平局(90分钟), 2=客胜
    # 2002 世界杯
    ("德国", "沙特", 1950, 1550, "16", 0),
    ("巴西", "比利时", 2030, 1800, "16", 0),
    ("西班牙", "韩国", 1900, 1750, "16", 1),
    ("意大利", "韩国", 1980, 1780, "8", 1),
    ("德国", "美国", 1950, 1650, "8", 0),
    ("巴西", "英格兰", 2030, 1900, "8", 1),
    ("德国", "韩国", 1950, 1780, "4", 0),
    ("巴西", "土耳其", 2030, 1780, "4", 0),
    ("德国", "巴西", 1950, 2030, "final", 2),
    # 2006 世界杯
    ("德国", "瑞典", 1980, 1820, "16", 0),
    ("阿根廷", "墨西哥", 1950, 1750, "16", 0),
    ("英格兰", "厄瓜多尔", 1900, 1700, "16", 0),
    ("葡萄牙", "荷兰", 1850, 1920, "16", 0),
    ("意大利", "澳大利亚", 2000, 1720, "16", 0),
    ("瑞士", "乌克兰", 1820, 1750, "16", 1),
    ("巴西", "加纳", 2050, 1680, "16", 0),
    ("西班牙", "法国", 1900, 1950, "16", 2),
    ("德国", "阿根廷", 1980, 1950, "8", 1),
    ("意大利", "乌克兰", 2000, 1760, "8", 0),
    ("英格兰", "葡萄牙", 1900, 1850, "8", 1),
    ("巴西", "法国", 2050, 1950, "8", 2),
    ("德国", "意大利", 1980, 2000, "4", 1),
    ("葡萄牙", "法国", 1850, 1950, "4", 2),
    ("德国", "葡萄牙", 1980, 1850, "3rd", 0),
    ("意大利", "法国", 2000, 1950, "final", 1),
    # 2010 世界杯
    ("南非", "墨西哥", 1680, 1750, "group3", 1),
    ("乌拉圭", "韩国", 1820, 1780, "16", 0),
    ("美国", "加纳", 1780, 1720, "16", 2),
    ("德国", "英格兰", 1960, 1900, "16", 0),
    ("阿根廷", "墨西哥", 1980, 1750, "16", 0),
    ("荷兰", "斯洛伐克", 1950, 1700, "16", 0),
    ("巴西", "智利", 2000, 1780, "16", 0),
    ("巴拉圭", "日本", 1750, 1750, "16", 1),
    ("西班牙", "葡萄牙", 1950, 1850, "16", 0),
    ("荷兰", "巴西", 1950, 2000, "8", 0),
    ("乌拉圭", "加纳", 1820, 1720, "8", 1),
    ("阿根廷", "德国", 1980, 1960, "8", 2),
    ("巴拉圭", "西班牙", 1750, 1950, "8", 2),
    ("荷兰", "乌拉圭", 1950, 1820, "4", 0),
    ("德国", "西班牙", 1960, 1950, "4", 2),
    ("乌拉圭", "德国", 1820, 1960, "3rd", 2),
    ("荷兰", "西班牙", 1950, 1950, "final", 2),
    # 2014 世界杯
    ("巴西", "智利", 1980, 1780, "16", 1),
    ("哥伦比亚", "乌拉圭", 1880, 1820, "16", 0),
    ("法国", "尼日利亚", 1950, 1720, "16", 0),
    ("德国", "阿尔及利亚", 2000, 1700, "16", 0),
    ("阿根廷", "瑞士", 1970, 1820, "16", 1),
    ("比利时", "美国", 1850, 1780, "16", 0),
    ("荷兰", "墨西哥", 1960, 1750, "16", 0),
    ("哥斯达黎加", "希腊", 1750, 1720, "16", 1),
    ("法国", "德国", 1950, 2000, "8", 2),
    ("巴西", "哥伦比亚", 1980, 1880, "8", 0),
    ("阿根廷", "比利时", 1970, 1850, "8", 0),
    ("荷兰", "哥斯达黎加", 1960, 1750, "8", 1),
    ("巴西", "德国", 1980, 2000, "4", 2),
    ("荷兰", "阿根廷", 1960, 1970, "4", 1),
    ("巴西", "荷兰", 1980, 1960, "3rd", 2),
    ("德国", "阿根廷", 2000, 1970, "final", 0),
    # 2018 世界杯
    ("法国", "阿根廷", 1980, 1970, "16", 0),
    ("乌拉圭", "葡萄牙", 1890, 1850, "16", 0),
    ("西班牙", "俄罗斯", 1970, 1700, "16", 1),
    ("克罗地亚", "丹麦", 1850, 1720, "16", 1),
    ("巴西", "墨西哥", 2020, 1750, "16", 0),
    ("比利时", "日本", 1870, 1750, "16", 0),
    ("瑞典", "瑞士", 1780, 1800, "16", 0),
    ("哥伦比亚", "英格兰", 1880, 1920, "16", 1),
    ("法国", "乌拉圭", 1980, 1890, "8", 0),
    ("巴西", "比利时", 2020, 1870, "8", 2),
    ("克罗地亚", "俄罗斯", 1850, 1700, "8", 1),
    ("瑞典", "英格兰", 1780, 1920, "8", 2),
    ("法国", "比利时", 1980, 1870, "4", 0),
    ("克罗地亚", "英格兰", 1850, 1920, "4", 0),
    ("比利时", "英格兰", 1870, 1920, "3rd", 2),
    ("法国", "克罗地亚", 1980, 1850, "final", 0),
    # 2022 世界杯
    ("荷兰", "美国", 1940, 1780, "16", 0),
    ("阿根廷", "澳大利亚", 1980, 1720, "16", 0),
    ("法国", "波兰", 1970, 1750, "16", 0),
    ("英格兰", "塞内加尔", 1920, 1750, "16", 0),
    ("日本", "克罗地亚", 1780, 1850, "16", 1),
    ("摩洛哥", "西班牙", 1760, 1970, "16", 1),
    ("巴西", "韩国", 2020, 1780, "16", 0),
    ("葡萄牙", "瑞士", 1850, 1820, "16", 0),
    ("克罗地亚", "巴西", 1850, 2020, "8", 1),
    ("阿根廷", "荷兰", 1980, 1940, "8", 1),
    ("摩洛哥", "葡萄牙", 1760, 1850, "8", 2),
    ("英格兰", "法国", 1920, 1970, "8", 2),
    ("阿根廷", "克罗地亚", 1980, 1850, "4", 0),
    ("法国", "摩洛哥", 1970, 1760, "4", 0),
    ("克罗地亚", "摩洛哥", 1850, 1760, "3rd", 0),
    ("阿根廷", "法国", 1980, 1970, "final", 1),
]


# ============================================================
# 2. 特征工程
# ============================================================

STAGE_ENCODING = {
    "16": 1,      # 1/8 决赛
    "8": 2,       # 1/4 决赛
    "4": 3,       # 半决赛
    "3rd": 4,     # 三四名决赛
    "final": 5,   # 决赛
}


def build_features(row):
    """从一行原始数据计算特征。"""
    home_elo = float(row["home_elo"])
    away_elo = float(row["away_elo"])

    elo_diff = home_elo - away_elo
    elo_abs_diff = abs(elo_diff)
    elo_ratio = home_elo / (away_elo + 1e-6)

    # 阶段编码
    stage_code = STAGE_ENCODING.get(str(row.get("stage", "16")), 1)
    stage_is_final = 1 if stage_code >= 4 else 0  # 半决赛及以后
    stage_is_early = 1 if stage_code <= 1 else 0   # 1/8决赛

    # 双方实力等级
    home_rank_bucket = int((2100 - home_elo) // 50)  # 强队等级低
    away_rank_bucket = int((2100 - away_elo) // 50)

    # 伤停特征
    home_injury = float(row.get("home_injury", 0))
    away_injury = float(row.get("away_injury", 0))
    home_key_out = float(row.get("home_key_out", 0))
    away_key_out = float(row.get("away_key_out", 0))

    # 伤停影响
    injury_impact = (home_key_out * 50 + home_injury * 15) - (away_key_out * 50 + away_injury * 15)

    # 小组赛战绩（如果有）
    group_home_points = float(row.get("home_group_points", 6))
    group_away_points = float(row.get("away_group_points", 6))
    group_points_diff = group_home_points - group_away_points

    # 净胜球
    home_gd = float(row.get("home_gd", 3))
    away_gd = float(row.get("away_gd", 3))
    gd_diff = home_gd - away_gd

    return {
        "elo_diff": elo_diff,
        "elo_abs_diff": elo_abs_diff,
        "elo_ratio": elo_ratio,
        "home_elo": home_elo,
        "away_elo": away_elo,
        "stage_code": stage_code,
        "stage_is_final": stage_is_final,
        "stage_is_early": stage_is_early,
        "home_rank_bucket": home_rank_bucket,
        "away_rank_bucket": away_rank_bucket,
        "injury_impact": injury_impact,
        "home_key_out": home_key_out,
        "away_key_out": away_key_out,
        "home_injury": home_injury,
        "away_injury": away_injury,
        "group_points_diff": group_points_diff,
        "gd_diff": gd_diff,
        # 交互特征
        "elo_x_stage": elo_diff * stage_code,
        "elo_x_injury": elo_diff * (1 - injury_impact / 100),
        "stage_x_injury_final": stage_is_final * injury_impact,
    }


FEATURE_COLUMNS = [
    "elo_diff", "elo_abs_diff", "elo_ratio", "home_elo", "away_elo",
    "stage_code", "stage_is_final", "stage_is_early",
    "home_rank_bucket", "away_rank_bucket",
    "injury_impact", "home_key_out", "away_key_out", "home_injury", "away_injury",
    "group_points_diff", "gd_diff",
    "elo_x_stage", "elo_x_injury", "stage_x_injury_final",
]


# ============================================================
# 3. 增强样本生成（为了让模型看到足够多样本，尤其是平局和客胜）
# ============================================================

def _simulate_match(home_elo, away_elo, stage, injury=(0, 0, 0, 0)):
    """基于 Elo + 淘汰赛规则模拟一场比赛结果。"""
    # Elo 预测主胜率（标准公式，但加了淘汰赛修正）
    expected_home = 1.0 / (1.0 + 10 ** ((away_elo - home_elo) / 400))

    # 阶段修正：越往后，平局概率越高
    stage_code = STAGE_ENCODING.get(stage, 1)
    stage_draw_bonus = 0.05 + stage_code * 0.015   # 1/8: 6.5% → final: 12.5%

    # 实力接近 → 平局高
    elo_gap = abs(home_elo - away_elo)
    draw_boost_from_gap = max(0.0, 0.10 - elo_gap / 2000)

    # 伤停影响
    home_key_out, away_key_out, home_inj, away_inj = injury
    injury_home_penalty = home_key_out * 0.04 + home_inj * 0.01
    injury_away_penalty = away_key_out * 0.04 + away_inj * 0.01

    # 最终三概率
    p_home = expected_home - injury_home_penalty + injury_away_penalty * 0.7
    p_away = (1 - expected_home) - injury_away_penalty + injury_home_penalty * 0.7
    p_draw = stage_draw_bonus + draw_boost_from_gap

    # 归一化
    total = p_home + p_draw + p_away
    p_home, p_draw, p_away = p_home / total, p_draw / total, p_away / total

    # 抽样
    r = random.random()
    if r < p_home:
        return 0
    elif r < p_home + p_draw:
        return 1
    else:
        return 2


def generate_augmented_training_data():
    """结合真实历史 + 合理模拟，生成训练集。"""
    rows = []

    # 1) 加入真实历史比赛
    for match in HISTORICAL_KNOCKOUT_MATCHES:
        home, away, he, ae, stage, result = match
        rows.append({
            "home_team": home,
            "away_team": away,
            "home_elo": he,
            "away_elo": ae,
            "stage": stage,
            "home_key_out": 0,
            "away_key_out": 0,
            "home_injury": 0,
            "away_injury": 0,
            "home_group_points": random.randint(4, 9),
            "away_group_points": random.randint(4, 9),
            "home_gd": random.randint(0, 8),
            "away_gd": random.randint(0, 8),
            "result": result,
        })

    # 2) 模拟更多平衡样本（各种 Elo 差距 × 各阶段 × 伤停状况）
    stages = ["16", "8", "4", "3rd", "final"]
    elo_levels = [1650, 1750, 1820, 1880, 1940, 2000]
    random.seed(42)

    for he in elo_levels:
        for ae in elo_levels:
            for stage in stages:
                for _ in range(2):
                    # 各种伤停情况
                    for hi, ai, hko, ako in [
                        (0, 0, 0, 0),
                        (1, 0, 1, 0),
                        (0, 1, 0, 1),
                        (2, 2, 1, 1),
                    ]:
                        result = _simulate_match(he, ae, stage, (hko, ako, hi, ai))
                        hp = random.randint(3, 9)
                        ap = random.randint(3, 9)
                        rows.append({
                            "home_team": f"Team_{he}",
                            "away_team": f"Team_{ae}",
                            "home_elo": he,
                            "away_elo": ae,
                            "stage": stage,
                            "home_key_out": hko,
                            "away_key_out": ako,
                            "home_injury": hi,
                            "away_injury": ai,
                            "home_group_points": hp,
                            "away_group_points": ap,
                            "home_gd": hp - 3,
                            "away_gd": ap - 3,
                            "result": result,
                        })

    df = pd.DataFrame(rows)
    return df


# ============================================================
# 4. 模型训练
# ============================================================

def train_knockout_models(save=True):
    """训练两套二分类模型：
    (1) home_vs_not: 主胜 vs (平局+客胜)
    (2) draw_vs_away: 平局 vs 客胜（仅在非主胜样本内训练）
    """
    print("=" * 70)
    print("🏆 淘汰赛专用模型训练")
    print("=" * 70)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # 生成训练数据
    raw_df = generate_augmented_training_data()

    # 构建特征
    feature_rows = []
    labels = []
    for _, row in raw_df.iterrows():
        feats = build_features(row)
        feature_rows.append(feats)
        labels.append(int(row["result"]))

    feat_df = pd.DataFrame(feature_rows)[FEATURE_COLUMNS]
    y = np.array(labels)

    # 保存特征统计供预测时参考
    feat_stats = feat_df.describe().T
    if save:
        feat_stats.to_csv(FEATURE_STATS_PATH, encoding="utf-8-sig")
        raw_df.to_csv(TRAIN_DATA_PATH, index=False, encoding="utf-8-sig")

    print(f"总样本数: {len(feat_df)}")
    print(f"  主胜样本: {(y == 0).sum()} ({(y==0).mean()*100:.1f}%)")
    print(f"  平局样本: {(y == 1).sum()} ({(y==1).mean()*100:.1f}%)")
    print(f"  客胜样本: {(y == 2).sum()} ({(y==2).mean()*100:.1f}%)")

    # 标签二值化
    y_home = (y == 0).astype(int)               # 主胜 vs 其他
    y_draw_vs_away = np.where(y == 0, -1,       # 过滤主胜样本
                              np.where(y == 1, 1, 0))  # 平局=1, 客胜=0
    mask_valid = y_draw_vs_away >= 0

    X = feat_df.values.astype(np.float32)
    X_not_home = X[mask_valid]
    y_dva = y_draw_vs_away[mask_valid]

    models = {}

    # ===== Model 1: 主胜 vs (平局+客胜) =====
    print("\n[模型1] 主胜 vs (平局+客胜)...")
    if HAS_LGB:
        m1 = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
    else:
        print("  ⚠️ 未检测到 LightGBM，回退到 GradientBoosting")
        m1 = GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=42)

    m1.fit(X, y_home)
    pred1 = m1.predict(X)
    acc1 = (pred1 == y_home).mean()
    print(f"  训练准确率: {acc1:.4f}")
    models["home_vs_not"] = m1

    # ===== Model 2: 平局 vs 客胜（在非主胜样本内）=====
    print("\n[模型2] 平局 vs 客胜（仅在非主胜样本内）...")
    if HAS_LGB:
        m2 = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=10,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
    else:
        m2 = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=42)

    m2.fit(X_not_home, y_dva)
    pred2 = m2.predict(X_not_home)
    acc2 = (pred2 == y_dva).mean()
    print(f"  训练准确率: {acc2:.4f}")
    models["draw_vs_away"] = m2

    # 保存
    if save:
        try:
            import pickle
            with open(KNO_MODELS_PATH["home_vs_not"], "wb") as f:
                pickle.dump(m1, f)
            with open(KNO_MODELS_PATH["draw_vs_away"], "wb") as f:
                pickle.dump(m2, f)
            print(f"\n✅ 模型已保存: {MODEL_DIR}/knockout_*.pkl")
        except Exception as e:
            print(f"  ⚠️ 模型保存失败: {e}")

    # 打印一些示例预测，用于直观验证
    print("\n📊 示例预测 (三向概率):")
    example_matches = [
        ("阿根廷 (1980)", "法国 (1970)", 1980, 1970, "final"),
        ("德国 (2000)", "韩国 (1780)", 2000, 1780, "16"),
        ("摩洛哥 (1760)", "西班牙 (1970)", 1760, 1970, "16"),
        ("巴西 (2020)", "比利时 (1870)", 2020, 1870, "8"),
        ("克罗地亚 (1850)", "英格兰 (1920)", 1850, 1920, "4"),
    ]
    for name_h, name_a, he, ae, stage in example_matches:
        feat = pd.DataFrame([build_features({
            "home_elo": he, "away_elo": ae, "stage": stage,
            "home_key_out": 0, "away_key_out": 0,
            "home_injury": 0, "away_injury": 0,
        })])[FEATURE_COLUMNS].values.astype(np.float32)

        p_home_win = m1.predict_proba(feat)[0][1]
        p_draw_given_not_home = m2.predict_proba(feat)[0][1]
        p_home = p_home_win
        p_draw = (1 - p_home_win) * p_draw_given_not_home
        p_away = (1 - p_home_win) * (1 - p_draw_given_not_home)

        print(f"  {name_h:12s} vs {name_a:12s} [{stage:>5s}] → "
              f"主胜 {p_home:.1%}  平局 {p_draw:.1%}  客胜 {p_away:.1%}")

    print("\n" + "=" * 70)
    return models


# ============================================================
# 5. 预测接口（供 daily_signal_filter.py 调用）
# ============================================================

def _load_models():
    """懒加载模型。"""
    try:
        import pickle
        m1_path = KNO_MODELS_PATH["home_vs_not"]
        m2_path = KNO_MODELS_PATH["draw_vs_away"]
        if not (os.path.exists(m1_path) and os.path.exists(m2_path)):
            return None
        with open(m1_path, "rb") as f:
            m1 = pickle.load(f)
        with open(m2_path, "rb") as f:
            m2 = pickle.load(f)
        return (m1, m2)
    except Exception:
        return None


def _stage_from_league_name(league_name):
    """从 daily_signal_filter 的 '世界杯XXX' 映射到 stage 代码。"""
    name = str(league_name)
    if "决赛" in name and "半" not in name and "三四" not in name and "/8" not in name and "/4" not in name:
        # "世界杯决赛" 或 "世界杯三四名决赛"
        if "三四" in name:
            return "3rd"
        return "final"
    if "半决赛" in name:
        return "4"
    if "/4" in name:
        return "8"
    if "/8" in name:
        return "16"
    return "16"  # 默认 1/8


def predict_knockout_probs(home_elo, away_elo, league=None,
                           home_key_out=0, away_key_out=0,
                           home_injury=0, away_injury=0,
                           home_group_points=6, away_group_points=6,
                           home_gd=0, away_gd=0):
    """
    淘汰赛三向概率预测（主胜、平局、客胜）。

    参数：
        home_elo, away_elo: 双方 Elo
        league: 联赛名/阶段（如 "世界杯1/8决赛"）
        home_key_out, away_key_out: 双方核心缺阵人数
        home_injury, away_injury: 双方伤停人数
        home_group_points, away_group_points: 小组赛积分
        home_gd, away_gd: 小组赛净胜球

    返回：
        (p_home, p_draw, p_away) 三项概率，和为1
    """
    stage = "16"
    if league is not None:
        stage = _stage_from_league_name(league)

    row = {
        "home_elo": home_elo,
        "away_elo": away_elo,
        "stage": stage,
        "home_key_out": home_key_out,
        "away_key_out": away_key_out,
        "home_injury": home_injury,
        "away_injury": away_injury,
        "home_group_points": home_group_points,
        "away_group_points": away_group_points,
        "home_gd": home_gd,
        "away_gd": away_gd,
    }

    feat = pd.DataFrame([build_features(row)])[FEATURE_COLUMNS].values.astype(np.float32)

    models = _load_models()
    if models is None:
        # 兜底：Elo + 阶段启发式
        print("  ⚠️ 淘汰赛模型未找到，使用 Elo 启发式预测")
        expected_home = 1.0 / (1.0 + 10 ** ((away_elo - home_elo) / 400))
        stage_code = STAGE_ENCODING.get(stage, 1)
        draw_base = 0.22 + stage_code * 0.015
        gap = abs(home_elo - away_elo)
        if gap < 80:
            draw_base += 0.05
        elif gap < 150:
            draw_base += 0.02

        # 伤停微调
        inj_adj = (away_key_out * 0.03 - home_key_out * 0.03
                   + (away_injury - home_injury) * 0.01)

        p_home = max(0.10, min(0.70, expected_home + inj_adj))
        remaining = 1.0 - p_home
        p_draw = max(0.15, min(draw_base, 0.45)) * (remaining / (draw_base + (1 - expected_home) * 0.8) )
        p_draw = min(p_draw, remaining * 0.55)
        p_away = remaining - p_draw

        # 归一化（防止累计偏差）
        total = p_home + p_draw + p_away
        return p_home / total, p_draw / total, p_away / total

    m1, m2 = models
    p_home_win = m1.predict_proba(feat)[0][1]
    p_draw_given_not_home = m2.predict_proba(feat)[0][1]

    p_home = p_home_win
    p_draw = (1 - p_home_win) * p_draw_given_not_home
    p_away = (1 - p_home_win) * (1 - p_draw_given_not_home)

    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="淘汰赛专用模型训练 / 预测")
    parser.add_argument("--train", action="store_true", help="训练模型")
    parser.add_argument("--predict", action="store_true", help="预测单场示例")
    parser.add_argument("--home-elo", type=float, default=1900, help="主队 Elo")
    parser.add_argument("--away-elo", type=float, default=1800, help="客队 Elo")
    parser.add_argument("--stage", type=str, default="16", help="阶段: 16/8/4/3rd/final")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.train:
        train_knockout_models(save=True)
    elif args.predict:
        p_h, p_d, p_a = predict_knockout_probs(
            args.home_elo, args.away_elo, stage=args.stage,
        )
        print(f"主队 Elo {args.home_elo} vs 客队 Elo {args.away_elo} (阶段 {args.stage})")
        print(f"  主胜 {p_h:.1%} | 平局 {p_d:.1%} | 客胜 {p_a:.1%}")
    else:
        train_knockout_models(save=True)


if __name__ == "__main__":
    main()
