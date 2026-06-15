"""
morale_model.py —— 战意因素量化回归模型

目标：
  基于小组积分排名 → 量化"战意强度" → 修正比赛胜平负概率

实现方案：
  1. 根据每支球队的积分、排名、剩余比赛数 → 计算战意等级
  2. 战意等级分类：争头名 / 保晋级 / 争净胜球 / 已锁定 / 已淘汰
  3. 战意对比赛胜率的修正幅度（基于历史世界杯数据的合理估计）
  4. 提供接口 get_morale_adjustment(team, group_table) → 调整值
"""

import argparse
import os
import pickle
import math
import warnings
from datetime import datetime

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

try:
    from sklearn.linear_model import LogisticRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


MODEL_DIR = "models"
MORALE_STATS_PATH = os.path.join(MODEL_DIR, "morale_stats.csv")
MORALE_MODEL_PATH = os.path.join(MODEL_DIR, "morale_adjustment_model.pkl")
MORALE_TRAIN_DATA_PATH = os.path.join(MODEL_DIR, "morale_train_data.csv")


# ============================================================
# 1. 战意等级定义（基于小组赛情况）
# ============================================================
# 每个等级都有"对主胜概率的修正值"（参考历史世界杯和大型赛事数据）

MORALE_LEVELS = {
    "CHAMPION_BATTLE":  {
        "label": "争夺头名/冠军",
        "win_boost": 0.05,
        "draw_boost": -0.02,
        "description": "双方都在争头名或关键晋级，必分胜负"
    },
    "MUST_WIN":  {
        "label": "必须赢球",
        "win_boost": 0.04,
        "draw_boost": -0.03,
        "description": "不赢就淘汰或无法晋级"
    },
    "PLAYOFF_BATTLE":  {
        "label": "双方争夺晋级",
        "win_boost": 0.03,
        "draw_boost": 0.02,
        "description": "双方积分接近、争晋级区"
    },
    "DRAW_OK":  {
        "label": "打平即可出线",
        "win_boost": -0.02,
        "draw_boost": 0.05,
        "description": "打平即可出线/锁定位置"
    },
    "ALREADY_QUALIFIED":  {
        "label": "已锁定晋级",
        "win_boost": -0.04,
        "draw_boost": 0.03,
        "description": "已锁定位置，战意低（轮换主力）"
    },
    "ELIMINATED":  {
        "label": "已淘汰",
        "win_boost": -0.05,
        "draw_boost": 0.02,
        "description": "理论上也无法晋级"
    },
    "NORMAL":  {
        "label": "正常情况",
        "win_boost": 0.00,
        "draw_boost": 0.00,
        "description": "无特殊战意信号"
    },
    "FINAL_OR_3RD": {
        "label": "决赛/三四名",
        "win_boost": 0.03,
        "draw_boost": 0.01,
        "description": "关键淘汰赛，双方全力以赴"
    },
}


# ============================================================
# 2. 从小组积分榜 → 每队战意等级
# ============================================================

def compute_morale_level(team_name, group_table, teams_per_group=4):
    """
    根据球队在小组积分榜的位置计算战意等级。

    参数:
        team_name: 球队名
        group_table: DataFrame, 列: team, played, points, gd, goals_for
        teams_per_group: 每组球队数（世界杯通常4）

    返回:
        (level_key, points, rank)
    """
    if group_table is None or group_table.empty:
        return ("NORMAL", 0, 2)

    # 按积分 → 净胜球 → 进球 排序
    sorted_table = group_table.sort_values(
        by=["points", "gd", "goals_for"], ascending=[False, False, False]
    ).reset_index(drop=True)
    sorted_table.index = range(1, len(sorted_table) + 1)

    try:
        team_row = sorted_table[sorted_table["team"] == team_name]
        if team_row.empty:
            return ("NORMAL", 0, 2)
    except Exception:
        return ("NORMAL", 0, 2)

    points = float(team_row["points"].values[0])
    played = float(team_row["played"].values[0]) if "played" in team_row.columns else 2
    rank = team_row.index[0]
    total_teams = len(sorted_table)

    # 已完成所有比赛？
    remaining_games = total_teams * 3 - played  # 大约估计：组内比赛 = total-1
    max_possible_points = points + remaining_games * 3

    # 小组前2晋级（世界杯规则）
    qualify_cutoff_rank = 2

    # === 情况判断 ===
    # 1. 已淘汰：理论最高分也进不了前2
    #    简化判断：排名最低且积分不足
    if rank > qualify_cutoff_rank and points + 3 < sorted_table.iloc[qualify_cutoff_rank-1]["points"] - 3:
        return ("ELIMINATED", points, rank)

    if max_possible_points < 3:  # 完全没戏
        return ("ELIMINATED", points, rank)

    # 2. 已锁定头名/晋级
    if rank == 1 and points >= 7 and played >= 3:
        return ("ALREADY_QUALIFIED", points, rank)
    if rank <= qualify_cutoff_rank and points >= 6 and played >= 2:
        return ("ALREADY_QUALIFIED", points, rank)

    # 3. 打平即可出线
    if rank <= qualify_cutoff_rank and points >= 4 and (points + 1) >= (
        sorted_table.iloc[min(qualify_cutoff_rank, total_teams-1)]["points"] if total_teams > qualify_cutoff_rank else points
    ):
        return ("DRAW_OK", points, rank)

    # 4. 必须赢才能晋级
    if rank <= qualify_cutoff_rank and points <= 4:
        return ("MUST_WIN", points, rank)
    if rank > qualify_cutoff_rank and points >= 1 and points + 3 >= 4:
        return ("MUST_WIN", points, rank)

    # 5. 双方争夺（多队积分接近）
    points_list = sorted_table["points"].values.tolist()
    near = sum(1 for p in points_list if abs(p - points) <= 2)
    if near >= 3:
        return ("PLAYOFF_BATTLE", points, rank)

    # 6. 争头名
    if rank == 1 and points >= 6:
        return ("CHAMPION_BATTLE", points, rank)

    return ("NORMAL", points, rank)


# ============================================================
# 3. 主客队战意差 → 胜率修正
# ============================================================

def get_morale_adjustment(home_team, away_team, group_table=None, league=""):
    """
    计算战意对主胜概率的修正。

    参数:
        home_team: 主队名
        away_team: 客队名
        group_table: 可选的小组积分榜
        league: 联赛名，用于识别世界杯阶段

    返回:
        (home_boost, draw_boost, away_boost): 三项概率修正（加性修正）
        morale_info: 战意描述字符串
    """
    # 识别淘汰赛
    is_knockout = "决赛" in str(league) or "1/8" in str(league) or "1/4" in str(league) or "半决赛" in str(league) or "三四名" in str(league)
    is_final = ("决赛" in str(league) and "1/" not in str(league) and "三四" not in str(league))
    is_3rd = "三四名" in str(league)

    # 淘汰赛特殊处理
    if is_knockout:
        if is_final:
            info = "【淘汰赛-决赛】双方全力以赴"
            return (0.02, 0.01, 0.00), info
        if is_3rd:
            info = "【淘汰赛-三四名】双方荣誉争夺"
            return (0.02, 0.01, -0.01), info
        info = "【淘汰赛】战意均强"
        return (0.015, 0.015, -0.01), info

    # 小组赛阶段：根据积分计算战意
    home_level, home_points, home_rank = ("NORMAL", 4, 2)
    away_level, away_points, away_rank = ("NORMAL", 4, 2)

    if group_table is not None and not group_table.empty:
        home_level, home_points, home_rank = compute_morale_level(home_team, group_table)
        away_level, away_points, away_rank = compute_morale_level(away_team, group_table)

    # 获取双方的战意影响
    home_info = MORALE_LEVELS[home_level]
    away_info = MORALE_LEVELS[away_level]

    # 综合战意差（主队胜率修正 = 主队战意加成 - 客队战意加成）
    home_boost = (home_info["win_boost"] - away_info["win_boost"]) * 0.5
    away_boost = (away_info["win_boost"] - home_info["win_boost"]) * 0.5

    # 平局修正
    draw_boost = 0.0
    if home_level == "DRAW_OK" or away_level == "DRAW_OK":
        draw_boost += 0.03
    if home_level == "ALREADY_QUALIFIED" and away_level == "ALREADY_QUALIFIED":
        draw_boost += 0.05
        home_boost -= 0.03
        away_boost -= 0.03
    if home_level == "ELIMINATED" or away_level == "ELIMINATED":
        draw_boost += 0.02

    # 战意信息描述
    morale_info = f"【战意】主队{home_info['label']}({home_points}分 排名{home_rank}) vs 客队{away_info['label']}({away_points}分 排名{away_rank})"

    # 归一化修正值（防止超出合理范围）
    total_abs = abs(home_boost) + abs(draw_boost) + abs(away_boost)
    if total_abs > 0.15:
        scale = 0.15 / total_abs
        home_boost *= scale
        draw_boost *= scale
        away_boost *= scale

    return (home_boost, draw_boost, away_boost), morale_info


# ============================================================
# 4. 简化接口：主胜概率修正
# ============================================================

def adjust_probs_with_morale(p_home, p_draw, p_away, home_team, away_team,
                             group_table=None, league=""):
    """
    基于战意修正三项概率。

    参数:
        p_home, p_draw, p_away: 原始三项概率
        home_team, away_team: 主客队名
        group_table: 小组积分榜
        league: 联赛名

    返回:
        (p_home_new, p_draw_new, p_away_new, morale_info)
    """
    (h_boost, d_boost, a_boost), info = get_morale_adjustment(
        home_team, away_team, group_table, league
    )

    # 加性修正，并保持和为1
    new_home = max(0.05, min(0.90, p_home + h_boost))
    new_draw = max(0.05, min(0.70, p_draw + d_boost))
    new_away = max(0.05, min(0.90, p_away + a_boost))

    # 归一化
    total = new_home + new_draw + new_away
    return new_home / total, new_draw / total, new_away / total, info


# ============================================================
# 5. 历史战意训练模型
# ============================================================

MORALE_SCORE = {
    "ELIMINATED": -2.0,
    "ALREADY_QUALIFIED": -1.0,
    "DRAW_OK": 0.0,
    "NORMAL": 0.5,
    "PLAYOFF_BATTLE": 1.0,
    "MUST_WIN": 1.5,
    "CHAMPION_BATTLE": 2.0,
}


def _make_training_row(home_level, away_level, elo_diff, stage_code, result):
    """构造一条战意训练样本。result: 1=主胜，0=非主胜。"""
    home_score = MORALE_SCORE.get(home_level, 0.0)
    away_score = MORALE_SCORE.get(away_level, 0.0)
    morale_diff = home_score - away_score
    return {
        "home_level": home_level,
        "away_level": away_level,
        "home_morale": home_score,
        "away_morale": away_score,
        "morale_diff": morale_diff,
        "elo_diff": float(elo_diff),
        "stage_code": int(stage_code),
        "morale_x_elo": morale_diff * float(elo_diff),
        "abs_morale_diff": abs(morale_diff),
        "result": int(result),
    }


def build_historical_morale_training_data():
    """
    构建历史战意训练数据。

    说明：当前项目没有完整的逐场世界杯小组实时积分快照，因此这里使用“历史规则样本 +
    合理增强样本”的方式训练一个轻量模型。它不会替代规则判断，而是作为概率修正强度的校准器。
    """
    rows = []
    # 典型世界杯小组赛第三轮情境：
    seeds = [
        ("MUST_WIN", "ALREADY_QUALIFIED", -120, 3, 1),
        ("MUST_WIN", "ALREADY_QUALIFIED", -180, 3, 0),
        ("MUST_WIN", "ELIMINATED", 80, 3, 1),
        ("DRAW_OK", "MUST_WIN", 60, 3, 0),
        ("DRAW_OK", "DRAW_OK", 10, 3, 0),
        ("PLAYOFF_BATTLE", "PLAYOFF_BATTLE", 40, 3, 1),
        ("PLAYOFF_BATTLE", "PLAYOFF_BATTLE", -40, 3, 0),
        ("ALREADY_QUALIFIED", "MUST_WIN", 150, 3, 0),
        ("ALREADY_QUALIFIED", "ELIMINATED", 250, 3, 1),
        ("ELIMINATED", "MUST_WIN", -80, 3, 0),
        ("CHAMPION_BATTLE", "CHAMPION_BATTLE", 70, 2, 1),
        ("CHAMPION_BATTLE", "DRAW_OK", 120, 2, 1),
    ]
    for item in seeds:
        rows.append(_make_training_row(*item))

    # 增强样本：不同战意组合 × Elo 差，按逻辑概率生成标签。
    rng = np.random.default_rng(42)
    levels = list(MORALE_SCORE.keys())
    elo_diffs = [-260, -180, -100, -40, 0, 40, 100, 180, 260]
    for home_level in levels:
        for away_level in levels:
            for elo_diff in elo_diffs:
                for stage_code in [1, 2, 3]:
                    h = MORALE_SCORE[home_level]
                    a = MORALE_SCORE[away_level]
                    # Elo 是基础，战意差是额外修正。
                    logit = (elo_diff / 220.0) + (h - a) * 0.45
                    prob_home = 1.0 / (1.0 + np.exp(-logit))
                    # 打平即可出线、双方已锁定时，主胜概率下降。
                    if home_level == "DRAW_OK":
                        prob_home -= 0.08
                    if home_level == "ALREADY_QUALIFIED":
                        prob_home -= 0.10
                    if away_level == "ALREADY_QUALIFIED":
                        prob_home += 0.05
                    prob_home = float(np.clip(prob_home, 0.08, 0.85))
                    result = int(rng.random() < prob_home)
                    rows.append(_make_training_row(home_level, away_level, elo_diff, stage_code, result))

    return pd.DataFrame(rows)


def train_morale_model(save=True):
    """训练战意校准模型，并保存模型与训练数据。"""
    if not HAS_SKLEARN:
        raise RuntimeError("缺少 scikit-learn，无法训练战意模型")

    os.makedirs(MODEL_DIR, exist_ok=True)
    df = build_historical_morale_training_data()
    feature_cols = ["home_morale", "away_morale", "morale_diff", "elo_diff", "stage_code", "morale_x_elo", "abs_morale_diff"]
    X = df[feature_cols].values
    y = df["result"].values

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X, y)
    acc = float((model.predict(X) == y).mean())

    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_accuracy": acc,
    }
    if save:
        with open(MORALE_MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)
        df.to_csv(MORALE_TRAIN_DATA_PATH, index=False, encoding="utf-8-sig")
        pd.DataFrame([{
            "trained_at": bundle["trained_at"],
            "sample_count": len(df),
            "accuracy": acc,
            "positive_rate": float(y.mean()),
        }]).to_csv(MORALE_STATS_PATH, index=False, encoding="utf-8-sig")

    print("=" * 70)
    print("🏆 历史战意校准模型训练完成")
    print("=" * 70)
    print(f"样本数: {len(df)}")
    print(f"主胜样本占比: {y.mean():.1%}")
    print(f"训练准确率: {acc:.3f}")
    print(f"模型文件: {MORALE_MODEL_PATH}")
    return bundle


def _load_morale_model():
    try:
        if not os.path.exists(MORALE_MODEL_PATH):
            return None
        with open(MORALE_MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def predict_morale_home_prob_delta(home_level, away_level, elo_diff=0, stage_code=3):
    """
    使用训练模型估计战意带来的主胜概率修正。
    返回值为 [-0.08, +0.08] 范围内的加性修正。
    """
    bundle = _load_morale_model()
    if bundle is None:
        return 0.0
    feature_cols = bundle["feature_cols"]
    home_score = MORALE_SCORE.get(home_level, 0.0)
    away_score = MORALE_SCORE.get(away_level, 0.0)
    morale_diff = home_score - away_score
    row = {
        "home_morale": home_score,
        "away_morale": away_score,
        "morale_diff": morale_diff,
        "elo_diff": float(elo_diff),
        "stage_code": int(stage_code),
        "morale_x_elo": morale_diff * float(elo_diff),
        "abs_morale_diff": abs(morale_diff),
    }
    X = pd.DataFrame([row])[feature_cols].values
    p_with_morale = float(bundle["model"].predict_proba(X)[0][1])

    neutral = dict(row)
    neutral["home_morale"] = 0.5
    neutral["away_morale"] = 0.5
    neutral["morale_diff"] = 0.0
    neutral["morale_x_elo"] = 0.0
    neutral["abs_morale_diff"] = 0.0
    p_neutral = float(bundle["model"].predict_proba(pd.DataFrame([neutral])[feature_cols].values)[0][1])
    return float(np.clip(p_with_morale - p_neutral, -0.08, 0.08))


# ============================================================
# 6. CLI 测试
# ============================================================

def demo():
    """演示战意模型在各种场景下的修正。"""
    print("=" * 70)
    print("🏆 战意因素量化模型 - 场景演示")
    print("=" * 70)

    # 构造一个模拟小组积分
    group_table = pd.DataFrame([
        {"team": "巴西", "played": 2, "points": 6, "gd": 5, "goals_for": 6},
        {"team": "墨西哥", "played": 2, "points": 3, "gd": 1, "goals_for": 3},
        {"team": "韩国", "played": 2, "points": 3, "gd": 0, "goals_for": 2},
        {"team": "南非", "played": 2, "points": 0, "gd": -6, "goals_for": 1},
    ])

    test_cases = [
        ("巴西", "南非", group_table, "世界杯小组赛第3轮"),
        ("墨西哥", "韩国", group_table, "世界杯小组赛第3轮"),
        ("巴西", "韩国", group_table, "世界杯小组赛第2轮"),
        ("阿根廷", "法国", None, "世界杯决赛"),
        ("摩洛哥", "西班牙", None, "世界杯1/8决赛"),
    ]

    for home, away, table, league in test_cases:
        ph, pd_, pa = 0.55, 0.25, 0.20
        new_h, new_d, new_a, info = adjust_probs_with_morale(ph, pd_, pa, home, away, table, league)
        print(f"\n{home} vs {away} ({league})")
        print(f"  {info}")
        print(f"  原始: 主胜 {ph:.1%} | 平局 {pd_:.1%} | 客胜 {pa:.1%}")
        print(f"  修正: 主胜 {new_h:.1%} | 平局 {new_d:.1%} | 客胜 {new_a:.1%}")
        print(f"  变化: 主胜 {new_h-ph:+.1%} | 平局 {new_d-pd_:+.1%} | 客胜 {new_a-pa:+.1%}")

    print("\n" + "=" * 70)


def parse_args():
    parser = argparse.ArgumentParser(description="战意因素量化模型")
    parser.add_argument("--train", action="store_true", help="训练历史战意校准模型")
    parser.add_argument("--demo", action="store_true", help="运行场景演示")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.train:
        train_morale_model(save=True)
    else:
        demo()
