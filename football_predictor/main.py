# -*- coding: utf-8 -*-
"""
================================================================================
 足球比赛预测系统 MVP (Football Match Prediction MVP)
--------------------------------------------------------------------------------
 作者说明：这是一个给"编程小白"看的完整可运行最小可行系统（MVP）
 功能模块：
     ① Elo 评分     —— 用历史战绩给每支球队打"实力分"
     ② Poisson 分布 —— 用进球率估算各种比分的概率
     ③ LightGBM     —— 机器学习模型，综合特征预测胜/平/负
     ④ 赔率换算     —— 把庄家赔率转成"隐含概率"，与我们的预测对比
     ⑤ 回测 (Backtest) —— 在历史数据上模拟下注，看能不能赚钱

 小白阅读提示：
     - 每个函数上面都有三双引号长注释，讲这个函数做什么、输入输出是什么
     - 脚本末尾的 if __name__ == "__main__": 是"主程序入口"，按步骤调用上面的函数
     - 想"跑起来"：终端里执行 `python main.py` 即可
================================================================================
"""

# ============================================================
# 1. 导入需要的工具库（类似"工具箱"）
# ============================================================
import os                           # 操作文件/路径
import warnings                     # 屏蔽一些不重要的警告
warnings.filterwarnings("ignore")   # 忽略 warning，让终端输出更干净

import numpy as np                  # 做数值计算（数组、矩阵）
import pandas as pd                 # 读表格、处理表格（核心！）

# —— 机器学习 ——
from sklearn.model_selection import train_test_split    # 拆分训练/测试集
from sklearn.metrics import (
    accuracy_score,                # 准确率：预测对了多少场
    log_loss,                      # 对数损失：概率预测的好坏程度
    classification_report          # 详细分类报告
)
import lightgbm as lgb              # LightGBM 梯度提升树模型

# —— 科学计算（泊松分布） ——
from scipy.stats import poisson     # 泊松分布：用于"比分概率"计算

from data_utils import basic_data_clean

# —— 画图（可选） ——
try:
    import matplotlib
    matplotlib.use("Agg")           # 无 GUI 环境也能画图（服务器用）
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False


# ============================================================
# 2. 路径配置（告诉程序：数据放哪、结果存哪）
# ============================================================
# 项目根目录：main.py 所在的文件夹
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 各种子目录
DATA_DIR       = os.path.join(PROJECT_ROOT, "data")           # 数据目录
RAW_DATA_DIR   = os.path.join(DATA_DIR, "raw")                # 原始数据
PROCESSED_DIR  = os.path.join(DATA_DIR, "processed")          # 处理后数据
MODELS_DIR     = os.path.join(PROJECT_ROOT, "models")         # 保存模型
OUTPUTS_DIR    = os.path.join(PROJECT_ROOT, "outputs")        # 输出结果
BACKTEST_DIR   = os.path.join(OUTPUTS_DIR, "backtest")        # 回测结果
PREDICT_DIR    = os.path.join(OUTPUTS_DIR, "predictions")     # 预测结果
FIGURES_DIR    = os.path.join(OUTPUTS_DIR, "figures")         # 图片

# 默认数据文件路径（如果 data/raw/matches.csv 存在就用它；否则自动造数据）
DEFAULT_DATA_FILE = os.path.join(RAW_DATA_DIR, "matches.csv")

# 把上面的目录全部"创建一下"（不存在才创建，存在就跳过）
for _dir in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DIR,
             MODELS_DIR, OUTPUTS_DIR, BACKTEST_DIR,
             PREDICT_DIR, FIGURES_DIR]:
    os.makedirs(_dir, exist_ok=True)


# ============================================================
# 3. 生成/读取比赛数据
# ============================================================
def generate_sample_data(n_teams: int = 12, n_matches: int = 800,
                         seed: int = 42) -> pd.DataFrame:
    """
    ★ 功能：如果用户没有真实数据，就"造一些假数据"让程序能跑通。
    ★ 原理：给每支球队一个"真实实力值"，再按实力随机生成主客场进球。
    ★ 输入：
          n_teams   —— 球队数量
          n_matches —— 比赛场数
          seed      —— 随机种子（固定=42，保证每次运行数据一样，便于对比）
    ★ 输出：
          DataFrame，包含这些列：
            date, home_team, away_team, home_score, away_score,
            home_odds, draw_odds, away_odds
    """
    np.random.seed(seed)

    # ---- 3.1 造球队名字 ----
    team_names = [f"球队{i:02d}" for i in range(1, n_teams + 1)]

    # ---- 3.2 给每支球队分配一个"真实进攻/防守能力"（你我知道，程序不知道） ----
    #     真实情况下程序是看不到这些值的，它要从历史比分里"学"出来
    true_attack  = {t: np.random.normal(loc=1.3, scale=0.35) for t in team_names}
    true_defense = {t: np.random.normal(loc=1.3, scale=0.35) for t in team_names}

    # ---- 3.3 随机生成比赛场次 ----
    rows = []
    for match_id in range(n_matches):
        # 随机选主队、客队（不能同一队）
        home, away = np.random.choice(team_names, size=2, replace=False)

        # 用 Poisson 生成"真实进球数"：
        #   主队期望进球 = 主队攻击力 * 客队防守力   (数值越大，进球越多)
        #   客队期望进球 = 客队攻击力 * 主队防守力
        #   *主场优势*：主队再额外 +10% 进球期望
        home_lambda = true_attack[home] * true_defense[away] * 1.10
        away_lambda = true_attack[away] * true_defense[home] * 1.00

        home_score = int(poisson.rvs(home_lambda))
        away_score = int(poisson.rvs(away_lambda))

        # ---- 3.4 造"庄家赔率"（简单版：根据真实实力反推） ----
        # 原理：实力差距越大，强队赔率越接近 1.0；
        #       这里用 softmax 把实力差转成概率，再反推赔率，再加一点"抽水"。
        diff = (true_attack[home] - true_attack[away]) + 0.15  # 主队有一点主场优势
        raw_probs = np.array([np.exp(diff), 1.0, np.exp(-diff)])
        raw_probs = raw_probs / raw_probs.sum()                 # 归一化成概率

        # 加一点庄家抽水（overround），让赔率 * 概率之和 > 1（庄家赚钱的秘诀）
        overround = 1.08
        home_odds = round(1.0 / (raw_probs[0] * overround), 2)
        draw_odds = round(1.0 / (raw_probs[1] * overround), 2)
        away_odds = round(1.0 / (raw_probs[2] * overround), 2)

        # ---- 3.5 造日期（越靠后的比赛，日期越大；回测要按时间排序） ----
        day = match_id // (n_matches // 365 + 1)
        date_str = f"2023-{1 + (day % 12):02d}-{1 + (day % 28):02d}"

        rows.append({
            "date": date_str,
            "home_team": home,
            "away_team": away,
            "home_score": home_score,
            "away_score": away_score,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds,
        })

    df = pd.DataFrame(rows)
    df = basic_data_clean(df)

    # 按日期排序（回测必须按时间顺序，不能用未来的数据预测过去）
    df = df.sort_values("date").reset_index(drop=True)

    # 保存一份示例数据，方便你看 CSV 长什么样
    sample_path = os.path.join(RAW_DATA_DIR, "sample_matches.csv")
    df.to_csv(sample_path, index=False, encoding="utf-8-sig")
    print(f"[数据] 已生成示例数据，共 {len(df)} 场，已保存：{sample_path}")
    return df


def load_or_generate_data() -> pd.DataFrame:
    """
    ★ 功能：优先读用户提供的 matches.csv；没有就自动造示例数据。
    ★ 对小白友好：不管你准没准备数据，程序都能跑。
    """
    if os.path.exists(DEFAULT_DATA_FILE):
        print(f"[数据] 发现用户数据 {DEFAULT_DATA_FILE}，正在读取……")
        df = pd.read_csv(DEFAULT_DATA_FILE, encoding="utf-8-sig")
        df = basic_data_clean(df)
        df = df.sort_values("date").reset_index(drop=True)
        print(f"[数据] 读取成功，共 {len(df)} 场比赛。")
        return df
    else:
        print("[数据] 没找到 matches.csv，将自动生成示例数据……")
        return generate_sample_data()


# ============================================================
# 4. 数据预处理 + 打标签
# ============================================================
def add_result_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    ★ 功能：根据比分给每场比赛打一个"结果标签"。
       1 = 主队胜 (Home Win)
       0 = 平局     (Draw)
      -1 = 客队胜 (Away Win)
    ★ 输入：df 必须包含 home_score、away_score
    ★ 输出：多了一列 result 的新 DataFrame
    """
    df = df.copy()
    df["result"] = np.where(
        df["home_score"] > df["away_score"],  1,
        np.where(df["home_score"] < df["away_score"], -1, 0)
    )
    return df


# ============================================================
# 5. Elo 评分系统（核心模块 ①）
# ============================================================
def compute_elo_ratings(df: pd.DataFrame,
                        initial_rating: float = 1500.0,
                        k: float = 30.0) -> (dict, pd.DataFrame):
    """
    ★ 功能：逐场按日期顺序给每支球队算 Elo 评分。
    ★ 公式（经典 Elo）：
        E_home = 1 / (1 + 10^((away_elo - home_elo) / 400))
        实际得分 S：主队胜=1，平局=0.5，客队胜=0
        新 elo = 旧 elo + K * (S - E)
    ★ 输入：
        df             —— 比赛数据，必须有 home_team, away_team, result
        initial_rating —— 球队第一次出现时的初始 Elo（默认 1500）
        k              —— K 因子，越大"新比赛对评分影响越大"
    ★ 输出：
        (final_ratings, df_with_elo)
        - final_ratings: 字典 {球队名: 最终 Elo 分}
        - df_with_elo:  每行比赛多加了 home_elo_before、away_elo_before
                        （用"赛前"Elo 做特征才是合理的！）
    """
    df = df.copy().sort_values("date").reset_index(drop=True)

    # 存储每支球队的实时 Elo
    elo = {}

    # 给每行比赛记上赛前 Elo（后面要拿去训练模型）
    home_elo_before_list = []
    away_elo_before_list = []

    for _, row in df.iterrows():
        h = row["home_team"]
        a = row["away_team"]

        # 新球队给初始分
        if h not in elo: elo[h] = initial_rating
        if a not in elo: elo[a] = initial_rating

        # —— 记录赛前 Elo（用于特征）——
        home_elo_before_list.append(elo[h])
        away_elo_before_list.append(elo[a])

        # —— 按 Elo 公式预测主队获胜期望概率 ——
        e_home = 1.0 / (1.0 + 10 ** ((elo[a] - elo[h]) / 400.0))

        # —— 实际得分 S ——
        if   row["result"] == 1:  s_home = 1.0
        elif row["result"] == 0:  s_home = 0.5
        else:                      s_home = 0.0
        s_away = 1.0 - s_home

        # —— 更新 Elo ——
        elo[h] += k * (s_home - e_home)
        elo[a] += k * (s_away - (1 - e_home))

    df["home_elo"] = home_elo_before_list
    df["away_elo"] = away_elo_before_list
    df["elo_diff"] = df["home_elo"] - df["away_elo"]   # Elo 差，很有用的特征

    return elo, df


# ============================================================
# 6. Poisson 分布：根据历史场均进球估算比分概率（核心模块 ②）
# ============================================================
def compute_goals_rates(df: pd.DataFrame) -> (dict, dict, float):
    """
    ★ 功能：计算每支球队的"场均进球率"和"场均失球率"。
    ★ 直觉：如果 A 队场均进 1.8 球、B 队场均失 1.2 球，
            那么 A 对 B 的"期望进球"≈ 1.8 * 1.2 / 联赛平均。
    ★ 输出：
        (attack_rate, defense_rate, league_avg)
        attack_rate[队名] = 该队历史场均进球
        defense_rate[队名] = 该队历史场均被进球
        league_avg         = 全联赛场均进球（归一化用）
    """
    # —— 主队视角：主队进球=home_score，主队失球=away_score ——
    home_goals_for = df.groupby("home_team")["home_score"].sum()
    home_goals_agn = df.groupby("home_team")["away_score"].sum()
    home_matches   = df.groupby("home_team").size()

    # —— 客队视角：客队进球=away_score，客队失球=home_score ——
    away_goals_for = df.groupby("away_team")["away_score"].sum()
    away_goals_agn = df.groupby("away_team")["home_score"].sum()
    away_matches   = df.groupby("away_team").size()

    # —— 合并：每队 = 主客场总进球 / 主客场总场次 ——
    all_teams = set(df["home_team"]) | set(df["away_team"])
    attack_rate = {}
    defense_rate = {}
    for t in all_teams:
        gf = home_goals_for.get(t, 0) + away_goals_for.get(t, 0)
        ga = home_goals_agn.get(t, 0) + away_goals_agn.get(t, 0)
        m  = home_matches.get(t, 0)   + away_matches.get(t, 0)
        if m == 0: m = 1
        attack_rate[t] = gf / m
        defense_rate[t] = ga / m

    # 联赛平均进球（每场比赛两队合起来的总进球 / 比赛数）
    league_avg = (df["home_score"].sum() + df["away_score"].sum()) / max(len(df), 1)
    return attack_rate, defense_rate, league_avg


def poisson_match_probability(home_team: str, away_team: str,
                              attack: dict, defense: dict,
                              league_avg: float,
                              max_goals: int = 8) -> dict:
    """
    ★ 功能：用泊松分布估算"主队 vs 客队"各种比分的概率，再汇总出 胜/平/负 概率。
    ★ 公式：
        主队期望进球 λ_h = attack[home] * defense[away] / league_avg
        客队期望进球 λ_a = attack[away] * defense[home] / league_avg
        P(主队进x球) = Poisson(λ_h, x)
        P(客队进y球) = Poisson(λ_a, y)
        比分 x:y 的概率 ≈ P(x) * P(y)   （假设独立，实际有瑕疵但够用）
    ★ 输出：字典 {"home_win_p":..., "draw_p":..., "away_win_p":...}
    """
    lambda_home = attack.get(home_team, league_avg) * \
                  defense.get(away_team, league_avg) / max(league_avg, 0.01)
    lambda_away = attack.get(away_team, league_avg) * \
                  defense.get(home_team, league_avg) / max(league_avg, 0.01)

    # 把"主队 0~max_goals 球"和"客队 0~max_goals 球"所有组合遍历一遍
    home_win_p = 0.0
    draw_p     = 0.0
    away_win_p = 0.0
    for x in range(0, max_goals + 1):
        px = poisson.pmf(x, lambda_home)
        for y in range(0, max_goals + 1):
            py = poisson.pmf(y, lambda_away)
            prob = px * py
            if   x > y: home_win_p += prob
            elif x < y: away_win_p += prob
            else:       draw_p     += prob

    return {
        "poisson_home_p": float(home_win_p),
        "poisson_draw_p": float(draw_p),
        "poisson_away_p": float(away_win_p),
        "poisson_lambda_home": float(lambda_home),
        "poisson_lambda_away": float(lambda_away),
    }


# ============================================================
# 7. 赔率 -> 隐含概率（核心模块 ④）
# ============================================================
def odds_to_implied_prob(odds_home: float,
                         odds_draw: float,
                         odds_away: float) -> dict:
    """
    ★ 功能：把"庄家赔率"换算成"庄家认为的概率"（隐含概率）。
    ★ 直觉：赔率 2.0 → 庄家认为该结果约 50% 概率（1/2.0）。
            但庄家会加"抽水"，所以 1/home_odds + 1/draw_odds + 1/away_odds > 1，
            我们要把它"归一化"回真正的概率。
    ★ 输出：字典 {implied_home_p, implied_draw_p, implied_away_p, overround}
    """
    try:
        inv_h = 1.0 / float(odds_home)
        inv_d = 1.0 / float(odds_draw)
        inv_a = 1.0 / float(odds_away)
    except (ZeroDivisionError, ValueError):
        inv_h = inv_d = inv_a = 1.0 / 3.0

    total = inv_h + inv_d + inv_a
    if total <= 0: total = 1.0

    return {
        "implied_home_p": inv_h / total,
        "implied_draw_p": inv_d / total,
        "implied_away_p": inv_a / total,
        "overround":      total,
    }


# ============================================================
# 8. 整合特征工程（给 LightGBM 喂数据）
# ============================================================
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    ★ 功能：把前面所有模块产生的信息，拼成"每行一场比赛 + 一堆特征"的训练表。
    ★ 特征清单：
        - home_elo, away_elo, elo_diff              （Elo 相关）
        - poisson_home_p/draw_p/away_p              （泊松预测的胜平负概率）
        - poisson_lambda_home / _away               （两队期望进球）
        - implied_home_p / draw_p / away_p          （庄家隐含概率）
        - home_odds / draw_odds / away_odds         （原始赔率）
    ★ 小白提示：特征工程是"给模型喂原料"，原料越好，模型越聪明。
    """
    df = df.copy()

    # ---- 8.1 Elo 已经在 compute_elo_ratings 里加好了 ----
    # ---- 8.2 Poisson：用整场比赛的平均数据先算一次"场均进球率" ----
    attack, defense, league_avg = compute_goals_rates(df)

    poisson_feats = []
    for _, row in df.iterrows():
        pf = poisson_match_probability(row["home_team"], row["away_team"],
                                       attack, defense, league_avg)
        poisson_feats.append(pf)
    poisson_df = pd.DataFrame(poisson_feats, index=df.index)
    df = pd.concat([df, poisson_df], axis=1)

    # ---- 8.3 赔率隐含概率 ----
    implied_list = []
    for _, row in df.iterrows():
        ip = odds_to_implied_prob(row["home_odds"], row["draw_odds"], row["away_odds"])
        implied_list.append(ip)
    implied_df = pd.DataFrame(implied_list, index=df.index)
    df = pd.concat([df, implied_df], axis=1)

    return df


# ============================================================
# 9. LightGBM 模型（核心模块 ③）
# ============================================================
def train_lightgbm(df: pd.DataFrame,
                   feature_cols: list,
                   target_col: str = "result",
                   save_path: str = None) -> (lgb.LGBMClassifier, dict):
    """
    ★ 功能：用 LightGBM 训练一个"胜/平/负 三分类"模型。
    ★ 输入：
          feature_cols —— 用哪些列做特征（传一个 list）
          target_col   —— 标签列（result）
    ★ 输出：训练好的模型 + 一些评估指标字典
    """
    print("\n[模型] 开始训练 LightGBM……")

    X = df[feature_cols].copy()
    # LightGBM 要求类别标签是 0/1/2 这样的整数。我们把 -1/0/1 映射成 0(客胜)/1(平)/2(主胜)
    label_map = {-1: 0, 0: 1, 1: 2}
    y = df[target_col].map(label_map).astype(int)

    # 拆分训练 / 测试集（注意：回测里一般按时间拆，但这里简单用随机拆分做快速验证）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # —— 定义 LightGBM 模型（参数都是比较稳妥的默认值，小白暂时不用改）——
    model = lgb.LGBMClassifier(
        n_estimators=300,          # 树的数量
        learning_rate=0.03,        # 学习率（越小越慢但越稳）
        max_depth=6,               # 每棵树的最大深度
        num_leaves=20,             # 叶子数
        min_child_samples=20,      # 叶子最小样本数（防止过拟合）
        random_state=42,
        verbose=-1,                # 不打训练日志
        objective="multiclass",    # 多分类
        num_class=3,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.log_evaluation(period=0)],  # 静默
    )

    # —— 在测试集上评估 ——
    y_pred       = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    ll  = log_loss(y_test, y_pred_proba, labels=[0, 1, 2])

    print(f"[模型] 测试集准确率 = {acc:.3f}  |  对数损失 = {ll:.4f}")
    print("[模型] 分类报告：")
    # 为了让报告标签更"可读"，反向映射回去
    target_names = ["客胜", "平局", "主胜"]
    print(classification_report(y_test, y_pred, target_names=target_names, digits=3))

    # —— 可选：看看模型认为哪些特征最重要 ——
    imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("\n[模型] Top-5 最重要特征：")
    print(imp.head(5).to_string(index=False))

    # —— 保存模型（可选）——
    if save_path is None:
        save_path = os.path.join(MODELS_DIR, "lgb_model.txt")
    model.booster_.save_model(save_path)
    print(f"\n[模型] 已保存到 {save_path}")

    metrics = {"accuracy": float(acc), "log_loss": float(ll)}
    return model, metrics


def predict_with_model(model: lgb.LGBMClassifier,
                       df: pd.DataFrame,
                       feature_cols: list) -> pd.DataFrame:
    """
    ★ 功能：用训练好的模型，给 df 里每场比赛输出"主胜/平局/客胜"的预测概率。
    ★ 输出：多加三列 pred_home_p / pred_draw_p / pred_away_p 的 df
    """
    X = df[feature_cols].copy()
    proba = model.predict_proba(X)   # 形状 [N, 3]，顺序：标签 0 / 1 / 2
    # 标签 0=客胜, 1=平局, 2=主胜
    df = df.copy()
    df["pred_away_p"] = proba[:, 0]
    df["pred_draw_p"] = proba[:, 1]
    df["pred_home_p"] = proba[:, 2]

    # 取概率最大的作为"预测结果"
    df["pred_result"] = np.argmax(
        np.column_stack([df["pred_away_p"],
                         df["pred_draw_p"],
                         df["pred_home_p"]]), axis=1
    )
    # 把 0/1/2 映射回 -1/0/1，方便与 result 对比
    label_inv = {0: -1, 1: 0, 2: 1}
    df["pred_result"] = df["pred_result"].map(label_inv)
    return df


# ============================================================
# 10. 回测 Backtest（核心模块 ⑤）—— 模拟"用我们的预测去赌场下注"
# ============================================================
def run_backtest(df_with_pred: pd.DataFrame,
                 unit_bet: float = 20.0,
                 threshold: float = 0.05) -> pd.DataFrame:
    """
    ★ 功能：简单的"价值下注"回测策略。
    ★ 策略（最简单的一种，仅供演示，非投资建议）：
        对每场比赛的三种结果（主胜/平局/客胜）：
          计算我们的预测概率 vs 庄家隐含概率
          如果 预测概率 > 隐含概率 * (1 + threshold)，就下注 unit_bet 元
          命中 ：赢  unit_bet * (赔率 - 1)
          未中：亏  unit_bet
    ★ 输入：
          unit_bet  —— 每笔下注的单位金额（默认 10 元）
          threshold —— "价值"阈值：只有我们比庄家乐观 3% 以上才下注
    ★ 输出：df 多了若干列（bet_outcome_xxx / profit_xxx / total_profit）
    """
    df = df_with_pred.copy().sort_values("date").reset_index(drop=True)
    total_profit = 0.0       # 累计盈亏
    profit_list = []
    n_bets = 0

    print("\n[回测] 开始模拟下注……")
    print(f"[回测] 每注金额 = {unit_bet} 元，价值阈值 = {threshold:.1%}")

    for idx, row in df.iterrows():
        # —— 候选：每个结果算一遍"价值"——
        candidates = [
            # (名字, 我们预测的概率, 庄家隐含概率, 赔率, 命中条件)
            ("home", row["pred_home_p"], row["implied_home_p"],
             row["home_odds"], row["result"] == 1),
            ("draw", row["pred_draw_p"], row["implied_draw_p"],
             row["draw_odds"], row["result"] == 0),
            ("away", row["pred_away_p"], row["implied_away_p"],
             row["away_odds"], row["result"] == -1),
        ]

        match_profit = 0.0
        bet_flag = False
        for name, pred_p, implied_p, odds, hit in candidates:
            if pred_p > implied_p * (1 + threshold):
                # 有价值，下注
                bet_flag = True
                n_bets += 1
                if hit:
                    match_profit += unit_bet * (odds - 1.0)
                else:
                    match_profit += -unit_bet

        total_profit += match_profit
        profit_list.append(total_profit)
        df.loc[idx, "match_profit"] = match_profit

    df["total_profit"] = profit_list

    # —— 汇总统计 ——
    n_matches = len(df)
    roi = total_profit / max(n_bets * unit_bet, 1.0)   # 投资回报率
    print(f"[回测] 共 {n_matches} 场，其中 {n_bets} 笔下注，"
          f"累计盈亏 = {total_profit:.2f} 元，ROI = {roi:.2%}")

    return df


def plot_backtest(df_backtest: pd.DataFrame, save_path: str):
    """如果装了 matplotlib，就画一张"累计盈亏曲线"。"""
    if not HAS_MATPLOTLIB:
        print("[画图] 没有 matplotlib，跳过画图。")
        return
    plt.figure(figsize=(9, 5))
    plt.plot(df_backtest["total_profit"].values, linewidth=1.5, color="#1f77b4")
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.xlabel("比赛序号（按日期先后）")
    plt.ylabel("累计盈亏（元）")
    plt.title("回测累计盈亏曲线")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"[画图] 累计盈亏曲线已保存：{save_path}")


# ============================================================
# 12. 单场比赛预测（新增功能）
# ============================================================
def build_predictor(df: pd.DataFrame):
    """
    ★ 功能：基于历史比赛数据，计算好 Elo/场均进球率，并训练好 LightGBM 模型，
            返回一个"预测器"对象，供后面"预测单场比赛"时调用。
    ★ 输入：
        df —— 历史比赛数据（需含 home_team, away_team, home_score, away_score, 赔率等）
    ★ 输出：
        一个字典，包含：
          - elo_ratings       : 每支球队的 Elo 评分 {球队名: elo分}
          - attack_rates      : 每支球队场均进攻进球率 {球队名: float}
          - defense_rates     : 每支球队场均被进球率 {球队名: float}
          - league_avg        : 全联赛场均进球（归一化用）
          - model             : 训练好的 LightGBM 模型
          - feature_cols      : 模型使用的特征列列表
    """
    print("\n[单场预测] 正在准备预测引擎……")

    # 1) 打胜/平/负标签
    df_labeled = add_result_label(df)

    # 2) 计算 Elo 评分
    elo_ratings, df_elo = compute_elo_ratings(df_labeled)

    # 3) 做特征工程（Poisson + 赔率隐含概率）
    df_feats = build_features(df_elo)

    # 4) 计算每队的场均进球/失球（用于 Poisson 预测）
    attack_rates, defense_rates, league_avg = compute_goals_rates(df_labeled)

    # 5) 训练 LightGBM 模型
    feature_cols = [
        "home_elo", "away_elo", "elo_diff",
        "poisson_home_p", "poisson_draw_p", "poisson_away_p",
        "poisson_lambda_home", "poisson_lambda_away",
        "implied_home_p", "implied_draw_p", "implied_away_p", "overround",
        "home_odds", "draw_odds", "away_odds",
    ]
    model, metrics = train_lightgbm(df_feats, feature_cols)

    print(f"[单场预测] 引擎准备完成，已收录 {len(elo_ratings)} 支球队的 Elo 信息")
    print(f"[单场预测] 测试集准确率 = {metrics['accuracy']:.3f}")

    return {
        "elo_ratings": elo_ratings,
        "attack_rates": attack_rates,
        "defense_rates": defense_rates,
        "league_avg": league_avg,
        "model": model,
        "feature_cols": feature_cols,
    }


def predict_single_match(predictor: dict,
                         home_team: str,
                         away_team: str,
                         league_name: str = "未知联赛",
                         home_odds: float = None,
                         draw_odds: float = None,
                         away_odds: float = None) -> dict:
    """
    ★ 功能：对"主队 vs 客队"这一场比赛进行预测，输出胜/平/负概率和对比分析
    ★ 输入：
        predictor          : build_predictor() 返回的字典
        home_team          : 主队名（必须与 matches.csv 中出现的队名一致！）
        away_team          : 客队名
        league_name        : 联赛名（仅用于输出显示，不参与计算）
        home_odds/draw_odds/away_odds : 可选的庄家赔率，没给就用平均值补齐
    ★ 输出：一个字典，包含所有概率和特征，同时也会打印人类可读的结果
    """
    elo_r = predictor["elo_ratings"]
    attack = predictor["attack_rates"]
    defense = predictor["defense_rates"]
    league_avg = predictor["league_avg"] if predictor["league_avg"] > 0 else 2.5
    model = predictor["model"]
    feature_cols = predictor["feature_cols"]

    # ========== 检查球队是否在历史数据里 ==========
    missing = []
    for team in (home_team, away_team):
        if team not in elo_r:
            missing.append(team)
    if missing:
        print(f"\n⚠️  警告：这些球队没有历史比赛记录：{missing}")
        print("    请检查你的输入，或在 matches.csv 中加入这些球队的比赛数据。")
        # 给缺失的球队用"平均值"兜底（保持能跑）
        for team in missing:
            elo_r[team] = 1500.0
            attack[team] = league_avg / 2.0
            defense[team] = league_avg / 2.0

    # ========== 1) Elo 评分与差值 ==========
    home_elo = elo_r.get(home_team, 1500.0)
    away_elo = elo_r.get(away_team, 1500.0)
    elo_diff = home_elo - away_elo

    # ========== 2) Poisson 比分概率 ==========
    poisson_feats = poisson_match_probability(home_team, away_team,
                                              attack, defense, league_avg)

    # ========== 3) 赔率 → 隐含概率 ==========
    # 如果用户没给赔率，就用 Poisoin 概率反推一套"中性赔率"做占位
    if home_odds is None or draw_odds is None or away_odds is None:
        print("\n💡 提示：未提供庄家赔率，将使用 Poisson 概率反推一个中性赔率作为参考")
        inv_h = poisson_feats["poisson_home_p"]
        inv_d = poisson_feats["poisson_draw_p"]
        inv_a = poisson_feats["poisson_away_p"]
        # 加一点抽水
        total = (inv_h + inv_d + inv_a) * 1.08
        home_odds = 1.0 / max(total * inv_h, 0.001)
        draw_odds = 1.0 / max(total * inv_d, 0.001)
        away_odds = 1.0 / max(total * inv_a, 0.001)

    odds_info = odds_to_implied_prob(home_odds, draw_odds, away_odds)

    # ========== 4) 组装特征 → 送入 LightGBM ==========
    row = {
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": elo_diff,
        "poisson_home_p": poisson_feats["poisson_home_p"],
        "poisson_draw_p": poisson_feats["poisson_draw_p"],
        "poisson_away_p": poisson_feats["poisson_away_p"],
        "poisson_lambda_home": poisson_feats["poisson_lambda_home"],
        "poisson_lambda_away": poisson_feats["poisson_lambda_away"],
        "implied_home_p": odds_info["implied_home_p"],
        "implied_draw_p": odds_info["implied_draw_p"],
        "implied_away_p": odds_info["implied_away_p"],
        "overround": odds_info["overround"],
        "home_odds": home_odds,
        "draw_odds": draw_odds,
        "away_odds": away_odds,
    }
    X_single = pd.DataFrame([row])[feature_cols]

    # 模型预测
    proba = model.predict_proba(X_single)[0]  # [客胜, 平局, 主胜]
    pred_away_p, pred_draw_p, pred_home_p = proba[0], proba[1], proba[2]

    # ========== 5) 人类可读的输出 ==========
    print("\n" + "=" * 60)
    print(f"🎯 单场比赛预测：{league_name}")
    print(f"   主队：{home_team}   vs   客队：{away_team}")
    print("-" * 60)
    print(f"   ⚽  球队实力 Elo：")
    print(f"      主队 Elo = {home_elo:.1f}   客队 Elo = {away_elo:.1f}   差值 = {elo_diff:+.1f}")
    print(f"   📈  Poisson 模型（基于历史进球率）：")
    print(f"      主队期望进球 = {poisson_feats['poisson_lambda_home']:.2f}   "
          f"客队期望进球 = {poisson_feats['poisson_lambda_away']:.2f}")
    print(f"      主胜概率 = {poisson_feats['poisson_home_p']:.1%}   "
          f"平局概率 = {poisson_feats['poisson_draw_p']:.1%}   "
          f"客胜概率 = {poisson_feats['poisson_away_p']:.1%}")
    print(f"   🎲  庄家赔率 → 隐含概率：")
    print(f"      主胜赔率 {home_odds:.2f} → 隐含 {odds_info['implied_home_p']:.1%}")
    print(f"      平局赔率 {draw_odds:.2f} → 隐含 {odds_info['implied_draw_p']:.1%}")
    print(f"      客胜赔率 {away_odds:.2f} → 隐含 {odds_info['implied_away_p']:.1%}")
    print(f"   🤖  LightGBM 机器学习模型（综合所有特征）：")
    print(f"      👉 主胜概率 = {pred_home_p:.1%}")
    print(f"      👉 平局概率 = {pred_draw_p:.1%}")
    print(f"      👉 客胜概率 = {pred_away_p:.1%}")
    print("-" * 60)
    print("📊 对比分析：")
    # 取模型概率最高的结果
    result_names = ["客胜", "平局", "主胜"]
    pred_result_idx = int(np.argmax([pred_away_p, pred_draw_p, pred_home_p]))
    predicted_result = result_names[pred_result_idx]
    print(f"   ★ 模型判断：{predicted_result}  （概率 {max(pred_home_p, pred_draw_p, pred_away_p):.1%}）")

    # 价值分析：模型预测概率 vs 庄家隐含概率
    model_probs = [pred_away_p, pred_draw_p, pred_home_p]
    implied_probs = [odds_info["implied_away_p"], odds_info["implied_draw_p"], odds_info["implied_home_p"]]
    odds_list = [away_odds, draw_odds, home_odds]
    best_edge = -999
    best_edge_name = ""
    for name, mp, ip, od in zip(result_names, model_probs, implied_probs, odds_list):
        edge = mp - ip
        if edge > best_edge:
            best_edge = edge
            best_edge_name = name
        signal = "🔥" if edge > 0.05 else ("✨" if edge > 0 else "")
        print(f"   {name:>3}：模型 {mp:.1%}  vs  庄家 {ip:.1%}  "
              f"（价值差 {edge:+.1%} {signal}  赔率 {od:.2f}）")

    print(f"\n💡 综合建议：模型看好 {predicted_result}；", end="")
    if best_edge > 0.05:
        print(f"庄家在「{best_edge_name}」上价值低估最多（+{best_edge:.1%}）")
    elif best_edge > 0:
        print(f"在「{best_edge_name}」上略有价值（+{best_edge:.1%}），建议谨慎")
    else:
        print("本场比赛未发现明显价值（模型与庄家差异很小），观望为主")
    print("=" * 60)

    # 汇总返回
    return {
        "league": league_name,
        "home_team": home_team,
        "away_team": away_team,
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": elo_diff,
        "poisson_home_p": poisson_feats["poisson_home_p"],
        "poisson_draw_p": poisson_feats["poisson_draw_p"],
        "poisson_away_p": poisson_feats["poisson_away_p"],
        "lambda_home": poisson_feats["poisson_lambda_home"],
        "lambda_away": poisson_feats["poisson_lambda_away"],
        "implied_home_p": odds_info["implied_home_p"],
        "implied_draw_p": odds_info["implied_draw_p"],
        "implied_away_p": odds_info["implied_away_p"],
        "home_odds": home_odds,
        "draw_odds": draw_odds,
        "away_odds": away_odds,
        "pred_home_p": float(pred_home_p),
        "pred_draw_p": float(pred_draw_p),
        "pred_away_p": float(pred_away_p),
        "predicted_result": predicted_result,
    }


def interactive_predict(predictor: dict):
    """
    ★ 功能：交互式输入主队/客队/赔率，做单场预测。
            可以循环输入多场，输入 q 退出。
    """
    print("\n" + "=" * 60)
    print("🧠 进入单场预测模式（输入 q 退出）")
    print("=" * 60)
    while True:
        print("\n请依次输入：")
        home = input("主队名 > ").strip()
        if home.lower() in ("q", "quit", "exit"): break
        away = input("客队名 > ").strip()
        if away.lower() in ("q", "quit", "exit"): break
        league = input("联赛名（可直接回车跳过） > ").strip() or "未知联赛"

        # 赔率（可选）
        odds_input = input("主胜赔率（回车跳过，使用 Poisson 参考赔率） > ").strip()
        if odds_input == "":
            home_odds = draw_odds = away_odds = None
        else:
            try:
                home_odds = float(odds_input)
                draw_odds = float(input("平局赔率 > ").strip())
                away_odds = float(input("客胜赔率 > ").strip())
            except ValueError:
                print("⚠️  赔率输入错误，本次跳过赔率")
                home_odds = draw_odds = away_odds = None

        # 预测
        try:
            predict_single_match(predictor, home, away,
                                 league_name=league,
                                 home_odds=home_odds, draw_odds=draw_odds, away_odds=away_odds)
        except Exception as e:
            print(f"❌ 预测出错：{e}")


# ============================================================
# 11. 主程序：把前面所有步骤串起来
# ============================================================
def main():
    print("=" * 60)
    print(" 足球预测系统 MVP 开始运行")
    print("=" * 60)

    # ---------- Step 1：读数据 ----------
    df_raw = load_or_generate_data()

    # ---------- Step 2：打"胜/平/负"标签 ----------
    df = add_result_label(df_raw)

    # ---------- Step 3：算 Elo ----------
    _, df = compute_elo_ratings(df)

    # ---------- Step 4：特征工程（Poisson + 赔率隐含概率 + Elo） ----------
    df = build_features(df)

    # 处理后的数据保存一份，方便你打开看
    processed_path = os.path.join(PROCESSED_DIR, "matches_features.csv")
    df.to_csv(processed_path, index=False, encoding="utf-8-sig")
    print(f"\n[特征] 带特征的完整数据已保存：{processed_path}")

    # ---------- Step 5：定义特征列（告诉模型"用这些做输入"） ----------
    feature_cols = [
        "home_elo", "away_elo", "elo_diff",
        "poisson_home_p", "poisson_draw_p", "poisson_away_p",
        "poisson_lambda_home", "poisson_lambda_away",
        "implied_home_p", "implied_draw_p", "implied_away_p", "overround",
        "home_odds", "draw_odds", "away_odds",
    ]
    print(f"\n[特征] 特征列共 {len(feature_cols)} 个：{feature_cols}")

    # ---------- Step 6：训练 LightGBM ----------
    model, metrics = train_lightgbm(df, feature_cols)

    # ---------- Step 7：用模型对所有比赛产出预测概率 ----------
    df_pred = predict_with_model(model, df, feature_cols)

    # ---------- Step 8：回测 ----------
    df_backtest = run_backtest(df_pred, unit_bet=20.0, threshold=0.05)

    # 保存回测结果
    backtest_path = os.path.join(BACKTEST_DIR, "backtest_result.csv")
    df_backtest.to_csv(backtest_path, index=False, encoding="utf-8-sig")
    print(f"[回测] 详细结果已保存：{backtest_path}")

    # ---------- Step 9：画图 ----------
    fig_path = os.path.join(FIGURES_DIR, "backtest_pnl.png")
    plot_backtest(df_backtest, fig_path)

    # ---------- Step 10：给出最新一场的"预测示例"（给人看的） ----------
    last_match = df_pred.iloc[-1]
    print("\n" + "=" * 60)
    print("📊 最新一场比赛的预测结果（示例）：")
    print(f"    主队 {last_match['home_team']} vs 客队 {last_match['away_team']}")
    print(f"    实际比分：{int(last_match['home_score'])} : {int(last_match['away_score'])}")
    print(f"    LightGBM 预测概率：主胜 {last_match['pred_home_p']:.1%}  "
          f"平局 {last_match['pred_draw_p']:.1%}  "
          f"客胜 {last_match['pred_away_p']:.1%}")
    print(f"    Poisson  预测概率：主胜 {last_match['poisson_home_p']:.1%}  "
          f"平局 {last_match['poisson_draw_p']:.1%}  "
          f"客胜 {last_match['poisson_away_p']:.1%}")
    print(f"    庄家隐含概率 ：主胜 {last_match['implied_home_p']:.1%}  "
          f"平局 {last_match['implied_draw_p']:.1%}  "
          f"客胜 {last_match['implied_away_p']:.1%}")
    print(f"    庄家赔率    ：主胜 {last_match['home_odds']}  "
          f"平局 {last_match['draw_odds']}  "
          f"客胜 {last_match['away_odds']}")
    print("=" * 60)

    print("\n✅ 主流程完成！请去 outputs/ 文件夹查看所有结果。")
    print("   👉 回测结果 ：outputs/backtest/backtest_result.csv")
    print("   👉 带特征数据：data/processed/matches_features.csv")
    print("   👉 累计盈亏图：outputs/figures/backtest_pnl.png")

    # ========== Step 11：单场比赛预测（交互式） ==========
    # 注意：只在"有真实用户输入"的终端里才进入交互模式；
    #      如果程序是在非交互环境（如脚本、批处理）里运行，就跳过，避免报错。
    import sys
    interactive_mode = sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()

    if interactive_mode:
        print("\n" + "=" * 60)
        want_predict = input("🤔 要进入「单场比赛预测」模式吗？（y = 进入，其他键退出） > ").strip().lower()
        if want_predict in ("y", "yes", "是"):
            # 构建"预测器"（复用已有的数据 + 模型，只需再算一次 Elo/进球率）
            # 为了保证"球队名"被引擎收录，直接用读取到的 df_raw 来构建 predictor
            predictor = build_predictor(df_raw)

            # 打印目前系统里有的球队（前 30 支，给用户参考）
            known_teams = sorted(predictor["elo_ratings"].keys())
            print(f"\n🏷️  系统已收录 {len(known_teams)} 支球队，你可以从下面选：")
            print("   " + "、".join(known_teams[:30]) + (" ……（还有更多）" if len(known_teams) > 30 else ""))
            print("   （⚠️  球队名必须完全一致哦，中文标点、空格都不能错）")

            # 进入交互预测
            interactive_predict(predictor)
        else:
            print("好的，已退出。下次直接运行 `python main.py` 即可重新预测。")
    else:
        # 非交互环境，给出提示，让用户知道"要在真终端里运行才能玩交互模式"
        print("\n💡 当前不是交互式终端，已跳过单场预测模式。")
        print("   请在你本机的终端/命令行里运行 `python main.py`，即可进入交互式单场预测。")
        print("   或者直接在代码里调用 `main.predict_single_match(...)`。")


# ============================================================
# 命令行参数解析（新增功能）
# ============================================================
def _parse_command_line():
    """
    解析命令行参数。支持两种用法：
      1) python main.py                       ：跑完整流程 + 可选的交互预测
      2) python main.py --predict 主队 客队 联赛 [主胜赔率] [平局赔率] [客胜赔率]
           ：直接输出一场比赛的预测结果（无需交互），赔率可省略
    """
    import argparse
    parser = argparse.ArgumentParser(
        description="足球比赛预测系统 MVP — Elo + Poisson + LightGBM + 赔率 + 回测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python main.py                                     跑完整流程\n"
            "  python main.py --predict 曼城 利物浦 英超              （不用赔率）\n"
            "  python main.py --predict 曼城 利物浦 英超 1.55 4.20 6.50\n"
        ),
    )
    parser.add_argument(
        "--predict",
        nargs="*",
        metavar="参数",
        help=(
            "直接预测单场比赛，不需要交互式输入。\n"
            "格式：主队 客队 联赛 [主胜赔率 平局赔率 客胜赔率]\n"
            "赔率可省略，省略时系统会用 Poisson 模型推算一个中性赔率。"
        ),
    )
    return parser.parse_args()


# ============================================================
# 入口：python main.py 时自动运行
# ============================================================
if __name__ == "__main__":
    args = _parse_command_line()

    # ---------- 模式 1：命令行直接预测单场 ----------
    if args.predict is not None and len(args.predict) >= 2:
        parts = args.predict
        home_team = parts[0]
        away_team = parts[1]
        league_name = parts[2] if len(parts) >= 3 else "未知联赛"

        # 赔率：后面 3 个数字（如果用户给了）
        # 规则：要么 3 个都给，要么都不给（让系统推算），避免部分缺失导致结果难解释
        home_odds = draw_odds = away_odds = None
        odd_parts = parts[3:6]
        if len(odd_parts) == 3:
            try:
                home_odds = float(odd_parts[0])
                draw_odds = float(odd_parts[1])
                away_odds = float(odd_parts[2])
            except ValueError:
                print("⚠️  赔率不是合法数字，已忽略，将使用 Poisson 模型推算。")
                home_odds = draw_odds = away_odds = None
        elif 1 <= len(odd_parts) <= 2:
            print("ℹ️  赔率只提供了一部分，需要主胜/平局/客胜三个数字全部提供才生效；")
            print("    本次将使用 Poisson 模型推算一组中性赔率做参考。")
            home_odds = draw_odds = away_odds = None

        # 若用户只给了一部分赔率，就保持 None 让 predict_single_match 自己处理
        print("=" * 60)
        print(f"🎯 命令行模式：{home_team} vs {away_team}（{league_name}）")
        if home_odds is not None:
            print(f"   使用赔率：主胜 {home_odds}  平局 {draw_odds}  客胜 {away_odds}")
        else:
            print("   未提供赔率，将基于 Poisson 模型推算一个中性赔率做参考。")
        print("=" * 60)

        # 加载数据 + 建引擎 + 预测
        df_raw = load_or_generate_data()
        predictor = build_predictor(df_raw)
        predict_single_match(
            predictor,
            home_team=home_team,
            away_team=away_team,
            league_name=league_name,
            home_odds=home_odds, draw_odds=draw_odds, away_odds=away_odds,
        )

    # ---------- 模式 2（默认）：跑完整主流程 ----------
    else:
        main()
