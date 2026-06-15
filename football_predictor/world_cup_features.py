"""
world_cup_features.py —— 世界杯/国家队专用实力特征

说明：
- 这里使用静态球队实力映射，避免每日赛程只有国家队名称时无法生成有效历史特征。
- 特征会同时用于训练端和预测端，保证模型特征顺序一致。
- 未命中的球队使用中性默认值，不影响俱乐部联赛样本。
"""


DEFAULT_RANK = 80
DEFAULT_RANK_SCORE = 0.50
DEFAULT_SQUAD_SCORE = 0.50


TEAM_ALIASES = {
    "德国": "Germany",
    "库拉索": "Curacao",
    "墨西哥": "Mexico",
    "南非": "South Africa",
    "捷克": "Czech Republic",
    "韩国": "South Korea",
    "美国": "United States",
    "巴拉圭": "Paraguay",
    "荷兰": "Netherlands",
    "日本": "Japan",
    "比利时": "Belgium",
    "埃及": "Egypt",
    "西班牙": "Spain",
    "佛得角": "Cape Verde",
    "法国": "France",
    "塞内加尔": "Senegal",
    "阿根廷": "Argentina",
    "奥地利": "Austria",
    "葡萄牙": "Portugal",
    "刚果(金)": "DR Congo",
    "巴西": "Brazil",
    "摩洛哥": "Morocco",
    "海地": "Haiti",
    "苏格兰": "Scotland",
    "新西兰": "New Zealand",
    "厄瓜多尔": "Ecuador",
    "沙特": "Saudi Arabia",
    "乌拉圭": "Uruguay",
    "土耳其": "Turkey",
    "澳大利亚": "Australia",
    "特立尼达和多巴哥": "Trinidad and Tobago",
    "突尼斯": "Tunisia",
    "伊拉克": "Iraq",
    "约旦": "Jordan",
    "哥伦比亚": "Colombia",
    "英格兰": "England",
    "克罗地亚": "Croatia",
    "巴拿马": "Panama",
    "加拿大": "Canada",
    "波兰": "Poland",
    "瑞典": "Sweden",
    "丹麦": "Denmark",
    "瑞士": "Switzerland",
    "意大利": "Italy",
    "挪威": "Norway",
    "尼日利亚": "Nigeria",
    "喀麦隆": "Cameroon",
    "科特迪瓦": "Ivory Coast",
    "伊朗": "Iran",
    "卡塔尔": "Qatar",
}


# 近似国家队实力排名。数值越小越强。
TEAM_RANK = {
    "Argentina": 1,
    "France": 2,
    "Spain": 3,
    "England": 4,
    "Brazil": 5,
    "Portugal": 6,
    "Netherlands": 7,
    "Belgium": 8,
    "Germany": 9,
    "Italy": 10,
    "Croatia": 11,
    "Uruguay": 12,
    "Colombia": 13,
    "Morocco": 14,
    "Mexico": 15,
    "United States": 16,
    "Switzerland": 17,
    "Japan": 18,
    "Denmark": 19,
    "Austria": 20,
    "Senegal": 21,
    "Ecuador": 22,
    "Poland": 23,
    "Sweden": 24,
    "South Korea": 25,
    "Australia": 26,
    "Turkey": 27,
    "Canada": 28,
    "Paraguay": 32,
    "Egypt": 35,
    "Tunisia": 38,
    "Nigeria": 39,
    "Scotland": 40,
    "Saudi Arabia": 45,
    "Panama": 48,
    "Czech Republic": 49,
    "Cape Verde": 55,
    "DR Congo": 60,
    "South Africa": 62,
    "Iraq": 65,
    "Jordan": 68,
    "Haiti": 78,
    "New Zealand": 82,
    "Trinidad and Tobago": 96,
    "Curacao": 100,
}


# 阵容质量粗分：五大联赛/欧战主力越多越高，0~1。
SQUAD_SCORE = {
    "Argentina": 0.96,
    "France": 0.97,
    "Spain": 0.95,
    "England": 0.96,
    "Brazil": 0.95,
    "Portugal": 0.94,
    "Netherlands": 0.91,
    "Belgium": 0.89,
    "Germany": 0.92,
    "Italy": 0.90,
    "Croatia": 0.86,
    "Uruguay": 0.84,
    "Colombia": 0.83,
    "Morocco": 0.82,
    "Mexico": 0.78,
    "United States": 0.77,
    "Switzerland": 0.80,
    "Japan": 0.76,
    "Denmark": 0.79,
    "Austria": 0.78,
    "Senegal": 0.76,
    "Ecuador": 0.73,
    "Poland": 0.74,
    "Sweden": 0.73,
    "South Korea": 0.72,
    "Australia": 0.68,
    "Turkey": 0.72,
    "Canada": 0.70,
    "Paraguay": 0.66,
    "Egypt": 0.68,
    "Tunisia": 0.62,
    "Nigeria": 0.69,
    "Scotland": 0.68,
    "Saudi Arabia": 0.55,
    "Panama": 0.52,
    "Czech Republic": 0.65,
    "Cape Verde": 0.58,
    "DR Congo": 0.58,
    "South Africa": 0.54,
    "Iraq": 0.50,
    "Jordan": 0.48,
    "Haiti": 0.45,
    "New Zealand": 0.46,
    "Trinidad and Tobago": 0.42,
    "Curacao": 0.44,
}


WORLD_CUP_FEATURE_COLS = [
    "home_rank_score",
    "away_rank_score",
    "rank_score_diff",
    "home_squad_score",
    "away_squad_score",
    "squad_score_diff",
]


def normalize_team_name(team_name):
    """统一国家队名称。"""
    name = str(team_name).strip()
    return TEAM_ALIASES.get(name, name)


def get_team_rank(team_name):
    """获取球队实力排名。"""
    canonical = normalize_team_name(team_name)
    return TEAM_RANK.get(canonical, DEFAULT_RANK)


def rank_to_score(rank):
    """把排名转换为 0~1 实力分，排名越高分越高。"""
    try:
        r = float(rank)
    except (TypeError, ValueError):
        return DEFAULT_RANK_SCORE
    r = max(1.0, min(150.0, r))
    return round((151.0 - r) / 150.0, 4)


def get_rank_score(team_name):
    """获取排名实力分。"""
    return rank_to_score(get_team_rank(team_name))


def get_squad_score(team_name):
    """获取阵容质量分。"""
    canonical = normalize_team_name(team_name)
    return SQUAD_SCORE.get(canonical, DEFAULT_SQUAD_SCORE)


def build_world_cup_feature_dict(home_team, away_team):
    """生成单场比赛的世界杯/国家队实力特征。"""
    home_rank_score = get_rank_score(home_team)
    away_rank_score = get_rank_score(away_team)
    home_squad_score = get_squad_score(home_team)
    away_squad_score = get_squad_score(away_team)

    return {
        "home_rank_score": home_rank_score,
        "away_rank_score": away_rank_score,
        "rank_score_diff": round(home_rank_score - away_rank_score, 4),
        "home_squad_score": home_squad_score,
        "away_squad_score": away_squad_score,
        "squad_score_diff": round(home_squad_score - away_squad_score, 4),
    }


def estimate_team_elo(team_name, default_elo=1500):
    """基于国家队排名和阵容质量估算赛前 Elo，用于缺少历史数据时兜底。"""
    rank_score = get_rank_score(team_name)
    squad_score = get_squad_score(team_name)
    if rank_score == DEFAULT_RANK_SCORE and squad_score == DEFAULT_SQUAD_SCORE:
        return default_elo
    combined = 0.55 * rank_score + 0.45 * squad_score
    return round(1300 + combined * 500, 2)
