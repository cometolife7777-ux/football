"""
risk_utils.py —— 风控中心（接入自用户提供的风控逻辑）

核心思路：
1. 赔率异动检测（初赔 vs 终赔 波动幅度 > 阈值）
2. 大热深盘防冷（主胜赔率过低，市场过度看好）
3. 浅盘防平（主胜赔率适中，平局概率偏高）
4. 战意不足检测（友谊赛/小组赛末轮等低战意赛事）
5. 串关组合风控（同赛事扎堆、全高赔/全低赔结构单一）

对外接口：
  add_risk_column(df)             → 给 DataFrame 添加 risk_score, risk_tags 两列
  single_match_risk(row)           → 返回 (risk_score, risk_tags)
  judge_risk_status(risk_score)    → 映射到 "正常"/"风险"/"高风险"
  combo_risk_filter(match_list)    → 组合风控校验
  calc_odds_fluctuation(i, f)      → 赔率波动计算

使用方式：
  from risk_utils import add_risk_column, combo_risk_filter
  df_risk = add_risk_column(df)
"""

import os
import pandas as pd

# ===================== 风控配置参数（可自行调整） =====================

# 赔率波动阈值：初赔/终赔 涨跌超过比例判定异动
ODDS_CHANGE_RATIO = 0.15
# 深盘阈值（主胜赔率过低，大热防冷）
HEAVY_FAVORITE_ODDS = 2.20
# 浅盘阈值（平局概率高）
CLOSE_MATCH_ODDS = 2.80

# 战意分级：0=无战意 1=低战意 2=正常战意 3=高战意
COMPETITION_MORALE = {
    "世界杯小组赛末轮": 1,
    "世界杯小组赛第3轮": 1,
    "世界杯淘汰赛": 3,
    "国际友谊赛": 0,
    "友谊赛": 0,
    "预选赛": 2,
    "五大联赛": 2,
    "英超": 2,
    "西甲": 2,
    "意甲": 2,
    "德甲": 2,
    "法甲": 2,
    "默认": 2,
}

# risk_score → 三档信号状态映射
RISK_SCORE_NORMAL_MAX = 2    # <= 2 正常
RISK_SCORE_HIGH_MIN = 5      # >= 5 高风险
                         # 中间 3-4 为风险

# ===================== 核心风控函数 =====================


def _safe_float(v):
    """稳健地取 float 赔率，空值/非法值返回 0。"""
    try:
        if v is None:
            return 0.0
        x = float(v)
        if x <= 0 or pd.isna(x):
            return 0.0
        return x
    except (ValueError, TypeError):
        return 0.0


def calc_odds_fluctuation(init_odds, final_odds):
    """计算赔率波动幅度 |final - init| / init 。"""
    init = _safe_float(init_odds)
    final = _safe_float(final_odds)
    if init == 0:
        return 0.0
    return abs(final - init) / init


def judge_morale(league_name):
    """判断赛事战意等级（0 无战意 → 3 高战意）。"""
    name = str(league_name)
    for key, level in COMPETITION_MORALE.items():
        if key in name:
            return level
    return COMPETITION_MORALE["默认"]


def single_match_risk(row):
    """
    单场比赛综合风控打分 + 风险标签。

    返回: (risk_score, risk_tags)
        risk_score: 0-10 分数越高风险越大
        risk_tags: 用逗号分隔的风险标签字符串
    """
    risk_tags = []
    risk_score = 0

    # --- 兼容中英文列名 ---
    def col(names):
        """按顺序尝试多个列名，返回第一个存在的值。"""
        if isinstance(row, dict):
            for n in names:
                if n in row and row[n] is not None:
                    return row[n]
            return 0
        # pandas Series
        for n in names:
            try:
                val = row[n]
                if val is not None and not pd.isna(val):
                    return val
            except (KeyError, TypeError):
                continue
        return 0

    init_h = _safe_float(col(["init_home_odds", "初赔主胜", "home_odds_init"]))
    final_h = _safe_float(col(["final_home_odds", "终赔主胜", "home_odds", "赔率"]))
    init_d = _safe_float(col(["init_draw_odds", "初赔平局", "draw_odds_init"]))
    final_d = _safe_float(col(["final_draw_odds", "终赔平局", "draw_odds"]))
    init_a = _safe_float(col(["init_away_odds", "初赔客胜", "away_odds_init"]))
    final_a = _safe_float(col(["final_away_odds", "终赔客胜", "away_odds"]))
    league = str(col(["league", "联赛"]) or "")

    # 1. 赔率异动检测
    h_fluc = calc_odds_fluctuation(init_h, final_h)
    d_fluc = calc_odds_fluctuation(init_d, final_d)
    a_fluc = calc_odds_fluctuation(init_a, final_a)
    if h_fluc > ODDS_CHANGE_RATIO or d_fluc > ODDS_CHANGE_RATIO or a_fluc > ODDS_CHANGE_RATIO:
        risk_tags.append("赔率异动")
        risk_score += 3

    # 2. 大热深盘防冷（需有主胜赔率才判断）
    if final_h > 0 and final_h <= HEAVY_FAVORITE_ODDS:
        risk_tags.append("主胜大热")
        risk_score += 2

    # 3. 浅盘防平
    if final_h > 0 and HEAVY_FAVORITE_ODDS < final_h < CLOSE_MATCH_ODDS:
        risk_tags.append("盘面胶着")
        risk_score += 1

    # 4. 战意检测（世界杯小组赛第3轮用智能积分；其他走赛事关键词）
    morale, extra_tag = smart_morale_check(row)
    # 用最严重的一侧决定风险分：morale 0/1 → 加 4 分；morale 2 → 正常；morale 3 → 不降分
    if morale <= 1:
        # 低战意（轮换风险/淘汰队不稳）
        risk_tags.append(extra_tag if extra_tag else "战意不足")
        risk_score += 4
    elif extra_tag and "保平" in extra_tag:
        # 打平出线：有保平风险
        risk_tags.append(extra_tag)
        risk_score += 3
    elif extra_tag:
        # 其他有明确标签的（如 "战意不稳"）
        risk_tags.append(extra_tag)
        risk_score += 2
    # morale=2 或 3 且无标签 → 正常比赛，不加
    # morale=3（必须赢/争第一）→ 战意极高，不加风险分

    return risk_score, ",".join(risk_tags)


def judge_risk_status(risk_score):
    """把 risk_score (0-10) 映射到三档信号状态。"""
    score = int(risk_score or 0)
    if score >= RISK_SCORE_HIGH_MIN:
        return "高风险"
    if score >= RISK_SCORE_NORMAL_MAX + 1:
        return "风险"
    return "正常"


def add_risk_column(df):
    """给 DataFrame 添加 risk_score 和 risk_tags 两列。返回新 DataFrame。"""
    if df is None or df.empty:
        return df.copy() if df is not None else df

    df = df.copy()
    results = []
    for _, row in df.iterrows():
        score, tags = single_match_risk(row)
        results.append((score, tags))

    df["risk_score"] = [r[0] for r in results]
    df["risk_tags"] = [r[1] for r in results]
    # 同时生成 signal_status_risk 字段供下游直接使用
    df["signal_status_risk"] = [judge_risk_status(r[0]) for r in results]
    return df


def combo_risk_filter(match_list):
    """
    串关组合风控：同赛事扎堆、高低赔搭配校验。

    参数:
        match_list: dict / pd.Series 列表，每项含 "league" 和 "final_home_odds"（或兼容列名）

    返回: (passed: bool, hint: str)
        passed=True  组合风控通过
        passed=False 组合被拦截，hint 说明原因
    """
    if not match_list or len(match_list) < 2:
        return True, "组合场次不足，跳过组合风控"

    def _get(m, key_names):
        for k in key_names:
            if isinstance(m, dict):
                if k in m:
                    return m[k]
            else:
                try:
                    if k in m.index:
                        return m[k]
                except (AttributeError, TypeError):
                    pass
        return None

    leagues = [str(_get(m, ["league", "联赛"]) or "") for m in match_list]

    # 规则1：同赛事不超过 2 场
    league_count = pd.Series(leagues).value_counts()
    for name, cnt in league_count.items():
        if cnt > 2:
            return False, f"风控拦截：{name} 场次过多（{cnt}场），同赛事扎堆"

    # 规则2：必须高低赔搭配（至少1场高赔 + 至少1场低赔）
    odds_list = []
    for m in match_list:
        o = _safe_float(_get(m, ["final_home_odds", "home_odds", "赔率", "final_odds"]))
        if o > 0:
            odds_list.append(o)

    if odds_list:
        high = [o for o in odds_list if o >= 2.8]
        low = [o for o in odds_list if o < 2.8]
        if len(high) == 0 or len(low) == 0:
            return False, "风控拦截：组合全高赔/全低赔，结构单一"

    return True, "组合风控校验通过"


# ===================== 独立运行调试 =====================


def _quick_check_csv(path, limit=5):
    """从 CSV 读数据做一次风控打标，打印前 N 条用于调试。"""
    if not os.path.exists(path):
        print(f"[risk_utils] 未找到 {path}，跳过独立测试")
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    df_risk = add_risk_column(df)
    print(f"[risk_utils] 共 {len(df_risk)} 场，风险分布：")
    print(df_risk["signal_status_risk"].value_counts().to_string())
    print(f"\n前 {limit} 场：")
    cols_to_show = [c for c in ["对阵", "联赛", "final_home_odds", "home_odds", "赔率",
                                 "risk_score", "risk_tags", "signal_status_risk"] if c in df_risk.columns]
    print(df_risk[cols_to_show].head(limit).to_string(index=False))
    return df_risk


if __name__ == "__main__":
    # 独立入口：尝试读 today_matches.csv / fixture_with_odds.csv
    for name in ["today_matches.csv", "fixture_with_odds.csv"]:
        print(f"\n===== 测试 {name} =====")
        _quick_check_csv(name)


# ============================================================
# 世界杯小组赛自动战意计算系统
#
# 设计思路：
#   粗颗粒（赛事关键词）→ 细颗粒（实时积分+剩余赛程）
#   - 第3轮前：根据积分表 + 剩余对手自动算出每队战意等级
#   - 第1/2轮：直接用赛事级战意（正常）
#   - 手动 status 字段优先：若 CSV 里填了 "必须赢" 等明确状态，以它为准
#
# 战意等级 → risk_score 映射：
#   锁定第一 (+0) / 争第一 (+0) / 必须赢 (+0)          → 战意极高，无额外风险
#   打平出线 (+3)                                       → 有保平风险，爆冷概率略升
#   争出线 (+1) / 复杂形势 (+1)                          → 正常比赛
#   轮换风险 (+4)                                        → 最危险！强队可能轮换主力
#   淘汰队不稳 (+2)                                      → 已出局队战意不明
#   未知 (+0)                                            → 默认
# ============================================================

MOTIVATION_SITUATIONS = {
    "锁定第一":    (3, 0, "锁定小组第一，战意极高"),
    "争第一":      (3, 0, "已出线但争第一，战意极高"),
    "必须赢":      (3, 0, "必须赢才能出线，战意极高"),
    "打平出线":    (2, 3, "平局即可出线，有保平风险"),
    "争出线":      (2, 1, "需争取胜/平，战意正常"),
    "复杂形势":    (2, 1, "需看其他比赛结果，战意正常"),
    "轮换风险":    (1, 4, "已确定出线/淘汰，可能轮换主力"),
    "淘汰队不稳":  (0, 2, "已淘汰队，战意不稳定"),
    "未知":        (2, 0, "小组赛早期，无明确战意信号"),
}

GROUP_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "world_cup_group_table.csv")


def load_group_standings(path=None):
    """
    读世界杯小组积分表。不存在 / 空时返回空 DataFrame，不影响主流程。

    需要的列：group, team, played, points, goals_for, goals_against, goal_diff, status
    可选列：remaining_opponents (逗号分隔的对手球队名，第3轮自动计算用)
    """
    p = path or GROUP_TABLE_PATH
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()
    if df.empty:
        return df
    required = ["group", "team", "played", "points", "goals_for",
                "goals_against", "goal_diff", "status"]
    for col in required:
        if col not in df.columns:
            df[col] = ""
    for col in ["played", "points", "goals_for", "goals_against", "goal_diff"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["team"] = df["team"].astype(str).str.strip()
    df["group"] = df["group"].astype(str).str.strip()
    df["status"] = df["status"].astype(str).str.strip()
    return df


def _team_situation_from_points(group_teams, team_name):
    """
    纯算法：基于小组内各队当前积分，推断 team_name 的形势。

    输入 group_teams: DataFrame rows (同一小组)，每行为一队
    返回: (situation, morale_level, risk_adj, desc)
    """
    if group_teams is None or len(group_teams) == 0:
        return "未知", 2, 0, "无小组积分数据"

    team = group_teams[group_teams["team"] == team_name]
    if len(team) == 0:
        return "未知", 2, 0, f"{team_name} 不在积分表中"

    me = team.iloc[0]
    my_pts = int(me["points"])
    my_played = int(me["played"])
    my_remaining = max(0, 3 - my_played)  # 世界杯小组赛每队 3 场

    # 其他队
    others = group_teams[group_teams["team"] != team_name].copy()
    if len(others) == 0:
        return "未知", 2, 0, "小组内只有一支球队"

    other_pts = others["points"].astype(int).tolist()
    other_names = others["team"].astype(str).tolist()
    other_played = others["played"].astype(int).tolist()
    other_remaining = [max(0, 3 - p) for p in other_played]

    # —— 核心判断：当前点 + 剩余比赛的上/下限 ——
    my_best = my_pts + my_remaining * 3
    my_worst = my_pts
    other_best = [p + r * 3 for p, r in zip(other_pts, other_remaining)]
    other_worst = other_pts[:]

    # 1) 锁定第一：即使全输，其他队即使全胜也追不上
    if my_worst > max(other_best):
        return "锁定第一", 3, 0, f"当前{my_pts}分，其他队最高可{max(other_best)}分"

    # 2) 已出线：即使最后一轮输球，也至少是第2名
    #    简化判断：my_worst > 其他队 best 的第2名以外
    #    更实用的简化：my_pts >= 7 且其他队没人能超过我（即锁定前2）
    can_i_be_caught_by_two = 0
    for ob in other_best:
        if ob >= my_worst:
            can_i_be_caught_by_two += 1
    if can_i_be_caught_by_two <= 1 and my_pts >= 6:
        return "争第一", 3, 0, f"已出线（{my_pts}分），仍可争第一"
    if my_pts >= 7 and can_i_be_caught_by_two <= 1:
        return "争第一", 3, 0, f"已出线（{my_pts}分），仍可争第一"

    # 3) 淘汰：即使我全赢，也进不了前2
    #    需要至少两个球队当前点 ≥ my_best
    teams_above_or_tie = sum(1 for p in other_pts if p >= my_best)
    if teams_above_or_tie >= 2:
        return "淘汰队不稳", 0, 2, f"最佳终分{my_best}仍落后多队"

    # 4) 必须赢才能出线：my_best 刚好能挤进去但 my_worst 不行
    if my_remaining >= 1 and my_pts + 3 > sum(1 for p in other_pts if p > my_pts + 3) + 2:
        # rough: if +3 puts us in contention but not +1
        pass  # handled below with more specific cases

    # 5) 打平即可出线：平局 +1 分就够
    #    简化判断：my_pts + 1 能进前 2（考虑其他队最好情况）
    if my_remaining >= 1:
        my_if_draw = my_pts + 1
        teams_still_above = sum(1 for p in other_best if p > my_if_draw)
        if teams_still_above <= 1:
            return "打平出线", 2, 3, f"平局{my_if_draw}分即可进前2"

    # 6) 必须赢才可能：只有 +3 才有机会
    if my_remaining >= 1:
        my_if_win = my_pts + 3
        teams_above_if_win = sum(1 for p in other_best if p > my_if_win)
        if teams_above_if_win <= 1 and my_pts + 3 >= max(other_pts):
            return "必须赢", 3, 0, f"需胜拿{my_if_win}分才能争前2"

    # 7) 轮换风险：已出线但无欲无求（净胜球/对赛关系也大概率稳前2）
    if my_pts >= 6 and can_i_be_caught_by_two == 0:
        return "轮换风险", 1, 4, f"积{my_pts}分已无争名压力"

    # 8) 争出线：有机会但不绝对
    if 3 <= my_pts <= 6:
        return "争出线", 2, 1, f"{my_pts}分，仍需争取"

    # 9) 复杂形势：默认
    return "复杂形势", 2, 1, f"当前{my_pts}分，需看其他场次结果"


def calculate_team_motivation(group_name, team_name, standings_df=None,
                              manual_status=None):
    """
    综合判断一支球队的战意等级（世界杯小组赛用）。

    优先级：
        1) 手动 status 字段（CSV 中填了则直接用）
        2) 积分表计算（played ≥ 1 时有效；0 场即赛前一律未知）
        3) 默认战意正常

    返回: (situation, morale_level, risk_adj, description)
    """
    # 1. 手动 status 优先（用户在 CSV 填了 "必须赢" 等）
    if manual_status and manual_status and str(manual_status).strip() not in ("", "未知", "nan"):
        ms = str(manual_status).strip()
        for key in ["必须赢", "生死战", "争出线"]:
            if key in ms:
                return "必须赢", 3, 0, f"手动标记：{ms}"
        if "打平" in ms or "默契" in ms:
            return "打平出线", 2, 3, f"手动标记：{ms}"
        if "锁定" in ms or "已出线" in ms or "争第一" in ms or "争头名" in ms:
            return "争第一", 3, 0, f"手动标记：{ms}"
        if "轮换" in ms:
            return "轮换风险", 1, 4, f"手动标记：{ms}"
        if "已淘汰" in ms or "出局" in ms:
            return "淘汰队不稳", 0, 2, f"手动标记：{ms}"
        # 无法识别的手动字符串 → 回退到算法
        pass

    # 2. 无积分表 → 未知
    if standings_df is None or standings_df.empty:
        return "未知", 2, 0, "无小组积分数据"
    if group_name and str(group_name).strip():
        gname = str(group_name).strip()
        g = standings_df[standings_df["group"] == gname]
        if g.empty:
            # 尝试不区分大小写的模糊匹配
            g = standings_df[standings_df["group"].astype(str).str.upper() == gname.upper()]
        if not g.empty:
            # 至少有 1 场比赛数据才用算法
            total_played = int(g["played"].sum())
            if total_played >= 1:
                return _team_situation_from_points(g, team_name)

    # 3. 默认
    return "未知", 2, 0, "小组赛早期或数据不足"


def calculate_match_morale(row, standings_df=None):
    """
    给一场比赛自动判断战意（针对世界杯小组赛第3轮）。

    流程：
      1) 非世界杯 / 非第3轮 → 返回 None（让调用方走默认逻辑）
      2) 读小组积分表 → 分别算主队、客队形势
      3) 返回双方中 "较高风险" 的那一侧

    返回: (home_situation, away_situation, match_risk_adj, combined_desc)
        match_risk_adj: 这场比赛要加到 risk_score 的额外分
        combined_desc: 人类可读的描述（用于 risk_tags）
    """
    if not isinstance(row, dict):
        # DataFrame row → 提取关键列
        league = ""
        for key in ["league", "联赛"]:
            try:
                val = row.get(key, "")
                league = str(val) if val is not None else ""
                if league:
                    break
            except Exception:
                continue
        home = ""
        for key in ["home_team", "主队", "home"]:
            try:
                v = row.get(key, "")
                if v is not None and str(v):
                    home = str(v).strip()
                    break
            except Exception:
                continue
        away = ""
        for key in ["away_team", "客队", "away"]:
            try:
                v = row.get(key, "")
                if v is not None and str(v):
                    away = str(v).strip()
                    break
            except Exception:
                continue
    else:
        league = str(row.get("league", row.get("联赛", "")))
        home = str(row.get("home_team", row.get("主队", ""))).strip()
        away = str(row.get("away_team", row.get("客队", ""))).strip()

    if "世界杯" not in str(league):
        return None, None, 0, ""
    if "第3轮" not in str(league) and "末轮" not in str(league):
        return None, None, 0, ""

    standings = standings_df if standings_df is not None else load_group_standings()
    if standings.empty:
        return None, None, 0, ""

    # 尝试从 league 字段推断小组（如 "世界杯小组赛A组第3轮"）
    group = ""
    for g_letter in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]:
        if f"{g_letter}组" in league:
            group = g_letter
            break

    # 分别计算两队形势
    home_sit, home_lvl, home_adj, home_desc = calculate_team_motivation(group, home, standings)
    away_sit, away_lvl, away_adj, away_desc = calculate_team_motivation(group, away, standings)

    # 没有明确数据 → 走默认
    if home_sit == "未知" and away_sit == "未知":
        return None, None, 0, ""

    match_adj = max(home_adj, away_adj)
    desc_parts = []
    if home_sit != "未知":
        desc_parts.append(f"{home}[{home_sit}]")
    if away_sit != "未知":
        desc_parts.append(f"{away}[{away_sit}]")
    return home_sit, away_sit, match_adj, "/".join(desc_parts)


def smart_morale_check(row, standings_df=None):
    """
    给 single_match_risk() 用的简化接口。返回 (morale_level, risk_tag)。

    优先级：
        1) 世界杯小组赛第3轮 → 用智能算法（calculate_match_morale）
        2) 否则 → 用原 judge_morale（赛事关键词）
    """
    league = ""
    for key in ["league", "联赛"]:
        try:
            v = row.get(key, "") if isinstance(row, dict) else (row[key] if key in row else "")
            if v is not None and str(v).strip():
                league = str(v).strip()
                break
        except Exception:
            continue

    # 世界杯第3轮：用智能算法
    if "世界杯" in league and ("第3轮" in league or "末轮" in league):
        home_sit, away_sit, match_adj, desc = calculate_match_morale(row, standings_df)
        if match_adj > 0:
            # 返回 (morale_level, risk_tag_text)
            if "轮换" in (home_sit or "") or "轮换" in (away_sit or ""):
                return 1, f"战意轮换风险（{desc}）"
            if "打平出线" in (home_sit or "") or "打平出线" in (away_sit or ""):
                return 2, f"战意保平（{desc}）"
            if "淘汰队不稳" in (home_sit or "") or "淘汰队不稳" in (away_sit or ""):
                return 1, f"战意不稳（{desc}）"
            return 2, ""  # 正常战意
        # 没有明确风险信号（战意正常或极高）
        return 3 if ("必须赢" in (home_sit or "") or "必须赢" in (away_sit or "")
                     or "争第一" in (home_sit or "") or "争第一" in (away_sit or "")
                     or "锁定第一" in (home_sit or "") or "锁定第一" in (away_sit or "")) else 2, ""

    # 默认：走原赛事关键词逻辑
    return judge_morale(league), ""


# 方便 daily_signal_filter.py 直接引用
__all__ = [
    "ODDS_CHANGE_RATIO", "HEAVY_FAVORITE_ODDS", "CLOSE_MATCH_ODDS",
    "COMPETITION_MORALE", "RISK_SCORE_NORMAL_MAX", "RISK_SCORE_HIGH_MIN",
    "single_match_risk", "add_risk_column", "judge_risk_status",
    "combo_risk_filter",
    "load_group_standings", "calculate_team_motivation", "calculate_match_morale",
    "smart_morale_check",
]

