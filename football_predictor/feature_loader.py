"""
feature_loader.py —— 读取真实攻防特征与伤停数据，生成球队综合实力系数

数据流：
  full_auto_data_pipeline.py
    └─> outputs/features/feat_{fixture_id}.csv
    └─> outputs/injury/inj_{fixture_id}.json
        └─> feature_loader.get_full_team_factor(home/away)
            └─> generate_daily_report.py 中的大小球与期望进球 λ 修正

若没有 fixture_id，也支持通过 date+team 近似匹配：
    get_factor_by_match(date, home_team)
    get_factor_by_match(date, away_team)

"""

import os
import json
import glob

import pandas as pd


FEATURE_DIR = "outputs/features"
INJURY_DIR = "outputs/injury"


os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(INJURY_DIR, exist_ok=True)


# ---------- 工具：读取单场特征 ----------
def load_team_feature(fixture_id):
    """
    读取单场球队攻防特征
    :return: dict {球队名: 特征字典}
    """
    feat_path = os.path.join(FEATURE_DIR, f"feat_{fixture_id}.csv")
    if not os.path.exists(feat_path):
        return {}
    df = pd.read_csv(feat_path, encoding="utf-8-sig")
    res = {}
    for _, row in df.iterrows():
        res[str(row["team"]).strip()] = row.to_dict()
    return res


# ---------- 工具：读取单场伤停 ----------
def load_injury(fixture_id):
    """读取单场伤停 JSON"""
    inj_path = os.path.join(INJURY_DIR, f"inj_{fixture_id}.json")
    if not os.path.exists(inj_path):
        return []
    try:
        with open(inj_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


# ---------- 工具：根据 date + team 反向查 fixture_id ----------
def find_fixture_id_by_match(date, team_name):
    """
    在 FEATURE_DIR 里遍历所有 feat_*.csv，匹配 date + team_name，返回 fixture_id
    """
    team_str = str(team_name).strip()
    for fp in glob.glob(os.path.join(FEATURE_DIR, "feat_*.csv")):
        try:
            df = pd.read_csv(fp, encoding="utf-8-sig")
            if df.empty:
                continue
            if str(df.iloc[0].get("date", "")).strip() != str(date).strip():
                continue
            teams = [str(t).strip() for t in df.get("team", [])]
            if team_str in teams:
                fname = os.path.basename(fp)
                return fname.replace("feat_", "").replace(".csv", "")
        except Exception:
            continue
    return None


# ---------- 核心：攻防效率系数 ----------
def calc_attack_coeff(team_feat):
    """
    基于射门/射正/控球率 计算进攻效率系数（用于修正泊松 λ）
    无数据时返回 1.0
    """
    if not team_feat:
        return 1.0
    shots = float(team_feat.get("shots", 0) or 0)
    shots_on = float(team_feat.get("shots_on_target", 0) or 0)
    poss_raw = team_feat.get("possession", 50)
    try:
        poss = float(str(poss_raw).replace("%", ""))
    except Exception:
        poss = 50.0

    shot_rate = shots_on / shots if shots > 0 else 0.5
    poss_norm = poss / 100.0

    coeff = (shot_rate * 0.6) + (poss_norm * 0.4)
    return max(0.4, min(1.6, coeff))


# ---------- 核心：伤停折减系数 ----------
def calc_injury_coeff(fixture_id, team_name):
    """
    计算伤停折减系数：伤停人数越多，系数越小
    返回 [0.6, 1.0]
    """
    inj_data = load_injury(fixture_id)
    if not inj_data:
        return 1.0

    team_inj = 0
    key_inj = 0
    for item in inj_data:
        tname = ""
        try:
            tname = str(item.get("team", {}).get("name", "")).strip()
        except Exception:
            tname = ""
        if tname == str(team_name).strip():
            team_inj += 1
            ptype = str(item.get("type", "")).lower()
            player = str(item.get("player", {}) if isinstance(item.get("player"), dict) else item.get("player", "")).lower()
            if "key" in ptype or "核心" in ptype or "forward" in player or "star" in player:
                key_inj += 1

    coeff = 1.0 - (team_inj * 0.06) - (key_inj * 0.05)
    return max(0.6, min(1.0, coeff))


# ---------- 对外：综合球队实力系数 ----------
def get_full_team_factor(fixture_id, team_name):
    """
    综合系数 = 进攻效率 * 伤停折减系数
    直接供给 胜平负模型 / 进球数(泊松λ)模型
    """
    team_feats = load_team_feature(fixture_id)
    t_feat = team_feats.get(str(team_name).strip(), {})
    att_coeff = calc_attack_coeff(t_feat)
    inj_coeff = calc_injury_coeff(fixture_id, team_name)
    return round(att_coeff * inj_coeff, 3)


# ---------- 对外：按日期+队名近似找系数 ----------
def get_factor_by_match(date, team_name):
    """
    如果上游没有 fixture_id，用 date+team 近似匹配并返回综合系数；
    找不到就返回 1.0（不影响原模型）
    """
    fid = find_fixture_id_by_match(date, team_name)
    if fid is None:
        return 1.0, None
    factor = get_full_team_factor(fid, team_name)
    return factor, fid


# ---------- 诊断打印 ----------
def summary():
    feat_files = glob.glob(os.path.join(FEATURE_DIR, "feat_*.csv"))
    inj_files = glob.glob(os.path.join(INJURY_DIR, "inj_*.json"))
    print(f"[feature_loader] 攻防特征: {len(feat_files)} 场 | 伤停: {len(inj_files)} 场")
    return feat_files, inj_files


if __name__ == "__main__":
    summary()
