"""
data_merge_standard.py —— Football-Data 原始数据 → 系统标准格式 matches.csv

标准格式字段:
    date        比赛日期(标准格式: yyyy-MM-dd)
    league      联赛名称
    home_team   主队
    away_team   客队
    home_score  主队进球
    away_score  客队进球
    home_goals  主队进球(与 home_score 相同)
    away_goals  客队进球(与 away_score 相同)
    home_odds   主胜赔率(优先 AvgH, 退化到 B365H)
    draw_odds   平局赔率(优先 AvgD, 退化到 B365D)
    away_odds   客胜赔率(优先 AvgA, 退化到 B365A)
    result      赛果(1=主胜, 0=平局, -1=客胜)

数据源:
    1. data/raw/football_full_data_2015_20260610/football-data/*/*.csv
    2. data/raw/football_all_2015_20260610/*/*.csv
    3. data/raw/football_2015_2026_0610/*/*.csv
"""

import os
import re
import glob
import pandas as pd
from pathlib import Path
from datetime import datetime


# ========= 联赛代码 → 中文名映射 =========
DIV_TO_LEAGUE = {
    "E0": "英超", "E1": "英冠", "E2": "英甲", "E3": "英乙", "EC": "英议联",
    "SP1": "西甲", "SP2": "西乙",
    "I1": "意甲", "I2": "意乙",
    "D1": "德甲", "D2": "德乙",
    "F1": "法甲", "F2": "法乙",
    "P1": "葡超",
    "N1": "荷甲",
    "B1": "比甲",
    "SC0": "苏超",
    "T1": "土超",
    "G1": "希超",
    "CL": "欧冠", "EL": "欧联",
}

# ========= 输入目录优先级(同名联赛去重用) =========
INPUT_DIRS = [
    "data/raw/football_full_data_2015_20260610/football-data",
    "data/raw/football_all_2015_20260610",
    "data/raw/football_2015_2026_0610",
]

OUTPUT_PATH = "data/raw/matches.csv"


def parse_fd_date(date_str):
    """Football-Data 日期格式多样化，统一成 yyyy-MM-dd."""
    if pd.isna(date_str) or not str(date_str).strip():
        return None
    s = str(date_str).strip()
    # 尝试多种格式
    formats = ["%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d.%m.%Y"]
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    # 尝试 pandas 兜底
    try:
        return pd.to_datetime(s, dayfirst=True).strftime("%Y-%m-%d")
    except Exception:
        return None


def infer_league(row, file_path):
    """从 Div 字段 + 文件名双渠道识别联赛名。"""
    div_val = str(row.get("Div", "")).strip() if pd.notna(row.get("Div")) else ""
    if div_val and div_val in DIV_TO_LEAGUE:
        return DIV_TO_LEAGUE[div_val]

    # 文件名兜底: 例如 英超_E0.csv
    filename = Path(file_path).stem
    match = re.search(r"([\u4e00-\u9fa5]+)", filename)
    if match:
        return match.group(1)

    return None


def pick_odds(row, col_preference):
    """按列优先级选一个非空赔率值。"""
    for col in col_preference:
        if col in row.index and pd.notna(row[col]):
            try:
                val = float(row[col])
                if val > 1.0:
                    return round(val, 3)
            except (ValueError, TypeError):
                continue
    return None


def ftr_to_result(ftr):
    """FTR (H/D/A) → result (1/0/-1)"""
    if pd.isna(ftr):
        return None
    v = str(ftr).strip().upper()
    if v == "H":
        return 1
    if v == "D":
        return 0
    if v == "A":
        return -1
    return None


def compute_result_from_goals(hg, ag):
    """从进球数反算 result, 作为 FTR 缺失时的兜底。"""
    try:
        if pd.isna(hg) or pd.isna(ag):
            return None
        hg_i = int(hg)
        ag_i = int(ag)
        if hg_i > ag_i:
            return 1
        if hg_i == ag_i:
            return 0
        return -1
    except (ValueError, TypeError):
        return None


def parse_football_data_csv(file_path):
    """解析一个 Football-Data 格式的 CSV 文件, 返回标准化 DataFrame."""
    try:
        df = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding="latin-1", low_memory=False)
    except Exception as e:
        print(f"  ⚠️  读取失败: {file_path} → {e}")
        return None

    if df.empty or "HomeTeam" not in df.columns:
        return None

    records = []
    for _, row in df.iterrows():
        home_team = str(row.get("HomeTeam", "")).strip() if pd.notna(row.get("HomeTeam")) else ""
        away_team = str(row.get("AwayTeam", "")).strip() if pd.notna(row.get("AwayTeam")) else ""
        if not home_team or not away_team:
            continue

        date_val = parse_fd_date(row.get("Date"))
        if not date_val:
            continue

        league = infer_league(row, file_path)
        if not league:
            continue

        # 进球
        try:
            home_goals = int(row["FTHG"]) if pd.notna(row.get("FTHG")) else None
        except (ValueError, TypeError):
            home_goals = None
        try:
            away_goals = int(row["FTAG"]) if pd.notna(row.get("FTAG")) else None
        except (ValueError, TypeError):
            away_goals = None

        # 赛果
        result = ftr_to_result(row.get("FTR"))
        if result is None and home_goals is not None and away_goals is not None:
            result = compute_result_from_goals(home_goals, away_goals)

        # 赔率（平均赔率优先）
        home_odds = pick_odds(row, ["AvgH", "MaxH", "B365H", "WHH", "PSH", "BWH"])
        draw_odds = pick_odds(row, ["AvgD", "MaxD", "B365D", "WHD", "PSD", "BWD"])
        away_odds = pick_odds(row, ["AvgA", "MaxA", "B365A", "WHA", "PSA", "BWA"])

        records.append({
            "date": date_val,
            "league": league,
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_goals,
            "away_score": away_goals,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds,
            "result": result,
        })

    if not records:
        return None

    return pd.DataFrame(records)


def collect_csv_files():
    """收集所有输入目录下的 CSV 文件。"""
    all_files = []
    for d in INPUT_DIRS:
        if not os.path.isdir(d):
            continue
        files = sorted(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True))
        all_files.extend(files)
    # 去重: 用(联赛代码 + 赛季)作为 key
    seen = set()
    unique_files = []
    for fp in all_files:
        parent = Path(fp).parent.name  # 赛季目录, 如 2024-25
        stem = Path(fp).stem           # 如 英超_E0
        key = (parent, stem)
        if key not in seen:
            seen.add(key)
            unique_files.append(fp)
    return unique_files


def main():
    print("=" * 60)
    print("📦 数据合并与标准化: Football-Data → matches.csv")
    print("=" * 60)

    csv_files = collect_csv_files()
    print(f"\n共发现 {len(csv_files)} 个 CSV 文件")

    all_frames = []
    for i, fp in enumerate(csv_files, 1):
        rel = os.path.relpath(fp, start="data/raw")
        df = parse_football_data_csv(fp)
        if df is not None and len(df) > 0:
            all_frames.append(df)
            print(f"  [{i}/{len(csv_files)}] ✓ {rel} → {len(df)} 行")
        else:
            print(f"  [{i}/{len(csv_files)}] ✗ {rel} → 跳过")

    if not all_frames:
        print("\n❌ 没有可合并的数据")
        return

    # 合并
    merged = pd.concat(all_frames, ignore_index=True)
    print(f"\n🔍 原始合并结果: {len(merged)} 行")

    # 按日期排序
    merged = merged.sort_values(["date", "league", "home_team"], kind="mergesort").reset_index(drop=True)

    # 按 (date, league, home_team, away_team) 去重（保留第一条）
    before = len(merged)
    merged = merged.drop_duplicates(subset=["date", "league", "home_team", "away_team"], keep="first")
    after = len(merged)
    print(f"🗑️  去重: {before} → {after}（删除 {before - after} 条重复）")

    # 统计各联赛
    print("\n📊 各联赛场次:")
    league_counts = merged["league"].value_counts()
    for lg, cnt in league_counts.items():
        print(f"    {lg}: {cnt} 场")

    # 保存
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n✅ 已保存至: {OUTPUT_PATH}（共 {len(merged)} 行, 列: {len(merged.columns)}）")

    # 简单数据质量报告
    odds_missing = merged[["home_odds", "draw_odds", "away_odds"]].isna().any(axis=1).sum()
    result_missing = merged["result"].isna().sum()
    print(f"   - 赔率完整度: {((len(merged) - odds_missing) / len(merged) * 100):.2f}%")
    print(f"   - 赛果完整度: {((len(merged) - result_missing) / len(merged) * 100):.2f}%")
    print(f"   - 日期范围: {merged['date'].min()} ~ {merged['date'].max()}")


if __name__ == "__main__":
    main()
