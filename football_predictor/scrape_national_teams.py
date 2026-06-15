import pandas as pd
import requests
from datetime import datetime
import time
import random
import os

OUTPUT_FILE = "national_team_matches.csv"
FINAL_MERGED_FILE = "full_history_matches.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

LEAGUE_COLS = ["date", "league", "home_team", "away_team", "home_goals", "away_goals", "home_odds", "draw_odds", "away_odds", "result"]


def init_output_file():
    pd.DataFrame(columns=LEAGUE_COLS).to_csv(OUTPUT_FILE, index=False, encoding="utf-8")


def parse_date(date_str):
    try:
        dt = pd.to_datetime(date_str, dayfirst=True)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        try:
            return pd.to_datetime(date_str).strftime("%Y-%m-%d")
        except Exception:
            return None


def normalize_result(val):
    v = str(val).strip().upper()
    if v == "H": return 1
    if v == "D": return 0
    if v == "A": return -1
    try:
        f = float(val)
        if f > 0: return 1
        if f < 0: return -1
        return 0
    except Exception:
        return None


def safe_float_odds(row, candidate_cols):
    for c in candidate_cols:
        if c in row:
            try:
                v = float(str(row[c]).strip())
                if 1.0 < v < 100:
                    return round(v, 2)
            except Exception:
                pass
    return None


def try_download_csv(url):
    try:
        print(f"  → {url}")
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        from io import StringIO
        raw = pd.read_csv(StringIO(resp.text), encoding="utf-8", on_bad_lines="skip")
        return raw
    except Exception as exc:
        print(f"  ❌ 失败: {exc}")
        return None


def standardize(raw_df, league_name):
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    required = ["FTHG", "FTAG", "FTR"]
    for col in required:
        if col not in df.columns:
            print(f"  ⚠️  缺少必需列 {col}，跳过")
            return pd.DataFrame()

    date_col_candidates = [c for c in df.columns if c.lower() in ("date",)]
    date_col = date_col_candidates[0] if date_col_candidates else None

    rows = []
    for _, r in df.iterrows():
        date_str = parse_date(r.get(date_col)) if date_col else None
        if date_str is None: continue

        home_team = str(r.get("HomeTeam", "")).strip()
        away_team = str(r.get("AwayTeam", "")).strip()
        if not home_team or not away_team: continue

        try:
            home_goals = int(float(str(r.get("FTHG", "")).strip() or 0))
        except Exception:
            home_goals = 0
        try:
            away_goals = int(float(str(r.get("FTAG", "")).strip() or 0))
        except Exception:
            away_goals = 0

        result_code = normalize_result(r.get("FTR"))
        if result_code is None: continue

        home_odds = safe_float_odds(r, ["B365H", "AvgH", "MaxH", "PSH", "WHH", "VCH"]) or 2.5
        draw_odds = safe_float_odds(r, ["B365D", "AvgD", "MaxD", "PSD", "WHD", "VCD"]) or 3.2
        away_odds = safe_float_odds(r, ["B365A", "AvgA", "MaxA", "PSA", "WHA", "VCA"]) or 2.5

        rows.append({
            "date": date_str,
            "league": league_name,
            "home_team": home_team,
            "away_team": away_team,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "home_odds": home_odds,
            "draw_odds": draw_odds,
            "away_odds": away_odds,
            "result": result_code,
            "home_score": home_goals,
            "away_score": away_goals,
        })

    return pd.DataFrame(rows, columns=LEAGUE_COLS + ["home_score", "away_score"])


# (赛事名称, football-data 赛事编号, 赛季列表, 统一联赛名)
COMPETITIONS = [
    ("世界杯",   575,  [2018, 2022],           "世界杯"),
    ("欧洲杯",   581,  [2016, 2020, 2024],     "欧洲杯"),
    ("美洲杯",   610,  [2021, 2024],           "美洲杯"),
    ("非洲杯",   611,  [2019, 2021, 2023],     "非洲杯"),
    ("亚洲杯",   612,  [2019, 2023, 2024],     "亚洲杯"),
    ("国际友谊赛", 619, [2021, 2022, 2023, 2024], "国际友谊赛"),
    ("世预赛",   2601, [2024],                 "世界杯预选赛"),
]


def scrape_all():
    print("=" * 60)
    print("⚽ 国家队历史数据自动采集器")
    print("=" * 60)
    init_output_file()

    all_frames = []
    for name, l_id, years, league_name in COMPETITIONS:
        print(f"\n🏆 采集 {name} ...")
        for year in years:
            url = f"https://www.football-data.co.uk/data/{l_id}/{year}.csv"
            raw = try_download_csv(url)
            if raw is not None and not raw.empty:
                df = standardize(raw, league_name)
                if not df.empty:
                    print(f"  ✅ {name} {year}: {len(df)} 场")
                    all_frames.append(df)
            time.sleep(random.uniform(0.5, 1.2))

    if not all_frames:
        print("\n❌ 未采集到任何国家队数据")
        return

    national_df = pd.concat(all_frames, ignore_index=True)
    national_df = national_df.sort_values("date").reset_index(drop=True)
    national_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\n✅ 国家队比赛已保存到 {OUTPUT_FILE}（共 {len(national_df)} 场）")
    print("  按赛事分布:")
    print(national_df["league"].value_counts().to_string())

    # 合并到 full_history_matches.csv
    print("\n🔗 合并到 full_history_matches.csv...")
    try:
        if os.path.exists(FINAL_MERGED_FILE):
            existing_df = pd.read_csv(FINAL_MERGED_FILE, encoding="utf-8")
            merged = pd.concat([existing_df, national_df], ignore_index=True)
        else:
            merged = national_df.copy()

        before = len(merged)
        merged = merged.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
        merged = merged.sort_values("date").reset_index(drop=True)
        merged.to_csv(FINAL_MERGED_FILE, index=False, encoding="utf-8")
        print(f"✅ 合并完成，去重前 {before} 场 → 最终 {len(merged)} 场")
        print(f"   本次新增国家队比赛: {len(national_df)} 场")
    except Exception as exc:
        print(f"❌ 合并失败: {exc}")


def main():
    scrape_all()
    print("\n🎉 采集完成！现在可以运行:")
    print("   python3 retrain_model.py       # 重训模型")
    print("   python3 daily_signal_filter.py  # 生成当日信号")


if __name__ == "__main__":
    main()
