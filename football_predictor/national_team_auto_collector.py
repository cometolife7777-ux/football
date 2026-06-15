import pandas as pd
import requests
from io import StringIO
import os
import time

OUTPUT_NATIONAL_FILE = "national_team_ultimate.csv"
FINAL_MERGED_FILE = "full_history_matches.csv"

DATA_SOURCES = [
    {
        "name": "世界杯全量",
        "url": "https://raw.githubusercontent.com/jfjelstul/worldcup/master/data-csv/matches.csv",
        "cols": {
            "date": "match_date",
            "home": "home_team_name",
            "away": "away_team_name",
            "home_score": "home_team_score",
            "away_score": "away_team_score",
        },
    },
    {
        "name": "国际友谊赛/预选赛",
        "url": "https://raw.githubusercontent.com/martj42/international_results/master/results.csv",
        "fallback_url": "https://cdn.jsdelivr.net/gh/martj42/international_results@master/results.csv",
        "cols": {
            "date": "date",
            "home": "home_team",
            "away": "away_team",
            "home_score": "home_score",
            "away_score": "away_score",
        },
        "league_col": "tournament",
    },
]

DEF_HOME_ODDS = 2.5
DEF_DRAW_ODDS = 3.2
DEF_AWAY_ODDS = 2.5


def read_csv_with_retry(url, fallback_url=None, max_retries=3, timeout=120):
    """带重试的 CSV 读取，解决 GitHub raw 偶发超时。"""
    urls = [url]
    if fallback_url:
        urls.append(fallback_url)

    last_error = None
    for active_url in urls:
        for attempt in range(1, max_retries + 1):
            try:
                print(f"  (第{attempt}次尝试) 请求 {active_url}")
                headers = {"User-Agent": "football-predictor/1.0"}
                resp = requests.get(active_url, headers=headers, timeout=timeout)
                resp.raise_for_status()
                raw = pd.read_csv(StringIO(resp.text))
                return raw
            except Exception as exc:
                last_error = exc
                print(f"  ❌ 失败: {exc}")
                if attempt < max_retries:
                    wait = 3 * attempt
                    print(f"  {wait}秒后重试...")
                    time.sleep(wait)
        if fallback_url and active_url == url:
            print("  切换到备用 CDN 源...")
    raise last_error


def standardize_df(raw_df, league_name, cols_map, league_col=None):
    """把各数据源原始字段标准化为项目通用格式。"""
    df = raw_df.copy()

    # 日期
    df["date"] = pd.to_datetime(df[cols_map["date"]], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])

    # 队名
    df["home_team"] = df[cols_map["home"]].astype(str).str.strip()
    df["away_team"] = df[cols_map["away"]].astype(str).str.strip()

    # 比分
    for col in [cols_map["home_score"], cols_map["away_score"]]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[cols_map["home_score"], cols_map["away_score"]])

    df["home_goals"] = df[cols_map["home_score"]].astype(int)
    df["away_goals"] = df[cols_map["away_score"]].astype(int)
    df["home_score"] = df["home_goals"]
    df["away_score"] = df["away_goals"]

    # 赛果: 用 int 1/0/-1 和现有联赛数据一致
    def get_result(row):
        if row["home_goals"] > row["away_goals"]:
            return 1
        if row["home_goals"] < row["away_goals"]:
            return -1
        return 0

    df["result"] = df.apply(get_result, axis=1)

    # 赔率 (没有赔率的国家队数据 → 兜底)
    df["home_odds"] = DEF_HOME_ODDS
    df["draw_odds"] = DEF_DRAW_ODDS
    df["away_odds"] = DEF_AWAY_ODDS
    if league_col and league_col in df.columns:
        df["league"] = df[league_col].fillna(league_name).astype(str)
    else:
        df["league"] = league_name

    keep_cols = [
        "date", "league", "home_team", "away_team",
        "home_score", "away_score",
        "home_goals", "away_goals",
        "home_odds", "draw_odds", "away_odds",
        "result",
    ]
    return df[keep_cols]


def download_all_data():
    print("=" * 60)
    print(" 国家队历史数据自动采集器")
    print("=" * 60)

    all_frames = []
    for item in DATA_SOURCES:
        name = item["name"]
        url = item["url"]
        cols_map = item["cols"]
        print(f"\n→ {name}")
        try:
            raw = read_csv_with_retry(url, fallback_url=item.get("fallback_url"))
            std = standardize_df(raw, name, cols_map, league_col=item.get("league_col"))
            # 过滤：只保留 2000 年之后的比赛，避免过老的数据权重过高
            std["date_dt"] = pd.to_datetime(std["date"])
            std = std[std["date_dt"] >= "2000-01-01"].copy()
            std = std.drop(columns=["date_dt"])
            all_frames.append(std)
            print(f"  {len(std)} 场 (2000年后)")
        except Exception as exc:
            print(f"  ❌ {name} 失败: {exc}")

    if not all_frames:
        print("\n❌ 未获取到任何数据")
        return pd.DataFrame()

    national_df = pd.concat(all_frames, ignore_index=True)
    national_df = national_df.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
    national_df = national_df.sort_values("date").reset_index(drop=True)
    national_df.to_csv(OUTPUT_NATIONAL_FILE, index=False, encoding="utf-8")
    print(f"\n 国家队临时数据已保存至: {OUTPUT_NATIONAL_FILE}")
    print(f" 合计国家队比赛: {len(national_df)} 场")
    return national_df


def merge_to_main(national_df):
    print("\n" + "=" * 60)
    print(" 合并国家队数据 → 全量训练集")
    print("=" * 60)

    if not os.path.exists(FINAL_MERGED_FILE):
        print(f" 未找到 {FINAL_MERGED_FILE}，直接以国家队数据初始化")
        national_df.to_csv(FINAL_MERGED_FILE, index=False, encoding="utf-8")
        return

    main_df = pd.read_csv(FINAL_MERGED_FILE, encoding="utf-8")
    old_count = len(main_df)

    # 强制对齐列名类型（字符串去重依赖一致类型）
    merged = pd.concat([main_df, national_df], ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(FINAL_MERGED_FILE, index=False, encoding="utf-8")
    new_count = len(merged)

    print(f"原训练集: {old_count} 场")
    print(f"新增国家队: {new_count - old_count} 场")
    print(f"合并后总场次: {new_count} 场")
    print(f"\n 数据合并完成！")


if __name__ == "__main__":
    national = download_all_data()
    if not national.empty:
        merge_to_main(national)
        print("\n 全部流程结束！接下来可以执行:")
        print("   python retrain_model.py   # 重训模型")
        print("   python auto_main.py        # 生成当日信号")
