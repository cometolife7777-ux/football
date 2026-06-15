# -*- coding: utf-8 -*-
"""
===============================================================================
足球预测系统 · 真实数据抓取脚本
===============================================================================
作者：你
用途：从 www.football-data.co.uk 免费下载五大联赛的真实比赛数据
      （赛果 + 多家博彩公司赔率），转换为系统可识别的 matches.csv 格式。

为什么不用 soccerdata？
    soccerdata 依赖 TLS 指纹浏览器库，在某些网络环境下容易超时。
    本脚本直接 requests 下载 CSV，更稳、更快、零浏览器开销。

依赖安装（只需一次）：
    pip install pandas numpy requests

使用方法：
    # 1) 默认抓取 2023-24 和 2024-25 两个赛季，五大联赛
    python fetch_data.py

    # 2) 只抓最近 1 个赛季（最快，用于快速验证）
    python fetch_data.py --seasons 2024

    # 3) 抓英超+西甲 2018-2024 全部赛季
    python fetch_data.py --leagues ENG ESP --seasons 2018-2024

    # 4) 抓取后不自动覆盖 matches.csv，改保存到指定文件
    python fetch_data.py --output data/raw/my_matches.csv

抓取失败怎么办？
    - 重试几次（脚本已内置 5 次重试）
    - 如果某些联赛/赛季拿不到，脚本会跳过并提示你
    - 下次再跑同样的命令，它会继续补齐失败的部分（有缓存）
===============================================================================
"""

import os
import sys
import time
import argparse
from pathlib import Path

import pandas as pd
import requests


# ============================================================
# 1. 常量配置：联赛代码 → 中文名
# ============================================================
# football-data.co.uk 用两位大写字母做联赛代码：
#   E0 = 英超, SP1 = 西甲, D1 = 德甲, I1 = 意甲, F1 = 法甲
LEAGUE_MAP = {
    "ENG": {"code": "E0", "name": "英超"},
    "ESP": {"code": "SP1", "name": "西甲"},
    "GER": {"code": "D1", "name": "德甲"},
    "ITA": {"code": "I1", "name": "意甲"},
    "FRA": {"code": "F1", "name": "法甲"},
}

# 基础 URL（football-data.co.uk 的公共数据目录）
# 注意：赛季目录是 "2324" = 2023-24 赛季
BASE_URL = "https://www.football-data.co.uk/mmz4281"

# 数据目录
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 工具函数：下载 + 解析
# ============================================================
def season_to_dir(season: int) -> str:
    """把 2023 转成 '2324'，2024 转成 '2425'。"""
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def download_csv(url: str, retries: int = 5, timeout: int = 30) -> str:
    """
    带重试地下载一个 CSV，返回内容字符串。
    为了避免 "拿不到就一直卡"，设置了超时和重试。
    """
    for attempt in range(1, retries + 1):
        try:
            print(f"    [下载] 尝试 {attempt}/{retries}: {url}")
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.text) > 500:
                return resp.text
            print(f"    [警告] HTTP {resp.status_code}，内容长度 {len(resp.text)}")
        except requests.exceptions.Timeout:
            print(f"    [警告] 第 {attempt} 次超时，重试中...")
        except requests.exceptions.ConnectionError:
            print(f"    [警告] 第 {attempt} 次连接失败，重试中...")
        except Exception as e:
            print(f"    [警告] 第 {attempt} 次异常: {e}")
        time.sleep(2 * attempt)  # 指数退避：2s, 4s, 6s, 8s, 10s
    raise RuntimeError(f"下载失败（已重试 {retries} 次）: {url}")


def parse_raw_csv(text: str, league_name: str, season: int) -> pd.DataFrame:
    """
    把 football-data.co.uk 原始 CSV 转成系统期望的格式。
    原始列名示意（2023-24 英超）：
        Div, Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR,
        B365H, B365D, B365A,   <- Bet365 主平客赔率
        AvgH, AvgD, AvgA        <- 多家公司平均赔率（最稳，优先用它）

    输出列：
        league, date, home_team, away_team, home_score, away_score,
        home_odds, draw_odds, away_odds
    """
    from io import StringIO

    # 1) 读原始 CSV —— football-data 的编码是 latin-1，且字段没填满
    try:
        df_raw = pd.read_csv(StringIO(text), encoding="latin-1", on_bad_lines="skip")
    except Exception:
        df_raw = pd.read_csv(StringIO(text), encoding="utf-8", on_bad_lines="skip")

    if df_raw.empty:
        return pd.DataFrame()

    # 2) 列名统一小写去空格，防止后续匹配失败
    df_raw.columns = [str(c).strip() for c in df_raw.columns]

    # 3) 必须有的关键字段
    required = {"HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    # 某些老赛季字段可能不一样（比如全大写），做一个宽松匹配
    col_lower = {c.upper(): c for c in df_raw.columns}
    actual = {}
    for key in required:
        if key in df_raw.columns:
            actual[key] = key
        elif key.upper() in col_lower:
            actual[key] = col_lower[key.upper()]
        else:
            print(f"    [警告] 缺少字段 {key}，可用列：{df_raw.columns.tolist()}")
            return pd.DataFrame()

    # 4) 赔率源优先级：多家公司平均(AvgH/AvgD/AvgA) > Bet365(B365H/...)
    odds_source = None
    for cand in [("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A")]:
        h_col = next((c for c in df_raw.columns if c.upper() == cand[0].upper()), None)
        d_col = next((c for c in df_raw.columns if c.upper() == cand[1].upper()), None)
        a_col = next((c for c in df_raw.columns if c.upper() == cand[2].upper()), None)
        if h_col and d_col and a_col:
            odds_source = (h_col, d_col, a_col)
            print(f"    [赔率] 使用 {h_col}/{d_col}/{a_col}")
            break

    if odds_source is None:
        print("    [警告] 本文件没有赔率列，跳过")
        return pd.DataFrame()

    h_col, d_col, a_col = odds_source

    # 5) 日期列（原始里 Date 字段，格式可能是 "11/08/2023" 或 "2023-08-11"）
    date_col = next((c for c in df_raw.columns if c.upper() == "DATE"), None)
    if not date_col:
        return pd.DataFrame()

    # 6) 输出 DataFrame —— 基于 df_raw 的行，直接构造列（不要从空 DataFrame 构造）
    out = pd.DataFrame({
        "league": league_name,
        "date": pd.to_datetime(df_raw[date_col], dayfirst=True, errors="coerce").dt.strftime("%Y-%m-%d"),
        "home_team": df_raw[actual["HomeTeam"]].astype(str).str.strip(),
        "away_team": df_raw[actual["AwayTeam"]].astype(str).str.strip(),
        "home_score": pd.to_numeric(df_raw[actual["FTHG"]], errors="coerce").astype("Int64"),
        "away_score": pd.to_numeric(df_raw[actual["FTAG"]], errors="coerce").astype("Int64"),
        "home_odds": pd.to_numeric(df_raw[h_col], errors="coerce"),
        "draw_odds": pd.to_numeric(df_raw[d_col], errors="coerce"),
        "away_odds": pd.to_numeric(df_raw[a_col], errors="coerce"),
    })

    # 7) 过滤掉日期/比分/赔率无效的行
    out = out.dropna(subset=["date", "home_score", "away_score", "home_odds", "draw_odds", "away_odds"])
    out = out[(out["home_odds"] > 1.0) & (out["draw_odds"] > 1.0) & (out["away_odds"] > 1.0)]

    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    out["home_goals"] = out["home_score"]
    out["away_goals"] = out["away_score"]
    out["result"] = np.where(
        out["home_goals"] > out["away_goals"],
        1,
        np.where(out["home_goals"] < out["away_goals"], -1, 0),
    )

    print(f"    [解析] {league_name} {season}-{season+1} 拿到 {len(out)} 场有效比赛")
    return out


# ============================================================
# 3. 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="抓取五大联赛真实比赛数据（赛果+赔率）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  python fetch_data.py\n"
               "  python fetch_data.py --seasons 2024\n"
               "  python fetch_data.py --leagues ENG ESP --seasons 2018-2024\n"
    )
    parser.add_argument(
        "--leagues", nargs="+",
        default=["ENG", "ESP", "GER", "ITA", "FRA"],
        help="联赛代码：ENG/ESP/GER/ITA/FRA，用空格分隔（默认全部）"
    )
    parser.add_argument(
        "--seasons", nargs="+",
        default=["2023", "2024"],
        help="赛季起始年。可写 '2024' 单赛季，也可写 '2018-2024' 区间，或 '2018 2019 2020' 多个。"
    )
    parser.add_argument(
        "--output", default=str(RAW_DIR / "matches.csv"),
        help="输出文件路径（默认 data/raw/matches.csv）"
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="不使用本地缓存，强制重新下载"
    )
    args = parser.parse_args()

    # —— 解析赛季列表 ——
    seasons = []
    for token in args.seasons:
        if "-" in token:
            a, b = token.split("-", 1)
            seasons.extend(range(int(a), int(b) + 1))
        else:
            seasons.append(int(token))
    seasons = sorted(set(seasons))

    # —— 解析联赛列表 ——
    leagues = []
    for code in args.leagues:
        code = code.upper()
        if code not in LEAGUE_MAP:
            print(f"[跳过] 未知联赛代码: {code}（可用: {list(LEAGUE_MAP.keys())}）")
            continue
        leagues.append(code)
    if not leagues:
        print("没有可抓的联赛，退出。")
        sys.exit(1)

    print("=" * 60)
    print(f"[计划] 联赛: {leagues}")
    print(f"[计划] 赛季: {seasons}")
    print(f"[计划] 输出: {args.output}")
    print("=" * 60)

    # —— 抓取循环 ——
    all_dfs = []
    total_ok = 0
    total_fail = 0

    for league_code in leagues:
        info = LEAGUE_MAP[league_code]
        fd_code = info["code"]
        zh_name = info["name"]

        for season in seasons:
            season_dir = season_to_dir(season)
            url = f"{BASE_URL}/{season_dir}/{fd_code}.csv"

            # 缓存
            cache_file = CACHE_DIR / f"{league_code}_{season}.csv"
            cached_text = None
            if not args.no_cache and cache_file.exists():
                print(f"\n[{zh_name} {season}-{season+1}] 使用缓存 {cache_file.name}")
                cached_text = cache_file.read_text(encoding="latin-1")

            if cached_text is None:
                try:
                    print(f"\n[{zh_name} {season}-{season+1}] 下载中...")
                    text = download_csv(url)
                    # 保存到缓存
                    cache_file.write_text(text, encoding="latin-1")
                except Exception as e:
                    print(f"  ❌ 失败: {e}")
                    total_fail += 1
                    continue
            else:
                text = cached_text

            df = parse_raw_csv(text, zh_name, season)
            if not df.empty:
                all_dfs.append(df)
                total_ok += 1

    # —— 合并 + 保存 ——
    if not all_dfs:
        print("\n❌ 没有拿到任何数据，检查网络或尝试更多赛季/联赛。")
        sys.exit(1)

    merged = pd.concat(all_dfs, ignore_index=True)
    merged = merged.dropna(subset=["date", "home_score", "away_score", "home_odds", "draw_odds", "away_odds"])
    merged = merged.sort_values(["date", "league"]).reset_index(drop=True)

    merged.to_csv(args.output, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"✅ 抓取完成！")
    print(f"   - 成功抓取的联赛-赛季: {total_ok}")
    print(f"   - 失败的: {total_fail}")
    print(f"   - 总比赛数: {len(merged)} 场")
    print(f"   - 日期范围: {merged['date'].min()} ~ {merged['date'].max()}")
    print(f"   - 联赛分布:")
    print(merged["league"].value_counts().to_string())
    print(f"   - 保存到: {args.output}")
    print("=" * 60)
    print("\n下一步：")
    print(f"   python main.py")


if __name__ == "__main__":
    main()
