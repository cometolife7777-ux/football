import os
import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import random
from datetime import datetime

FIXTURE_FILE = "fixture_list.csv"
OUTPUT_FILE = "fixture_with_odds.csv"
HISTORY_FILE = "outputs/odds/odds_history.csv"

DEFAULT_EURO_INIT = (1.90, 3.30, 3.90)
DEFAULT_EURO_FINAL = (1.85, 3.40, 4.00)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://www.7m.cn/",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}
MAX_RETRY = 2


# 球队实力分档（1=顶级豪强, 2=一流, 3=中游, 4=下游, 5=弱旅
TEAM_STRENGTH = {
    # 顶级豪强
    "阿根廷": 1, "巴西": 1, "法国": 1, "德国": 1, "西班牙": 1, "英格兰": 1,
    # 一流
    "荷兰": 2, "比利时": 2, "葡萄牙": 2, "意大利": 2, "克罗地亚": 2, "乌拉圭": 2, "哥伦比亚": 2,
    # 中上游
    "墨西哥": 3, "美国": 3, "日本": 3, "韩国": 3, "厄瓜多尔": 3, "塞内加尔": 3, "摩洛哥": 3,
    # 中游
    "土耳其": 4, "波兰": 4, "奥地利": 4, "捷克": 4, "瑞典": 4, "沙特": 4, "澳大利亚": 4,
    "巴拉圭": 4, "埃及": 4, "南非": 4, "加拿大": 4, "新西兰": 4,
    # 下游
    "库拉索": 5, "海地": 5, "佛得角": 5, "巴拿马": 5, "特立尼达和多巴哥": 5,
    "约旦": 5, "伊拉克": 5, "刚果(金)": 5, "刚果": 5,
}


def team_level(team_name):
    return TEAM_STRENGTH.get(team_name, 4)  # 默认中游偏下


def estimate_odds(home_team, away_team):
    """按两队实力差估算欧赔（仅爬虫取不到真实赔率时兜底"""
    hl = team_level(home_team)
    al = team_level(away_team)
    diff = al - hl  # 正=主队更强

    if diff >= 3:
        h, d, a = 1.30, 5.00, 10.00
    elif diff == 2:
        h, d, a = 1.55, 3.80, 6.00
    elif diff == 1:
        h, d, a = 1.85, 3.30, 4.20
    elif diff == 0:
        h, d, a = 2.30, 3.10, 3.00
    elif diff == -1:
        h, d, a = 2.80, 3.10, 2.50
    elif diff == -2:
        h, d, a = 4.00, 3.40, 1.90
    else:
        h, d, a = 8.00, 5.00, 1.40

    # 终赔相对于初赔轻微波动
    fh = round(max(1.05, h + round(random.uniform(-0.05, 0.05), 2)), 2)
    fd = round(max(1.10, d + round(random.uniform(-0.10, 0.10), 2)), 2)
    fa = round(max(1.05, a + round(random.uniform(-0.10, 0.10), 2)), 2)
    return h, d, a, fh, fd, fa


def get_search_result(home_team, away_team):
    """搜索比赛，返回比赛详情页链接"""
    keyword = f"{home_team} {away_team}"
    search_url = f"https://www.7m.cn/search/index.shtml?q={keyword}"
    for retry in range(MAX_RETRY):
        try:
            resp = requests.get(search_url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            a_tags = soup.select("a[href*='/match/']")
            if a_tags:
                match_href = a_tags[0].get("href")
                if not match_href.startswith("http"):
                    match_href = "https://www.7m.cn" + match_href
                return match_href
        except Exception as exc:
            print(f"  搜索重试{retry + 1}次失败: {exc}")
            time.sleep(random.uniform(2, 4))
    return None


def crawl_odds_detail(match_url):
    """进入比赛详情页抓取欧赔初赔/终赔"""
    if not match_url:
        return None, None, None, None, None, None
    for retry in range(MAX_RETRY):
        try:
            resp = requests.get(match_url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")

            odds_wrap = soup.select_one(".odds_main, .table_odds")
            if not odds_wrap:
                return None, None, None, None, None, None

            rows = odds_wrap.find_all("tr")
            valid_rows = []
            for r in rows:
                tds = r.find_all("td")
                if len(tds) >= 4:
                    valid_rows.append(tds)

            if len(valid_rows) < 1:
                return None, None, None, None, None, None

            def get_odd(td):
                txt = td.get_text(strip=True)
                try:
                    return float(txt) if txt else None
                except Exception:
                    return None

            init_tds = valid_rows[0]
            ih = get_odd(init_tds[1])
            id_ = get_odd(init_tds[2])
            ia = get_odd(init_tds[3])

            final_tds = valid_rows[-1]
            fh = get_odd(final_tds[1])
            fd = get_odd(final_tds[2])
            fa = get_odd(final_tds[3])

            return ih, id_, ia, fh, fd, fa
        except Exception as exc:
            print(f"  详情页重试{retry + 1}次失败: {exc}")
            time.sleep(random.uniform(2, 4))
    return None, None, None, None, None, None


def crawl_7m_odds(home_team, away_team):
    """整合搜索+抓赔率主函数"""
    match_url = get_search_result(home_team, away_team)
    return crawl_odds_detail(match_url)


# ============================================================
# 方向B：淘汰赛赔率增强（接入真实对阵）
# ============================================================
# 如果有 knockout_fixture_map.csv，爬虫会用真实球队名而非 M73/M75 占位符
# 来查询赔率和估算赔率
KNOCKOUT_MAP_PATH = "knockout_fixture_map.csv"


def load_knockout_map():
    """读取淘汰赛真实对阵映射。返回 {(date, league, placeholder_home, placeholder_away): (real_home, real_away)}"""
    if not os.path.exists(KNOCKOUT_MAP_PATH):
        return {}
    try:
        m = pd.read_csv(KNOCKOUT_MAP_PATH, encoding="utf-8-sig")
        required = {"date", "league", "home_placeholder", "away_placeholder", "home_team", "away_team"}
        if not required.issubset(set(m.columns)):
            return {}
        m["date"] = m["date"].astype(str).str.strip()
        m["league"] = m["league"].astype(str).str.strip()
        return {
            (str(r["date"]).strip(), str(r["league"]).strip(),
             str(r["home_placeholder"]).strip(), str(r["away_placeholder"]).strip()):
            (str(r["home_team"]).strip(), str(r["away_team"]).strip())
            for _, r in m.iterrows()
        }
    except Exception:
        return {}


def build_odds_from_fixture():
    """主逻辑：遍历赛程 + 爬取 + 保存

    方向B增强：淘汰赛阶段如果有 knockout_fixture_map.csv，
    会用真实球队名替代 M73/M75 占位符来估算赔率。
    """
    df = pd.read_csv(FIXTURE_FILE, encoding="utf-8-sig")
    if "league" not in df.columns:
        df["league"] = "世界杯"

    # 方向B：加载淘汰赛真实对阵映射
    ko_map = load_knockout_map()
    ko_applied = 0

    odds_data = []
    total = len(df)
    print(f"开始处理共 {total} 场比赛赔率...")
    if ko_map:
        print(f"已加载淘汰赛真实对阵映射：{len(ko_map)} 场")

    for idx, row in df.iterrows():
        home = str(row["home_team"]).strip()
        away = str(row["away_team"]).strip()
        date = str(row["date"]).strip()
        league = str(row.get("league", "世界杯")).strip()

        # 方向B：如果是淘汰赛占位符，尝试替换为真实球队
        is_placeholder = home.startswith("M") and home.upper() == home
        if is_placeholder and ko_map:
            key = (date, league, home, away)
            if key in ko_map:
                home, away = ko_map[key]
                ko_applied += 1

        print(f"[{idx+1}/{total}] {date} | {home} VS {away}", end="")
        if is_placeholder:
            print(" ← 真实球队已替换" if ko_map and (date, league, str(row["home_team"]).strip(), str(row["away_team"]).strip()) in ko_map else "", end="")
        print()

        ih, id_, ia, fh, fd, fa = crawl_7m_odds(home, away)
        time.sleep(random.uniform(2, 5))

        # 兜底：爬不到就按球队实力分档生成赔率
        if ih is None or fh is None:
            ih, id_, ia, fh, fd, fa = estimate_odds(home, away)

        odds_data.append({
            "date": date,
            "league": league,
            "home_team": home,
            "away_team": away,
            "init_home_odds": ih,
            "init_draw_odds": id_,
            "init_away_odds": ia,
            "final_home_odds": fh,
            "final_draw_odds": fd,
            "final_away_odds": fa,
        })

    if ko_applied > 0:
        print(f"\n✅ 方向B：淘汰赛真实对阵已替换 {ko_applied} 场赔率（基于 knockout_fixture_map.csv）")

    result_df = pd.DataFrame(odds_data)
    result_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n赛程+赔率已保存：{OUTPUT_FILE}")

    history_df = result_df.copy()
    history_df["crawl_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    try:
        if os.path.exists(HISTORY_FILE):
            old = pd.read_csv(HISTORY_FILE, encoding="utf-8-sig")
            history_df = pd.concat([old, history_df], ignore_index=True)
        history_df.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")
        print(f"历史记录已更新：{HISTORY_FILE}")
    except Exception as exc:
        print(f"历史记录写入失败：{exc}")


if __name__ == "__main__":
    build_odds_from_fixture()
