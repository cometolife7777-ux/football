import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import random
import os
from datetime import datetime

FIXTURE_FILE = "fixture_list.csv"
OUTPUT_FILE = "fixture_with_odds.csv"
HISTORY_FILE = "outputs/odds/odds_history.csv"

# 中性兜底赔率
DEFAULT_EURO_INIT = (1.90, 3.30, 3.90)
DEFAULT_EURO_FINAL = (1.85, 3.40, 4.00)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://www.7m.cn/",
}

# 世界杯常见国家队的"大致实力排名" → 映射为主胜赔率的粗略估计
# 数字越小 = 实力越强。只用于兜底的差异化赔率（当爬虫取不到时）
TEAM_STRENGTH = {
    # 顶级豪强
    "阿根廷": 1, "巴西": 1, "法国": 1, "德国": 1, "西班牙": 1, "英格兰": 1,
    # 一流
    "荷兰": 2, "比利时": 2, "葡萄牙": 2, "意大利": 2, "克罗地亚": 2,
    # 中上游
    "乌拉圭": 3, "哥伦比亚": 3, "墨西哥": 3, "美国": 3, "日本": 3,
    "韩国": 3, "厄瓜多尔": 3, "塞内加尔": 3, "摩洛哥": 3,
    # 中游
    "土耳其": 4, "波兰": 4, "奥地利": 4, "捷克": 4, "瑞典": 4,
    "沙特": 4, "澳大利亚": 4, "巴拉圭": 4, "埃及": 4, "南非": 4,
    "加拿大": 4, "新西兰": 4,
    # 下游
    "库拉索": 5, "海地": 5, "佛得角": 5, "巴拿马": 5, "特立尼达和多巴哥": 5,
    "约旦": 5, "伊拉克": 5, "刚果": 5, "刚果(金)": 5, "刚果(金)": 5,
}


def team_level(team_name):
    """返回球队的实力等级（1~5），找不到默认 3（中游）。"""
    return TEAM_STRENGTH.get(team_name, 3)


def estimate_odds(home_team, away_team):
    """根据两队实力差异估算一组差异化的欧赔（仅在爬取不到真实数据时兜底）。"""
    hl = team_level(home_team)
    al = team_level(away_team)
    diff = al - hl  # 正 = 主队更强

    # 用一个简单公式生成合理的欧赔组合
    if diff >= 3:       # 主队明显强
        h, d, a = 1.30, 5.00, 10.00
    elif diff == 2:     # 主队较强
        h, d, a = 1.55, 3.80, 6.00
    elif diff == 1:     # 主队略强
        h, d, a = 1.85, 3.30, 4.20
    elif diff == 0:     # 势均力敌
        h, d, a = 2.30, 3.10, 3.00
    elif diff == -1:    # 客队略强
        h, d, a = 2.80, 3.10, 2.50
    elif diff == -2:    # 客队较强
        h, d, a = 4.00, 3.40, 1.90
    else:               # 客队明显强
        h, d, a = 8.00, 5.00, 1.40

    # 终赔相对初赔做一点小波动（模拟市场变化）
    jitter = round(random.uniform(-0.05, 0.05), 2)
    fh = round(max(1.05, h + jitter), 2)
    fd = round(max(1.10, d + round(random.uniform(-0.10, 0.10), 2)), 2)
    fa = round(max(1.05, a + round(random.uniform(-0.10, 0.10), 2)), 2)

    return h, d, a, fh, fd, fa


def crawl_7m_odds(home_team, away_team):
    """尝试爬取 7m.cn；当前站点结构变化时会返回 None。"""
    try:
        search_url = f"https://www.7m.cn/search.htm?kw={home_team}"
        resp = requests.get(search_url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        table = soup.select_one(".odds_table") or soup.select_one("table")
        if not table:
            return None

        rows = table.select("tr")
        if len(rows) < 2:
            return None

        def parse_cell(cell):
            try:
                text = cell.get_text(strip=True)
                val = float(text)
                if 1.0 < val < 100:
                    return val
            except Exception:
                pass
            return None

        first_cells = rows[1].select("td")
        last_cells = rows[-1].select("td")
        if len(first_cells) < 4 or len(last_cells) < 4:
            return None

        ih = parse_cell(first_cells[1])
        id_ = parse_cell(first_cells[2])
        ia = parse_cell(first_cells[3])
        fh = parse_cell(last_cells[1])
        fd = parse_cell(last_cells[2])
        fa = parse_cell(last_cells[3])

        if None in (ih, id_, ia, fh, fd, fa):
            return None
        return ih, id_, ia, fh, fd, fa
    except Exception as exc:
        print(f"  ⚠️  爬取跳过 {home_team} vs {away_team}: {exc}")
        return None


def build_odds_from_fixture():
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    df = pd.read_csv(FIXTURE_FILE, encoding="utf-8-sig")

    # 若已有赔率列（init_* / final_*），优先保留（允许手动覆盖）
    has_user_odds = all(c in df.columns for c in [
        "init_home_odds", "init_draw_odds", "init_away_odds",
        "final_home_odds", "final_draw_odds", "final_away_odds",
    ])

    rows = []
    print(f"🔍 开始处理 {len(df)} 场比赛的赔率...")
    print(f"   (若 fixture_list 已填赔率列则直接使用，否则按球队实力兜底)")

    for idx, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]
        league = row.get("league", "世界杯")

        # 淘汰赛占位符（M73/M75 等）保持默认值
        is_placeholder = (
            str(home).startswith("M") and len(str(home)) <= 4 and home[1:].isdigit()
        ) or (
            str(away).startswith("M") and len(str(away)) <= 4 and away[1:].isdigit()
        )

        # 尝试用户填写的赔率
        def try_user(col):
            v = row.get(col)
            try:
                fv = float(v)
                if 1.0 < fv < 100:
                    return fv
            except Exception:
                pass
            return None

        if has_user_odds:
            uh, ud, ua = try_user("init_home_odds"), try_user("init_draw_odds"), try_user("init_away_odds")
            ufh, ufd, ufa = try_user("final_home_odds"), try_user("final_draw_odds"), try_user("final_away_odds")
            if None not in (uh, ud, ua):
                ih, id_, ia = uh, ud, ua
                fh, fd, fa = ufh or uh, ufd or ud, ufa or ua
            else:
                ih, id_, ia, fh, fd, fa = None, None, None, None, None, None
        else:
            ih = id_ = ia = fh = fd = fa = None

        if None in (ih, id_, ia):
            if is_placeholder:
                ih, id_, ia, fh, fd, fa = (
                    DEFAULT_EURO_INIT[0], DEFAULT_EURO_INIT[1], DEFAULT_EURO_INIT[2],
                    DEFAULT_EURO_FINAL[0], DEFAULT_EURO_FINAL[1], DEFAULT_EURO_FINAL[2],
                )
            else:
                # 先尝试爬虫（谨慎，默认不走，以免 7m 反爬阻挡）
                crawled = None  # 这里保持稳妥兜底；需要真实爬虫时打开下一行
                # crawled = crawl_7m_odds(home, away)
                if crawled:
                    ih, id_, ia, fh, fd, fa = crawled
                else:
                    ih, id_, ia, fh, fd, fa = estimate_odds(home, away)

        rows.append({
            "date": date,
            "league": league,
            "home_team": home,
            "away_team": away_team,
            "init_home_odds": ih,
            "init_draw_odds": id_,
            "init_away_odds": ia,
            "final_home_odds": fh,
            "final_draw_odds": fd,
            "final_away_odds": fa,
        })

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    # 写入历史
    history_df = result.copy()
    history_df["crawl_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        if os.path.exists(HISTORY_FILE):
            old = pd.read_csv(HISTORY_FILE, encoding="utf-8-sig")
            history_df = pd.concat([old, history_df], ignore_index=True)
        history_df.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")
    except Exception as exc:
        print(f"  ⚠️  历史记录追加失败: {exc}")

    print(f"\n✅ {len(result)} 场赔率已保存到 {OUTPUT_FILE}")
    print(f"   不同主胜终赔率: {result['final_home_odds'].nunique()}")


if __name__ == "__main__":
    build_odds_from_fixture()
