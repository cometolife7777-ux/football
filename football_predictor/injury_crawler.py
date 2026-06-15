"""
injury_crawler.py —— 球队伤停数据多源采集框架

功能：
1. 多数据源支持：雷速(leisu) / 球探(dsz) / 007(win007) / 手动覆盖(manual)
2. 球队名自动映射（中文译名 → 数据源原名）
3. 数据源权重与回退机制
4. 伤停可信度打分
5. 支持 --once 单次运行，或默认每小时循环运行
6. 手动覆盖数据（--manual 模式，直接从 manual_injury_data.csv 读取）

说明：
- 默认 source=template，不访问外部网站
- 使用 --source leisu / dsz / win007 时，先尝试网页抓取，失败自动回退模板
- 使用 --source manual 时，直接读取 outputs/injury/manual_injury_data.csv
"""

import argparse
import csv
import os
import random
import re
import time
import warnings
from datetime import datetime
from urllib.parse import quote

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:
    import schedule
except ImportError:
    schedule = None


warnings.filterwarnings("ignore")


INJURY_DB = "outputs/injury/team_injury_data.csv"
MANUAL_INJURY_DB = "outputs/injury/manual_injury_data.csv"
DEFAULT_MATCHES_PATH = "today_matches.csv"
TEAM_MAP_PATH = "outputs/injury/team_name_map.csv"
SOURCE_SCORE_PATH = "outputs/injury/source_quality_score.csv"

# 真实伤停 API 接入配置：
# - INJURY_API_URL：接口地址，支持 JSON 或 CSV 响应
# - INJURY_API_TOKEN：可选 Token，会以 Bearer Token 形式发送
# - INJURY_API_FORMAT：json/csv，默认 json
# - INJURY_API_TEAM_FIELD / INJURY_API_COUNT_FIELD / INJURY_API_KEY_FIELD：字段映射
INJURY_API_URL = os.getenv("INJURY_API_URL", "").strip()
INJURY_API_TOKEN = os.getenv("INJURY_API_TOKEN", "").strip()
INJURY_API_FORMAT = os.getenv("INJURY_API_FORMAT", "json").strip().lower()
INJURY_API_TEAM_FIELD = os.getenv("INJURY_API_TEAM_FIELD", "team_name").strip()
INJURY_API_COUNT_FIELD = os.getenv("INJURY_API_COUNT_FIELD", "injury_count").strip()
INJURY_API_KEY_FIELD = os.getenv("INJURY_API_KEY_FIELD", "key_player_out").strip()
INJURY_API_REMARK_FIELD = os.getenv("INJURY_API_REMARK_FIELD", "remark").strip()

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

INJURY_COLUMNS = ["team_name", "injury_count", "key_player_out", "update_time", "source", "remark", "confidence_score"]


# ============================================================
# 工具函数
# ============================================================

def ensure_dirs():
    os.makedirs(os.path.dirname(INJURY_DB), exist_ok=True)


def init_injury_db():
    """初始化伤停数据表，确保文件存在且列齐全。"""
    ensure_dirs()
    if not os.path.exists(INJURY_DB):
        pd.DataFrame(columns=INJURY_COLUMNS).to_csv(INJURY_DB, index=False, encoding="utf-8-sig")
        return
    try:
        df = pd.read_csv(INJURY_DB, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        pd.DataFrame(columns=INJURY_COLUMNS).to_csv(INJURY_DB, index=False, encoding="utf-8-sig")
        return
    changed = False
    for col in INJURY_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in ["team_name", "update_time", "source", "remark"] else 0
            changed = True
    if changed:
        df = df[INJURY_COLUMNS]
        df.to_csv(INJURY_DB, index=False, encoding="utf-8-sig")


def load_target_teams(matches_path=DEFAULT_MATCHES_PATH):
    """从当日比赛文件提取参赛球队。"""
    if not os.path.exists(matches_path):
        return []
    df = pd.read_csv(matches_path, encoding="utf-8-sig")
    if "home_team" not in df.columns or "away_team" not in df.columns:
        return []
    teams = pd.concat([df["home_team"], df["away_team"]]).dropna().astype(str).str.strip()
    return [t for t in teams.unique().tolist() if t]


# ============================================================
# 球队名映射系统（中文译名 → 数据源原名）
# ============================================================

TEAM_NAME_MAP = {
    # 国家队
    "德国": ["德国", "Germany", "德意志", "Germany national team"],
    "法国": ["法国", "France", "法兰西"],
    "西班牙": ["西班牙", "Spain", "España"],
    "英格兰": ["英格兰", "England", "英国队"],
    "巴西": ["巴西", "Brazil", "Brasil"],
    "阿根廷": ["阿根廷", "Argentina"],
    "葡萄牙": ["葡萄牙", "Portugal"],
    "荷兰": ["荷兰", "Netherlands", "Holland"],
    "比利时": ["比利时", "Belgium"],
    "克罗地亚": ["克罗地亚", "Croatia"],
    "意大利": ["意大利", "Italy", "Italia"],
    "墨西哥": ["墨西哥", "Mexico"],
    "韩国": ["韩国", "South Korea", "Korea Republic"],
    "日本": ["日本", "Japan"],
    "土耳其": ["土耳其", "Turkey", "Türkiye"],
    "美国": ["美国", "USA", "United States", "America"],
    "澳大利亚": ["澳大利亚", "Australia", "澳洲"],
    "摩洛哥": ["摩洛哥", "Morocco"],
    "塞内加尔": ["塞内加尔", "Senegal"],
    "乌拉圭": ["乌拉圭", "Uruguay"],
    "哥伦比亚": ["哥伦比亚", "Colombia"],
    "厄瓜多尔": ["厄瓜多尔", "Ecuador"],
    "波兰": ["波兰", "Poland"],
    "奥地利": ["奥地利", "Austria"],
    "瑞典": ["瑞典", "Sweden"],
    "苏格兰": ["苏格兰", "Scotland"],
    "巴拉圭": ["巴拉圭", "Paraguay"],
    "埃及": ["埃及", "Egypt"],
    "沙特": ["沙特", "沙特阿拉伯", "Saudi Arabia"],
    "约旦": ["约旦", "Jordan"],
    "佛得角": ["佛得角", "Cape Verde"],
    "刚果(金)": ["刚果(金)", "刚果金", "DR Congo", "Congo DR"],
    "海地": ["海地", "Haiti"],
    "巴拿马": ["巴拿马", "Panama"],
    "突尼斯": ["突尼斯", "Tunisia"],
    "加拿大": ["加拿大", "Canada"],
    "新西兰": ["新西兰", "New Zealand"],
    "库拉索": ["库拉索", "Curacao"],
    "特立尼达和多巴哥": ["特立尼达和多巴哥", "Trinidad and Tobago", "特多"],
    "伊拉克": ["伊拉克", "Iraq"],
    "南非": ["南非", "South Africa"],
    "捷克": ["捷克", "Czech Republic", "Czechia"],
}


def load_team_map():
    """加载扩展的球队名映射（CSV + 内置字典）。"""
    result = {k: list(v) for k, v in TEAM_NAME_MAP.items()}
    if os.path.exists(TEAM_MAP_PATH):
        try:
            df = pd.read_csv(TEAM_MAP_PATH, encoding="utf-8-sig")
            if "standard_name" in df.columns and "alias" in df.columns:
                for _, row in df.iterrows():
                    std = str(row["standard_name"]).strip()
                    alias = str(row["alias"]).strip()
                    if std and alias:
                        result.setdefault(std, []).append(alias)
        except Exception:
            pass
    return result


def match_team_name(target_team, candidate_team, team_map):
    """模糊匹配球队名。"""
    if not target_team or not candidate_team:
        return False
    target = str(target_team).strip().lower()
    candidate = str(candidate_team).strip().lower()
    if target == candidate:
        return True
    # 检查别名映射
    aliases = team_map.get(target_team, [])
    for alias in aliases:
        if candidate in alias.lower() or alias.lower() in candidate:
            return True
    # 简化：包含检查
    if target in candidate or candidate in target:
        if len(target) >= 2 and len(candidate) >= 2:
            return True
    return False


# ============================================================
# 数据源1：雷速（leisu）
# ============================================================

LEISU_URL = "https://www.leisu.com/injury/"


def crawl_leisu(target_teams=None, team_map=None):
    """雷速伤停页面抓取。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    results = []
    team_map = team_map or load_team_map()
    try:
        resp = requests.get(LEISU_URL, headers=HEADERS, timeout=15)
        resp.encoding = "utf-8"
        soup = BeautifulSoup(resp.text, "lxml")

        # 多种可能的页面结构
        selectors = [
            "div.injury-list > ul > li",
            ".injury-list li",
            "ul.injury-list li",
            ".team-injury-item",
            "[class*='injury'] li",
        ]
        items = []
        for sel in selectors:
            items = soup.select(sel)
            if items:
                break

        for item in items:
            team_el = item.select_one("span.team-name, .team, .team-name, h4, h3")
            if team_el is None:
                # 尝试拿第一个 span 或 div
                team_el = item.select_one("span, div")
            if team_el is None:
                continue
            team_name = team_el.get_text(strip=True)
            if not team_name or len(team_name) > 20:
                continue

            # 提取伤停数字
            text = item.get_text(" ", strip=True)
            nums = re.findall(r"(\d+)\s*人|伤停[:：]?\s*(\d+)|缺席[:：]?\s*(\d+)|缺阵[:：]?\s*(\d+)", text)
            injury_count = 0
            for m in nums:
                for n in m:
                    if n:
                        injury_count = max(injury_count, int(n))
                        break

            key_out = 0
            for kw in ["核心", "主力", "头号", "射手", "队长"]:
                if kw in text:
                    key_out = 1
                    break

            matched = False
            if target_teams:
                for tt in target_teams:
                    if match_team_name(tt, team_name, team_map):
                        matched = True
                        break
            else:
                matched = True

            if matched:
                results.append({
                    "team_name": team_name,
                    "injury_count": injury_count,
                    "key_player_out": key_out,
                    "update_time": now,
                    "source": "leisu",
                    "remark": f"雷速伤停页: {text[:50]}",
                    "confidence_score": 0.7 if injury_count > 0 else 0.5,
                })

        time.sleep(random.uniform(1.5, 3.0))
    except Exception as exc:
        print(f"  雷速抓取异常: {exc}")
        return []
    return results


# ============================================================
# 数据源2：球探（dsz / 懂球帝风格）
# ============================================================

DSZ_SEARCH_URL = "https://www.dszuqiu.com/search?type=team&keyword="


def crawl_dsz(target_teams=None, team_map=None):
    """球探网伤停信息抓取。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    results = []
    team_map = team_map or load_team_map()
    teams_to_search = target_teams or []
    if not teams_to_search:
        return results

    sample_teams = teams_to_search[:8]  # 只抓前8支，避免超时
    for team in sample_teams:
        try:
            url = DSZ_SEARCH_URL + quote(team)
            resp = requests.get(url, headers=HEADERS, timeout=10)
            resp.encoding = "utf-8"
            text = resp.text

            injury_count = 0
            key_out = 0
            remark = ""

            # 查找伤停相关数字
            injury_matches = re.findall(r"伤停[:：]?\s*(\d+)|(\d+)\s*人.*?缺阵|缺席[:：]?\s*(\d+)", text)
            for m in injury_matches:
                for n in m:
                    if n and n.isdigit():
                        injury_count = max(injury_count, int(n))
                        break

            if "核心" in text or "主力" in text or "关键" in text:
                key_out = 1

            if injury_count > 0 or key_out > 0:
                results.append({
                    "team_name": team,
                    "injury_count": injury_count,
                    "key_player_out": key_out,
                    "update_time": now,
                    "source": "dsz",
                    "remark": f"球探网搜索: 伤停{injury_count}人",
                    "confidence_score": 0.6,
                })
            time.sleep(random.uniform(1.0, 2.0))
        except Exception as exc:
            print(f"  球探抓取 [{team}] 异常: {exc}")
            continue
    return results


# ============================================================
# 数据源3：007 体育
# ============================================================

WIN007_INJURY_URL = "http://jc.007.cn/Injury.aspx"


def crawl_win007(target_teams=None, team_map=None):
    """007 伤停页面抓取。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    results = []
    team_map = team_map or load_team_map()
    try:
        resp = requests.get(WIN007_INJURY_URL, headers=HEADERS, timeout=15)
        resp.encoding = "utf-8"
        soup = BeautifulSoup(resp.text, "lxml")

        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows:
                cells = row.find_all("td")
                if len(cells) < 2:
                    continue
                first_cell = cells[0].get_text(strip=True)
                all_text = " ".join(c.get_text(" ", strip=True) for c in cells)

                if len(first_cell) < 2 or len(first_cell) > 15:
                    continue

                injury_count = 0
                key_out = 0
                nums = re.findall(r"(\d+)\s*人|缺阵[:：]?\s*(\d+)|缺席[:：]?\s*(\d+)", all_text)
                for m in nums:
                    for n in m:
                        if n and n.isdigit():
                            injury_count = max(injury_count, int(n))
                            break
                if "核心" in all_text or "主力" in all_text:
                    key_out = 1

                matched = False
                if target_teams:
                    for tt in target_teams:
                        if match_team_name(tt, first_cell, team_map):
                            matched = True
                            break
                else:
                    matched = True

                if matched and (injury_count > 0 or key_out > 0):
                    results.append({
                        "team_name": first_cell,
                        "injury_count": injury_count,
                        "key_player_out": key_out,
                        "update_time": now,
                        "source": "win007",
                        "remark": f"007伤停: {all_text[:40]}",
                        "confidence_score": 0.65,
                    })

        time.sleep(random.uniform(1.5, 3.0))
    except Exception as exc:
        print(f"  007抓取异常: {exc}")
        return []
    return results


# ============================================================
# 数据源4：真实伤停 API（可配置）
# ============================================================

def _to_int(value, default=0):
    """安全转换为整数，兼容空值、布尔值和字符串。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    text = str(value).strip()
    if text in ["", "-", "None", "nan"]:
        return default
    nums = re.findall(r"-?\d+", text)
    if nums:
        return int(nums[0])
    return default


def _normalize_api_records(payload):
    """
    将 API 返回结果标准化为记录列表。

    支持结构：
    - [{...}, {...}]
    - {"data": [{...}]}
    - {"injuries": [{...}]}
    - {"teams": [{...}]}
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ["data", "injuries", "teams", "results", "items"]:
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def crawl_api(target_teams=None, team_map=None):
    """
    从可配置 API 拉取真实伤停数据。

    环境变量示例：
      export INJURY_API_URL="https://example.com/api/injuries"
      export INJURY_API_TOKEN="xxx"
      export INJURY_API_TEAM_FIELD="team"
      export INJURY_API_COUNT_FIELD="injuryCount"
      export INJURY_API_KEY_FIELD="keyPlayerOut"
    """
    if not INJURY_API_URL:
        return []

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    team_map = team_map or load_team_map()
    headers = dict(HEADERS)
    if INJURY_API_TOKEN:
        headers["Authorization"] = f"Bearer {INJURY_API_TOKEN}"

    try:
        resp = requests.get(INJURY_API_URL, headers=headers, timeout=20)
        resp.raise_for_status()

        if INJURY_API_FORMAT == "csv" or "text/csv" in resp.headers.get("Content-Type", ""):
            from io import StringIO
            df = pd.read_csv(StringIO(resp.text))
            records = df.to_dict(orient="records")
        else:
            records = _normalize_api_records(resp.json())
    except Exception as exc:
        print(f"  API 伤停源异常: {exc}")
        return []

    results = []
    for record in records:
        if not isinstance(record, dict):
            continue
        raw_team = str(record.get(INJURY_API_TEAM_FIELD, "")).strip()
        if not raw_team:
            continue

        matched_team = raw_team
        if target_teams:
            matched_team = None
            for tt in target_teams:
                if match_team_name(tt, raw_team, team_map):
                    matched_team = tt
                    break
            if matched_team is None:
                continue

        injury_count = max(0, _to_int(record.get(INJURY_API_COUNT_FIELD, 0)))
        key_player_out = max(0, _to_int(record.get(INJURY_API_KEY_FIELD, 0)))
        remark = str(record.get(INJURY_API_REMARK_FIELD, "API 实时伤停数据")).strip()

        results.append({
            "team_name": matched_team,
            "injury_count": injury_count,
            "key_player_out": key_player_out,
            "update_time": now,
            "source": "api",
            "remark": remark[:100],
            "confidence_score": 0.9,
        })

    return results


# ============================================================
# 数据源5：手动覆盖（最高优先级）
# ============================================================

def load_manual_injuries(target_teams=None):
    """从 manual_injury_data.csv 加载手动覆盖的伤停数据。"""
    if not os.path.exists(MANUAL_INJURY_DB):
        return []
    try:
        df = pd.read_csv(MANUAL_INJURY_DB, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return []
    if df.empty:
        return []

    required = ["team_name", "injury_count", "key_player_out"]
    for col in required:
        if col not in df.columns:
            return []

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    results = []
    for _, row in df.iterrows():
        team = str(row["team_name"]).strip()
        if target_teams and not any(match_team_name(team, t, {}) for t in target_teams):
            # 球队名匹配检查
            found = False
            for tt in target_teams:
                if team == tt:
                    found = True
                    break
            if not found:
                continue
        results.append({
            "team_name": team,
            "injury_count": int(row.get("injury_count", 0)),
            "key_player_out": int(row.get("key_player_out", 0)),
            "update_time": now,
            "source": "manual",
            "remark": str(row.get("remark", "手动录入")),
            "confidence_score": 1.0,
        })
    return results


# ============================================================
# 模板兜底数据源
# ============================================================

def generate_template_injuries(target_teams):
    """生成模板兜底数据（无外部访问时使用），加入少量启发式推断。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    # 基于传统强队伤病概率的启发式（强队关注度高，伤停信息更完整）
    heavy_injury_teams = {"德国", "巴西", "阿根廷", "英格兰", "克罗地亚", "比利时", "葡萄牙", "哥伦比亚", "法国", "西班牙"}
    light_injury_teams = {"荷兰", "意大利", "土耳其", "墨西哥", "韩国", "厄瓜多尔", "美国", "巴拉圭"}

    results = []
    for team in target_teams:
        injury_count = 0
        key_out = 0
        remark = "模板数据（无真实伤停源时）"
        if team in heavy_injury_teams:
            injury_count = 1
            key_out = 1
            remark = f"模板推测: {team} 传统伤停风险队"
        elif team in light_injury_teams:
            injury_count = 1
            remark = f"模板推测: {team} 轻量伤停风险"
        results.append({
            "team_name": team,
            "injury_count": injury_count,
            "key_player_out": key_out,
            "update_time": now,
            "source": "template",
            "remark": remark,
            "confidence_score": 0.3,
        })
    return results


# ============================================================
# 多源融合与去重
# ============================================================

SOURCE_PRIORITY = {
    "manual": 100,
    "api": 90,
    "leisu": 70,
    "win007": 60,
    "dsz": 50,
    "template": 10,
}


def merge_injury_data(source_results, target_teams):
    """合并多源伤停数据，按球队名聚合，取最高优先级+最高置信度。"""
    team_map = load_team_map()
    merged = {}

    for source_name, items in source_results.items():
        for item in items:
            team_name = item["team_name"]
            # 尝试匹配到目标球队
            matched_team = None
            for tt in target_teams:
                if match_team_name(tt, team_name, team_map):
                    matched_team = tt
                    break
            if matched_team is None:
                # 如果没有指定目标球队，或不匹配，仍保留原名（可能稍后被其他源覆盖）
                matched_team = team_name

            priority = SOURCE_PRIORITY.get(source_name, 0)
            conf = float(item.get("confidence_score", 0.5))

            if matched_team not in merged:
                merged[matched_team] = dict(item)
                merged[matched_team]["team_name"] = matched_team
                merged[matched_team]["_priority"] = priority
                merged[matched_team]["_confidence"] = conf
            else:
                existing = merged[matched_team]
                existing_priority = existing.get("_priority", 0)
                existing_conf = float(existing.get("_confidence", 0))
                # 优先级高的直接覆盖；同优先级则取置信度高的
                if priority > existing_priority:
                    merged[matched_team] = dict(item)
                    merged[matched_team]["team_name"] = matched_team
                    merged[matched_team]["_priority"] = priority
                    merged[matched_team]["_confidence"] = conf
                elif priority == existing_priority and conf > existing_conf:
                    merged[matched_team] = dict(item)
                    merged[matched_team]["team_name"] = matched_team
                    merged[matched_team]["_priority"] = priority
                    merged[matched_team]["_confidence"] = conf

    # 确保所有目标球队都有数据（用 template 填补）
    for tt in target_teams:
        if tt not in merged:
            template_item = generate_template_injuries([tt])[0]
            merged[tt] = template_item
            merged[tt]["_priority"] = SOURCE_PRIORITY["template"]
            merged[tt]["_confidence"] = 0.3

    # 清理辅助字段
    final_items = []
    for team, data in merged.items():
        clean = {}
        for col in INJURY_COLUMNS:
            if col == "confidence_score":
                clean[col] = round(float(data.get("_confidence", data.get("confidence_score", 0.5))), 2)
            else:
                clean[col] = data.get(col, "")
        final_items.append(clean)

    return final_items


# ============================================================
# 主采集流程
# ============================================================

def crawl_team_injury(matches_path=DEFAULT_MATCHES_PATH, source="auto"):
    """多源采集并更新球队伤停数据。"""
    print(f"【{datetime.now().strftime('%Y-%m-%d %H:%M')}】开始球队伤停数据采集 (source={source})")
    init_injury_db()

    target_teams = load_target_teams(matches_path)
    if not target_teams:
        print(f"  未找到参赛球队（{matches_path} 不存在或格式不符），尝试读取已存数据。")
        target_teams = []
    else:
        print(f"  目标球队数: {len(target_teams)} 队")

    source_results = {}

    if source == "manual":
        source_results["manual"] = load_manual_injuries(target_teams)
        if not source_results["manual"]:
            print("  ⚠️ 未找到 manual_injury_data.csv，运行 `python injury_crawler.py --init-manual`")
    elif source == "template":
        source_results["template"] = generate_template_injuries(target_teams)
    elif source == "api":
        print("  → 尝试 API 真实伤停源...")
        source_results["api"] = crawl_api(target_teams)
        print(f"    API 抓取到: {len(source_results['api'])} 队")
        if not source_results["api"]:
            print("    API 抓取为空，回退到模板")
            source_results["template"] = generate_template_injuries(target_teams)
    elif source == "leisu":
        print("  → 尝试雷速数据源...")
        source_results["leisu"] = crawl_leisu(target_teams)
        print(f"    雷速抓取到: {len(source_results['leisu'])} 队")
        if not source_results["leisu"]:
            print("    雷速抓取为空，回退到模板")
            source_results["template"] = generate_template_injuries(target_teams)
    elif source == "dsz":
        print("  → 尝试球探数据源...")
        source_results["dsz"] = crawl_dsz(target_teams)
        print(f"    球探抓取到: {len(source_results['dsz'])} 队")
        if not source_results["dsz"]:
            source_results["template"] = generate_template_injuries(target_teams)
    elif source == "win007":
        print("  → 尝试007数据源...")
        source_results["win007"] = crawl_win007(target_teams)
        print(f"    007抓取到: {len(source_results['win007'])} 队")
        if not source_results["win007"]:
            source_results["template"] = generate_template_injuries(target_teams)
    elif source == "auto":
        print("  → 多源自动抓取 (manual → api → leisu → win007 → dsz → template)...")
        # 手动优先
        source_results["manual"] = load_manual_injuries(target_teams)
        if source_results["manual"]:
            print(f"    手动覆盖: {len(source_results['manual'])} 队")
        # API
        source_results["api"] = crawl_api(target_teams)
        if INJURY_API_URL:
            print(f"    API: {len(source_results['api'])} 队")
        # 雷速
        source_results["leisu"] = crawl_leisu(target_teams)
        print(f"    雷速: {len(source_results['leisu'])} 队")
        # 007
        source_results["win007"] = crawl_win007(target_teams)
        print(f"    007: {len(source_results['win007'])} 队")
        # 球探
        source_results["dsz"] = crawl_dsz(target_teams)
        print(f"    球探: {len(source_results['dsz'])} 队")
        # 兜底
        source_results["template"] = generate_template_injuries(target_teams)
    else:
        source_results["template"] = generate_template_injuries(target_teams)

    # 合并
    final_data = merge_injury_data(source_results, target_teams)
    new_df = pd.DataFrame(final_data, columns=INJURY_COLUMNS)

    try:
        old_df = pd.read_csv(INJURY_DB, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        old_df = pd.DataFrame(columns=INJURY_COLUMNS)

    merge_df = pd.concat([old_df, new_df], ignore_index=True)
    merge_df = merge_df.drop_duplicates(subset=["team_name"], keep="last")
    merge_df = merge_df[INJURY_COLUMNS]
    merge_df.to_csv(INJURY_DB, index=False, encoding="utf-8-sig")

    inj_count = (merge_df["injury_count"] > 0).sum()
    key_count = (merge_df["key_player_out"] > 0).sum()
    print(f"  数据库球队数: {len(merge_df)} | 有伤停: {inj_count} | 核心缺阵: {key_count}")
    print(f"  ✅ 伤停数据更新完成: {INJURY_DB}\n")


def run_crawler(matches_path=DEFAULT_MATCHES_PATH, source="auto"):
    """每小时执行一次采集。"""
    if schedule is None:
        raise RuntimeError("缺少 schedule 包，循环采集不可用；可先使用 --once 单次采集")
    crawl_team_injury(matches_path, source=source)
    schedule.every(1).hours.do(crawl_team_injury, matches_path=matches_path, source=source)
    print("伤停采集器已启动：每小时执行一次。按 Ctrl+C 停止。")
    while True:
        schedule.run_pending()
        time.sleep(60)


# ============================================================
# 手动模板初始化
# ============================================================

def init_manual_db():
    """初始化 manual_injury_data.csv，供用户手动填入。"""
    ensure_dirs()
    teams = load_target_teams()
    if not teams:
        teams = list(TEAM_NAME_MAP.keys())[:20]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    for t in teams:
        rows.append({
            "team_name": t,
            "injury_count": 0,
            "key_player_out": 0,
            "update_time": now,
            "remark": "请根据真实伤停信息修改 injury_count 和 key_player_out",
        })
    df = pd.DataFrame(rows)
    df.to_csv(MANUAL_INJURY_DB, index=False, encoding="utf-8-sig")
    print(f"✅ 已初始化手动伤停模板: {MANUAL_INJURY_DB}")
    print(f"   共 {len(teams)} 支球队，请修改后运行: python injury_crawler.py --source manual --once")


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="球队伤停数据多源采集器")
    parser.add_argument("--matches", default=DEFAULT_MATCHES_PATH, help="当日比赛 CSV 路径")
    parser.add_argument(
        "--source",
        choices=["auto", "manual", "template", "api", "leisu", "dsz", "win007"],
        default="auto",
        help="数据源：auto(多源融合)/manual(手动)/api(真实接口)/template(模板)/leisu/win007/dsz",
    )
    parser.add_argument("--once", action="store_true", help="只执行一次采集，不进入循环")
    parser.add_argument("--init-manual", action="store_true", help="初始化手动伤停模板，然后退出")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.init_manual:
        init_manual_db()
        return
    if args.once:
        crawl_team_injury(args.matches, source=args.source)
    else:
        run_crawler(args.matches, source=args.source)


if __name__ == "__main__":
    main()
