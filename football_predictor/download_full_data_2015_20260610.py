# -*- coding: utf-8 -*-
"""
全量足球数据采集脚本

数据源：
    1. Football-Data：欧洲主流联赛、英冠、德乙、法乙、葡超
    2. FootyStats：北欧、亚洲、美洲联赛页面中的 CSV 下载链接
    3. 手动补充目录：中超、世界杯、欧洲杯

输出目录：
    data/raw/football_full_data_2015_20260610/

注意：
    - Football-Data 西甲一级联赛代码是 SP1，不是 SP。
    - Football-Data 当前 mmz4281 路径下欧冠 CL 多数赛季返回 404，欧联 EL 返回内容也可能不是有效 CSV。
    - FootyStats 页面提示自动化下载建议使用 API；本脚本只尝试抓取页面中公开出现的 CSV 链接。
"""

import os
import re
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


ROOT_DIR = "data/raw/football_full_data_2015_20260610"
os.makedirs(ROOT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}
REQ_DELAY = 1.2


SEASON_CODE_MAP = {
    "2015-16": "1516",
    "2016-17": "1617",
    "2017-18": "1718",
    "2018-19": "1819",
    "2019-20": "1920",
    "2020-21": "2021",
    "2021-22": "2122",
    "2022-23": "2223",
    "2023-24": "2324",
    "2024-25": "2425",
    "2025-26": "2526",
}


FD_BASE_URL = "https://www.football-data.co.uk/mmz4281/"
FD_LEAGUES = {
    "英超": "E0",
    "西甲": "SP1",
    "意甲": "I1",
    "德甲": "D1",
    "法甲": "F1",
    "英冠": "E1",
    "德乙": "D2",
    "法乙": "F2",
    "葡超": "P1",
    "欧冠": "CL",
    "欧联": "EL",
}


FS_LEAGUES = {
    "挪超": "https://footystats.org/norway/eliteserien/datasets",
    "荷乙": "https://footystats.org/netherlands/eerste-divisie/datasets",
    "日职联": "https://footystats.org/japan/j1-league/datasets",
    "日乙": "https://footystats.org/japan/j2-league/datasets",
    "韩K联": "https://footystats.org/south-korea/k-league-1/datasets",
    "奥超": "https://footystats.org/austria/bundesliga/datasets",
    "美职联": "https://footystats.org/usa/mls/datasets",
    "巴西甲": "https://footystats.org/brazil/serie-a/datasets",
    "解放者杯": "https://footystats.org/south-america/copa-libertadores/datasets",
}


def is_valid_csv(content: bytes) -> bool:
    if not content:
        return False
    head = content[:500].lower()
    if b"<html" in head or b"<!doctype" in head:
        return False
    first_line = content.splitlines()[0].decode("utf-8-sig", errors="ignore")
    return "," in first_line


def safe_filename(name: str) -> str:
    name = os.path.basename(urlparse(name).path) or "download.csv"
    name = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", name)
    return name if name.lower().endswith(".csv") else f"{name}.csv"


def download_file(url: str, save_path: str, validate_csv: bool = True) -> bool:
    try:
        response = requests.get(url, headers=HEADERS, timeout=20)
        response.raise_for_status()
        if validate_csv and not is_valid_csv(response.content):
            raise ValueError("返回内容不是有效 CSV")

        with open(save_path, "wb") as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"[失败] {url} | 错误: {str(e)}")
        return False


def crawl_football_data() -> tuple[int, int]:
    print("\n===== 开始爬取 Football-Data 欧洲主流联赛 =====")
    success_count = 0
    fail_count = 0

    for season_name, season_code in tqdm(SEASON_CODE_MAP.items(), desc="Football-Data"):
        season_dir = os.path.join(ROOT_DIR, "football-data", season_name)
        os.makedirs(season_dir, exist_ok=True)

        for league_name, league_code in FD_LEAGUES.items():
            file_url = urljoin(FD_BASE_URL, f"{season_code}/{league_code}.csv")
            save_name = f"{league_name}_{league_code}.csv"
            save_path = os.path.join(season_dir, save_name)

            if download_file(file_url, save_path, validate_csv=True):
                print(f"✅ {save_path}")
                success_count += 1
            else:
                fail_count += 1
            time.sleep(REQ_DELAY)

    print("===== Football-Data 爬取完成 =====")
    return success_count, fail_count


def extract_csv_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    links = []
    for link in soup.find_all("a", href=True):
        href = link.get("href", "")
        if ".csv" in href.lower():
            links.append(urljoin(base_url, href))
    return sorted(set(links))


def crawl_footystats() -> tuple[int, int, int]:
    print("\n===== 开始爬取 FootyStats 亚/美/北欧联赛 =====")
    success_count = 0
    fail_count = 0
    page_without_csv = 0

    for league_name, league_url in tqdm(FS_LEAGUES.items(), desc="FootyStats"):
        league_dir = os.path.join(ROOT_DIR, "footystats", league_name)
        os.makedirs(league_dir, exist_ok=True)

        try:
            response = requests.get(league_url, headers=HEADERS, timeout=20)
            response.raise_for_status()
            csv_links = extract_csv_links(response.text, league_url)

            if not csv_links:
                page_without_csv += 1
                print(f"[提示] {league_name} 页面未发现公开 CSV 链接：{league_url}")
                time.sleep(REQ_DELAY)
                continue

            for csv_url in csv_links:
                file_name = safe_filename(csv_url)
                save_path = os.path.join(league_dir, file_name)
                if download_file(csv_url, save_path, validate_csv=True):
                    print(f"✅ {save_path}")
                    success_count += 1
                else:
                    fail_count += 1
                time.sleep(REQ_DELAY)
        except Exception as e:
            fail_count += 1
            print(f"[联赛异常] {league_name} | {str(e)}")
            time.sleep(2)

    print("===== FootyStats 爬取完成 =====")
    return success_count, fail_count, page_without_csv


def create_empty_folder_for_extra() -> None:
    extra_folders = ["中超", "世界杯", "欧洲杯"]
    for folder in extra_folders:
        folder_path = os.path.join(ROOT_DIR, "manual_extra", folder)
        os.makedirs(folder_path, exist_ok=True)
    print("\n===== 已创建【中超 / 世界杯 / 欧洲杯】空文件夹，请手动放入 CSV =====")


def main():
    fd_success, fd_fail = crawl_football_data()
    fs_success, fs_fail, fs_no_csv = crawl_footystats()
    create_empty_folder_for_extra()

    print(f"\n✅ 全部爬虫执行完毕！数据根目录: {ROOT_DIR}")
    print("=" * 70)
    print("下载统计")
    print(f"Football-Data 成功: {fd_success} | 失败: {fd_fail}")
    print(f"FootyStats 成功: {fs_success} | 失败: {fs_fail} | 页面无公开 CSV: {fs_no_csv}")
    print("=" * 70)


if __name__ == "__main__":
    main()
