# -*- coding: utf-8 -*-
"""
Football-Data 批量下载脚本

下载范围：
    2015-16 至 2025-26

联赛：
    英超、西甲、意甲、德甲、法甲、葡超

输出目录：
    data/raw/football_2015_2026_0610/
"""

import os
from urllib.parse import urljoin

import requests


SAVE_DIR = "data/raw/football_2015_2026_0610"
os.makedirs(SAVE_DIR, exist_ok=True)


SEASONS = {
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


LEAGUES = {
    "英超": "E0",
    "西甲": "SP1",
    "意甲": "I1",
    "德甲": "D1",
    "法甲": "F1",
    "葡超": "P1",
}


BASE_URL = "https://www.football-data.co.uk/mmz4281/"


def download_csv(url: str, save_path: str) -> bool:
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()

        content = response.content
        if not content or b"<html" in content[:200].lower():
            raise ValueError("返回内容不是有效 CSV")

        with open(save_path, "wb") as f:
            f.write(content)
        print(f"✅ {save_path}")
        return True
    except Exception as e:
        print(f"❌ 失败 {url}: {e}")
        return False


def main():
    success_count = 0
    fail_count = 0

    for season_name, season_code in SEASONS.items():
        season_dir = os.path.join(SAVE_DIR, season_name)
        os.makedirs(season_dir, exist_ok=True)

        for league_name, league_code in LEAGUES.items():
            url = urljoin(BASE_URL, f"{season_code}/{league_code}.csv")
            save_path = os.path.join(season_dir, f"{league_name}_{league_code}.csv")

            if download_csv(url, save_path):
                success_count += 1
            else:
                fail_count += 1

    print("\n🎉 五大联赛 + 葡超 2015–2026-06-10 下载完成")
    print(f"成功: {success_count} 个文件")
    print(f"失败: {fail_count} 个文件")
    print(f"保存目录: {SAVE_DIR}")
    print("👉 挪超 / 解放者杯 / 世界杯 后续可用单独脚本合并")


if __name__ == "__main__":
    main()
