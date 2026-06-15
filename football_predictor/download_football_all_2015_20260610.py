# -*- coding: utf-8 -*-
"""
Football-Data 核心联赛 + 欧冠欧联批量下载脚本

下载范围：
    2015-16 至 2025-26

联赛：
    英超、西甲、意甲、德甲、法甲、英冠、法乙、德乙、葡超、欧冠、欧联

输出目录：
    data/raw/football_all_2015_20260610/

说明：
    Football-Data 的西甲一级联赛代码是 SP1，不是 SP。
"""

import os
from urllib.parse import urljoin

import requests


SAVE_DIR = "data/raw/football_all_2015_20260610"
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
    "英冠": "E1",
    "法乙": "F2",
    "德乙": "D2",
    "葡超": "P1",
    "欧冠": "CL",
    "欧联": "EL",
}


BASE_URL = "https://www.football-data.co.uk/mmz4281/"


def is_valid_csv(content: bytes) -> bool:
    """简单校验返回内容是否像 CSV，避免保存 HTML 错误页。"""
    if not content:
        return False

    head = content[:500].lower()
    if b"<html" in head or b"<!doctype" in head:
        return False

    first_line = content.splitlines()[0].decode("utf-8-sig", errors="ignore")
    return "," in first_line and ("Date" in first_line or "Div" in first_line)


def download_csv(url: str, save_path: str) -> bool:
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        if not is_valid_csv(response.content):
            raise ValueError("返回内容不是有效 CSV")

        with open(save_path, "wb") as f:
            f.write(response.content)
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

    print("\n🎉 核心联赛 + 欧冠欧联 2015–2026-06-10 下载完成")
    print(f"成功: {success_count} 个文件")
    print(f"失败: {fail_count} 个文件")
    print(f"保存目录: {SAVE_DIR}")
    print("👉 剩余赛事：中超 / 挪超 / 荷乙 / 日韩 / 奥超 / 解放者杯 / 美职联 / 巴甲 / 欧洲杯 / 世界杯2026 手动放入目录即可")


if __name__ == "__main__":
    main()
