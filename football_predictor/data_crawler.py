"""
data_crawler.py —— 小时级伤停采集入口

这是 injury_crawler.py 的兼容入口。

用法：
python data_crawler.py          # 每小时常驻采集
python data_crawler.py --once   # 单次采集
"""

from injury_crawler import main


if __name__ == "__main__":
    main()
