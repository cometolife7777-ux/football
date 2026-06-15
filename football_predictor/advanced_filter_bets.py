# -*- coding: utf-8 -*-
"""
高级过滤脚本的短入口。

实际逻辑在 advanced_filter_eng_esp_bets.py 里。
保留这个文件，是为了让下面这种短命令也能运行：

    python advanced_filter_bets.py --esp-prob 0.55 --esp-edge 0.02
"""

from advanced_filter_eng_esp_bets import main


if __name__ == "__main__":
    main()
