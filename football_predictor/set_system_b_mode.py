# -*- coding: utf-8 -*-
"""
系统B模式一键切换工具

用法：
    python set_system_b_mode.py stable
    python set_system_b_mode.py aggressive
"""

import argparse
import re
from pathlib import Path


CONFIG_PATH = Path(__file__).with_name("rule_config.py")
VALID_MODES = {"stable", "aggressive"}


def set_mode(mode: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式：{mode}，可选：{sorted(VALID_MODES)}")

    text = CONFIG_PATH.read_text(encoding="utf-8")
    new_text, count = re.subn(
        r'ACTIVE_MODE\s*=\s*"(stable|aggressive)"',
        f'ACTIVE_MODE = "{mode}"',
        text,
        count=1,
    )
    if count != 1:
        raise RuntimeError("切换失败：没有找到 ACTIVE_MODE 配置行")

    CONFIG_PATH.write_text(new_text, encoding="utf-8")
    print(f"✅ 系统B模式已切换为：{mode}")
    if mode == "stable":
        print("当前为稳健模式：用于实盘模拟默认模式")
    else:
        print("当前为激进模式：信号更多，波动更大")


def main():
    parser = argparse.ArgumentParser(description="系统B模式一键切换工具")
    parser.add_argument("mode", choices=sorted(VALID_MODES), help="要切换的模式")
    args = parser.parse_args()
    set_mode(args.mode)


if __name__ == "__main__":
    main()
