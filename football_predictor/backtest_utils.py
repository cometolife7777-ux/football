# -*- coding: utf-8 -*-
"""
系统B · 回测工具入口

保留这个文件，是为了让系统B主入口可以用更清晰的命名：
    from backtest_utils import system_b_extended_backtest

实际核心逻辑统一维护在 system_b_rules.py。
"""

from system_b_rules import system_b_extended_backtest


__all__ = ["system_b_extended_backtest"]
