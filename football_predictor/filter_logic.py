# -*- coding: utf-8 -*-
"""
系统B · 过滤逻辑入口

保留这个文件，是为了让系统B主入口可以用更清晰的命名：
    from filter_logic import filter_by_systemA_signal

实际核心逻辑统一维护在 system_b_rules.py。
"""

from system_b_rules import filter_by_systemA_signal


__all__ = ["filter_by_systemA_signal"]
