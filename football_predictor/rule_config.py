# -*- coding: utf-8 -*-
"""
系统B · 规则总配置

固定两套模式：
    1. stable：稳健模式（≥0.70 黄金信号）
    2. aggressive：激进模式（观察信号用）

一键切换：
    修改 ACTIVE_MODE 即可。
"""


# 当前启用模式：
#   "stable"     = 稳健模式（≥0.70 黄金信号）
#   "aggressive" = 激进模式（观察信号用）
ACTIVE_MODE = "stable"


MODE_CONFIG = {
    "stable": {
        "mode_name": "稳健模式（≥0.70 黄金信号）",
        "description": "只保留高置信信号，作为当前实盘模拟默认模式。",
        "prob_thresh": 0.70,
        "edge_thresh": 0.05,
        "odds_min": 1.80,
        "odds_max": 2.30,
        "league": "英超",
    },
    "aggressive": {
        "mode_name": "激进模式（观察信号用）",
        "description": "原参数，信号更多，适合观察扩展样本，但波动更大。",
        "prob_thresh": 0.60,
        "edge_thresh": 0.05,
        "odds_min": 1.70,
        "odds_max": 2.60,
        "league": "英超",
    },
}


if ACTIVE_MODE not in MODE_CONFIG:
    raise ValueError(f"未知系统B模式：{ACTIVE_MODE}，可选值：{list(MODE_CONFIG.keys())}")


# 当前实际生效参数。其他脚本统一读取 SIGNAL_CONFIG，不需要改代码。
SIGNAL_CONFIG = MODE_CONFIG[ACTIVE_MODE].copy()


# 规则总开关：True=启用，False=关闭
RULE_SWITCH = {
    "core_rule": True,       # 核心主规则（当前由 ACTIVE_MODE 控制参数）
    "aux_rule_1": False,     # 辅助规则1（暂时关闭，待验证）
    "aux_rule_2": False      # 辅助规则2（暂时关闭，待验证）
}


# 系统B分级风控配置
RISK_CONFIG = {
    "aggressive": {
        "max_daily_bets": 5,
        "unit_bet": 20.0,
        "allowed_levels": ["S", "A", "B"],
    },
    "stable": {
        "max_daily_bets": 2,
        "unit_bet": 20.0,
        "allowed_levels": ["S", "A"],
    },
}
