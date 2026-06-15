# -*- coding: utf-8 -*-
"""
公共数据工具（两套系统共用）

统一处理：
    - 日期格式
    - 异常赔率
    - home_score / away_score 与 home_goals / away_goals 双字段兼容
    - result 赛果字段
    - 赔率隐含概率
    - 按时间切分训练集 / 测试集
"""

import numpy as np
import pandas as pd


def standardize_datetime(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """统一日期格式：转为 yyyy-MM-dd，字符串 / 时间戳兼容。"""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).copy()
    df[date_col] = df[date_col].dt.strftime("%Y-%m-%d")
    return df


def filter_abnormal_odds(df: pd.DataFrame) -> pd.DataFrame:
    """过滤异常赔率：小于 1.01 / 大于 100 / 空值。"""
    df = df.copy()
    odds_cols = ["home_odds", "draw_odds", "away_odds"]

    for col in odds_cols:
        if col not in df.columns:
            raise ValueError(f"数据缺少赔率列：{col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    mask = (
        (df["home_odds"] >= 1.01) & (df["home_odds"] <= 100) &
        (df["draw_odds"] >= 1.01) & (df["draw_odds"] <= 100) &
        (df["away_odds"] >= 1.01) & (df["away_odds"] <= 100)
    )
    return df[mask].copy()


def ensure_score_goal_columns(df: pd.DataFrame) -> pd.DataFrame:
    """保证 home_score / away_score 和 home_goals / away_goals 两套字段同时存在。"""
    df = df.copy()

    if "home_goals" not in df.columns and "home_score" not in df.columns:
        raise ValueError("数据缺少 home_score 或 home_goals 列")
    if "away_goals" not in df.columns and "away_score" not in df.columns:
        raise ValueError("数据缺少 away_score 或 away_goals 列")

    if "home_goals" not in df.columns:
        df["home_goals"] = df["home_score"]
    if "away_goals" not in df.columns:
        df["away_goals"] = df["away_score"]
    if "home_score" not in df.columns:
        df["home_score"] = df["home_goals"]
    if "away_score" not in df.columns:
        df["away_score"] = df["away_goals"]

    for col in ["home_score", "away_score", "home_goals", "away_goals"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["home_goals", "away_goals"]).copy()
    for col in ["home_score", "away_score", "home_goals", "away_goals"]:
        df[col] = df[col].astype(int)

    return df


def ensure_result_column(df: pd.DataFrame) -> pd.DataFrame:
    """保证 result 字段存在：1=主胜，0=平局，-1=客胜。"""
    df = df.copy()
    if "result" not in df.columns:
        df["result"] = np.where(
            df["home_goals"] > df["away_goals"],
            1,
            np.where(df["home_goals"] < df["away_goals"], -1, 0),
        )
    df["result"] = pd.to_numeric(df["result"], errors="coerce")
    return df.dropna(subset=["result"]).copy()


def compute_implied_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """根据胜平负赔率计算去抽水后的隐含概率。"""
    df = df.copy()
    h_raw = 1.0 / df["home_odds"]
    d_raw = 1.0 / df["draw_odds"]
    a_raw = 1.0 / df["away_odds"]
    total = h_raw + d_raw + a_raw
    df["h_implied"] = h_raw / total
    df["d_implied"] = d_raw / total
    df["a_implied"] = a_raw / total
    df["implied_home_p"] = df["h_implied"]
    return df


def split_train_test_by_time(
    df: pd.DataFrame,
    split_date: str = "2025-01-01",
    date_col: str = "date",
):
    """严格按时间切分训练 / 测试集，杜绝数据泄露。"""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    train_df = df[df[date_col] < pd.to_datetime(split_date)].copy()
    test_df = df[df[date_col] >= pd.to_datetime(split_date)].copy()
    return train_df, test_df


def basic_data_clean(df: pd.DataFrame) -> pd.DataFrame:
    """一站式基础清洗：日期 + 双比分列 + result + 异常赔率 + 排序。"""
    df = df.copy()
    df = ensure_score_goal_columns(df)
    df = ensure_result_column(df)
    df = standardize_datetime(df)
    df = filter_abnormal_odds(df)

    if "league" not in df.columns:
        df["league"] = "未知联赛"

    df = df.dropna(subset=["home_odds", "draw_odds", "away_odds", "result"])
    df = df.sort_values("date").reset_index(drop=True)
    return df
