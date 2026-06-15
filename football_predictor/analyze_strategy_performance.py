# -*- coding: utf-8 -*-
"""
足球投注策略多维度回测分析

默认口径：
    去重风控后一场只下注一次。

默认输入：
    outputs/combined/双系统汇总清单.csv

默认输出：
    outputs/analysis/策略回测分析报告.txt
    outputs/analysis/策略回测明细.xlsx
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


DEFAULT_INPUT = "outputs/combined/双系统汇总清单.csv"
DEFAULT_OUTPUT_DIR = "outputs/analysis/"


def normalize_win_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int)
    text = series.astype(str).str.strip()
    return text.isin(["1", "命中", "True", "true", "是"]).astype(int)


def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def summarize_group(df: pd.DataFrame, group_col: str, unit_bet: float) -> pd.DataFrame:
    rows = []
    grouped = df.groupby(group_col, observed=False, dropna=False)
    for group_name, sub in grouped:
        if len(sub) == 0:
            continue
        bets = len(sub)
        wins = int(sub["命中标记"].sum())
        total_profit = float(sub["模拟盈亏"].sum())
        total_stake = bets * unit_bet
        rows.append({
            group_col: str(group_name),
            "投注数": bets,
            "命中数": wins,
            "胜率": wins / bets if bets else 0,
            "总投入(元)": total_stake,
            "总盈亏(元)": total_profit,
            "ROI": total_profit / total_stake if total_stake else 0,
        })
    return pd.DataFrame(rows)


def calc_global_stats(df: pd.DataFrame, unit_bet: float) -> pd.DataFrame:
    bets = len(df)
    wins = int(df["命中标记"].sum()) if bets else 0
    total_stake = bets * unit_bet
    total_profit = float(df["模拟盈亏"].sum()) if bets else 0
    cumulative = df["模拟盈亏"].cumsum() if bets else pd.Series(dtype=float)
    max_drawdown = float((cumulative.cummax() - cumulative).max()) if bets else 0
    return pd.DataFrame([{
        "投注数": bets,
        "命中数": wins,
        "胜率": wins / bets if bets else 0,
        "总投入(元)": total_stake,
        "总盈亏(元)": total_profit,
        "ROI": total_profit / total_stake if total_stake else 0,
        "最大回撤(元)": max_drawdown,
    }])


def style_workbook(xlsx_path: Path) -> None:
    wb = load_workbook(xlsx_path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Arial", bold=True, color="FFFFFF")
    zebra_1 = PatternFill("solid", fgColor="FFFFFF")
    zebra_2 = PatternFill("solid", fgColor="F7F9FC")
    kpi_fill = PatternFill("solid", fgColor="EAF2FF")
    border = Border(
        left=Side(style="thin", color="D9DEE7"),
        right=Side(style="thin", color="D9DEE7"),
        top=Side(style="thin", color="D9DEE7"),
        bottom=Side(style="thin", color="D9DEE7"),
    )

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = border

        for row in range(2, ws.max_row + 1):
            fill = zebra_1 if row % 2 == 0 else zebra_2
            for col in range(1, ws.max_column + 1):
                cell = ws.cell(row, col)
                cell.fill = fill
                cell.border = border
                cell.alignment = Alignment(vertical="top")

        headers = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1)}
        for name, col in headers.items():
            if name is None:
                continue
            name_text = str(name)
            for row in range(2, ws.max_row + 1):
                cell = ws.cell(row, col)
                if "率" in name_text or name_text == "ROI":
                    cell.number_format = "0.00%"
                elif "(元)" in name_text or "盈亏" in name_text or "投入" in name_text or "回撤" in name_text:
                    cell.number_format = "¥#,##0.00"
                elif name_text in ["投注数", "命中数"]:
                    cell.number_format = "#,##0"

        if ws.title == "全局统计":
            for key in ["总盈亏(元)", "ROI", "最大回撤(元)"]:
                if key in headers:
                    ws.cell(2, headers[key]).fill = kpi_fill
                    ws.cell(2, headers[key]).font = Font(name="Arial", bold=True, color="1F2937")

        for col_idx in range(1, ws.max_column + 1):
            max_len = max(
                len(str(ws.cell(row=row, column=col_idx).value or ""))
                for row in range(1, ws.max_row + 1)
            )
            width = min(max(max_len + 2, 10), 50)
            ws.column_dimensions[get_column_letter(col_idx)].width = width
            if width >= 30:
                for row in range(1, ws.max_row + 1):
                    ws.cell(row, col_idx).alignment = Alignment(wrap_text=True, vertical="top")

    wb.save(xlsx_path)


def analyze_strategy_performance(
    bet_list_path: str = DEFAULT_INPUT,
    unit_bet: float = 20.0,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_path = output_path / "策略回测分析报告.txt"
    excel_path = output_path / "策略回测明细.xlsx"

    df = pd.read_csv(bet_list_path, encoding="utf-8-sig")
    if "唯一标识" in df.columns:
        df = df.sort_values(["比赛日期", "联赛", "主队", "客队", "来源系统"]).drop_duplicates("唯一标识", keep="first")
    else:
        df = df.drop_duplicates(["比赛日期", "联赛", "主队", "客队"], keep="first")
    df = df.reset_index(drop=True)

    win_col = find_col(df, ["回测是否命中", "y_win", "y_home_win", "是否命中", "赛果"])
    if win_col is None:
        raise ValueError("无法找到赛果字段，请检查列名")
    df["命中标记"] = normalize_win_series(df[win_col])

    profit_col = find_col(df, ["回测盈亏", "profit", "盈亏"])
    if profit_col is None:
        odds_col = find_col(df, ["主胜赔率", "home_odds"])
        if odds_col is None:
            raise ValueError("无法找到盈亏字段，也无法找到主胜赔率字段进行自动计算")
        df["模拟盈亏"] = np.where(df["命中标记"] == 1, (pd.to_numeric(df[odds_col], errors="coerce") - 1) * unit_bet, -unit_bet)
    else:
        df["模拟盈亏"] = pd.to_numeric(df[profit_col], errors="coerce").fillna(0)

    df["模拟投注金额(元)"] = unit_bet
    df["累计盈亏(元)"] = df["模拟盈亏"].cumsum()

    prob_col = find_col(df, ["模型预测概率", "pred_home_p"])
    edge_col = find_col(df, ["价值差(edge)", "edge"])
    odds_col = find_col(df, ["主胜赔率", "home_odds"])

    global_stats = calc_global_stats(df, unit_bet)
    league_stats = summarize_group(df, "联赛", unit_bet) if "联赛" in df.columns else pd.DataFrame()

    odds_stats = pd.DataFrame()
    if odds_col:
        df["赔率区间"] = pd.cut(
            pd.to_numeric(df[odds_col], errors="coerce"),
            bins=[1.0, 1.7, 2.0, 2.3, 2.6, 3.0, 10.0],
            labels=["1.0-1.7", "1.7-2.0", "2.0-2.3", "2.3-2.6", "2.6-3.0", "3.0+"],
            right=False,
        )
        odds_stats = summarize_group(df.dropna(subset=["赔率区间"]), "赔率区间", unit_bet)

    prob_stats = pd.DataFrame()
    if prob_col:
        df["prob区间"] = pd.cut(
            pd.to_numeric(df[prob_col], errors="coerce"),
            bins=[0.55, 0.60, 0.65, 0.70, 1.0],
            labels=["0.55-0.60", "0.60-0.65", "0.65-0.70", "0.70+"],
            right=False,
        )
        prob_stats = summarize_group(df.dropna(subset=["prob区间"]), "prob区间", unit_bet)

    edge_stats = pd.DataFrame()
    if edge_col:
        df["edge区间"] = pd.cut(
            pd.to_numeric(df[edge_col], errors="coerce"),
            bins=[0.00, 0.03, 0.05, 0.08, 0.10, 1.0],
            labels=["0.00-0.03", "0.03-0.05", "0.05-0.08", "0.08-0.10", "0.10+"],
            right=False,
        )
        edge_stats = summarize_group(df.dropna(subset=["edge区间"]), "edge区间", unit_bet)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("策略回测全局统计（去重风控后一场只下注一次）\n")
        f.write("=" * 60 + "\n")
        for _, row in global_stats.iterrows():
            f.write(f"总投注数: {int(row['投注数'])}\n")
            f.write(f"命中数: {int(row['命中数'])}\n")
            f.write(f"胜率: {row['胜率']:.2%}\n")
            f.write(f"总投入: {row['总投入(元)']:.2f} 元\n")
            f.write(f"总盈亏: {row['总盈亏(元)']:.2f} 元\n")
            f.write(f"ROI: {row['ROI']:.2%}\n")
            f.write(f"最大回撤: {row['最大回撤(元)']:.2f} 元\n\n")

        sections = [
            ("分联赛表现统计", league_stats),
            ("分赔率区间表现统计", odds_stats),
            ("按模型预测概率", prob_stats),
            ("按价值差(edge)", edge_stats),
        ]
        for title, stats in sections:
            if not stats.empty:
                f.write("=" * 60 + "\n")
                f.write(title + "\n")
                f.write("=" * 60 + "\n")
                f.write(stats.to_string(index=False) + "\n\n")

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="原始去重数据", index=False)
        global_stats.to_excel(writer, sheet_name="全局统计", index=False)
        if not league_stats.empty:
            league_stats.to_excel(writer, sheet_name="分联赛统计", index=False)
        if not odds_stats.empty:
            odds_stats.to_excel(writer, sheet_name="分赔率统计", index=False)
        if not prob_stats.empty:
            prob_stats.to_excel(writer, sheet_name="分prob统计", index=False)
        if not edge_stats.empty:
            edge_stats.to_excel(writer, sheet_name="分edge统计", index=False)

    style_workbook(excel_path)

    print("✅ 回测分析完成！")
    print(f"📄 分析报告已保存至: {report_path}")
    print(f"📊 明细数据已保存至: {excel_path}")
    print("=" * 60)

    return df, report_path, excel_path


def main():
    parser = argparse.ArgumentParser(description="足球投注策略多维度回测分析")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="双系统汇总清单路径")
    parser.add_argument("--unit-bet", type=float, default=20.0, help="单注金额")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="输出目录")
    args = parser.parse_args()
    analyze_strategy_performance(args.input, args.unit_bet, args.output_dir)


if __name__ == "__main__":
    main()
