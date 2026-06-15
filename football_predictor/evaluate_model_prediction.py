# -*- coding: utf-8 -*-
"""
赛前预测模型 · 纯预测精度评估

默认输入：
    outputs/combined/双系统汇总清单.csv

默认口径：
    按唯一标识去重，一场比赛只评估一次。
"""

import argparse
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


DEFAULT_INPUT = "outputs/combined/双系统汇总清单.csv"
DEFAULT_OUTPUT_DIR = "outputs/model_eval/"


def find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"未找到字段，可选列名：{candidates}")


def normalize_win_label(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(int)
    text = series.astype(str).str.strip()
    return text.isin(["1", "命中", "True", "true", "是", "主胜"]).astype(int)


def make_stats(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    stats = df.groupby(label_col, observed=False).agg(
        样本数=("命中标记", "count"),
        正确数=("命中标记", "sum"),
    )
    stats["区间命中率"] = stats["正确数"] / stats["样本数"]
    return stats.reset_index()


def style_workbook(path: Path) -> None:
    wb = load_workbook(path)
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
                if "率" in name_text:
                    cell.number_format = "0.00%"
                elif name_text in ["样本数", "正确数", "总预测场次", "预测正确场次"]:
                    cell.number_format = "#,##0"

        for key in ["整体预测准确率", "区间命中率", "命中率"]:
            if key in headers:
                for row in range(2, ws.max_row + 1):
                    ws.cell(row, headers[key]).fill = kpi_fill
                    ws.cell(row, headers[key]).font = Font(name="Arial", bold=True, color="1F2937")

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

    wb.save(path)


def evaluate_model_prediction(
    data_path: str = DEFAULT_INPUT,
    prob_bins: list[float] | None = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    deduplicate: bool = True,
) -> tuple[float, pd.DataFrame]:
    """
    纯模型预测精度评估。

    统计：
        - 整体准确率
        - 分概率区间命中率
        - 阈值区分能力
    """
    if prob_bins is None:
        prob_bins = [0.0, 0.5, 0.55, 0.60, 0.65, 0.70, 1.0]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_txt = output_path / "模型预测精度报告.txt"
    report_excel = output_path / "模型预测明细_评估表.xlsx"

    df = pd.read_csv(data_path, encoding="utf-8-sig")
    original_rows = len(df)
    if deduplicate:
        if "唯一标识" in df.columns:
            df = df.sort_values(["比赛日期", "联赛", "主队", "客队", "来源系统"]).drop_duplicates("唯一标识", keep="first")
        elif {"比赛日期", "联赛", "主队", "客队"}.issubset(df.columns):
            df = df.drop_duplicates(["比赛日期", "联赛", "主队", "客队"], keep="first")
    df = df.reset_index(drop=True)

    pred_col = find_col(df, ["pred_home_p", "模型预测概率"])
    true_label_col = find_col(df, ["回测是否命中", "y_win", "y_home_win", "是否命中", "赛果"])

    df[pred_col] = pd.to_numeric(df[pred_col], errors="coerce")
    df = df.dropna(subset=[pred_col]).copy()
    df["命中标记"] = normalize_win_label(df[true_label_col])

    total = len(df)
    correct = int(df["命中标记"].sum())
    overall_acc = correct / total if total > 0 else 0

    bin_labels = ["<0.5", "0.5-0.55", "0.55-0.60", "0.60-0.65", "0.65-0.70", "≥0.70"]
    df["预测概率区间"] = pd.cut(df[pred_col], bins=prob_bins, labels=bin_labels, right=False)
    group_stats = make_stats(df.dropna(subset=["预测概率区间"]), "预测概率区间")

    threshold_rows = []
    for threshold in [0.55, 0.60, 0.65, 0.70]:
        sub = df[df[pred_col] >= threshold]
        count = len(sub)
        wins = int(sub["命中标记"].sum()) if count else 0
        threshold_rows.append({
            "阈值": f"预测概率 ≥ {threshold:.2f}",
            "样本数": count,
            "正确数": wins,
            "命中率": wins / count if count else 0,
        })
    threshold_stats = pd.DataFrame(threshold_rows)

    global_stats = pd.DataFrame([{
        "原始行数": original_rows,
        "去重后评估场次": total,
        "总预测场次": total,
        "预测正确场次": correct,
        "整体预测准确率": overall_acc,
        "预测概率字段": pred_col,
        "真实标签字段": true_label_col,
    }])

    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write("【足彩赛前预测模型 - 纯精度评估报告】\n")
        f.write("=" * 50 + "\n")
        f.write(f"评估口径：{'去重后一场只算一次' if deduplicate else '原始清单逐行评估'}\n")
        f.write(f"原始行数：{original_rows}\n")
        f.write(f"总预测场次：{total}\n")
        f.write(f"预测正确场次：{correct}\n")
        f.write(f"整体预测准确率：{overall_acc:.2%}\n\n")

        f.write("--- 关键阈值命中率 ---\n")
        for _, row in threshold_stats.iterrows():
            f.write(f"{row['阈值']} 场次：{int(row['样本数'])} 场，命中率：{row['命中率']:.2%}\n")
        f.write("\n--- 分预测概率区间命中率 ---\n")
        f.write(group_stats.to_string(index=False))

    with pd.ExcelWriter(report_excel, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="原始数据", index=False)
        global_stats.to_excel(writer, sheet_name="全局统计", index=False)
        group_stats.to_excel(writer, sheet_name="分区间统计", index=False)
        threshold_stats.to_excel(writer, sheet_name="阈值统计", index=False)

    style_workbook(report_excel)

    print("=" * 50)
    print("✅ 模型预测精度评估完成")
    print(f"评估口径：{'去重后一场只算一次' if deduplicate else '原始清单逐行评估'}")
    print(f"总场次：{total} | 整体准确率：{overall_acc:.2%}")
    for _, row in threshold_stats.iterrows():
        if row["阈值"] in ["预测概率 ≥ 0.60", "预测概率 ≥ 0.65"]:
            print(f"{row['阈值']} 命中率：{row['命中率']:.2%}")
    print("=" * 50)
    print(f"文本报告：{report_txt}")
    print(f"Excel明细：{report_excel}")

    return overall_acc, group_stats


def main():
    parser = argparse.ArgumentParser(description="赛前预测模型纯精度评估")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="待评估数据文件")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="输出目录")
    parser.add_argument("--no-dedup", action="store_true", help="不去重，按原始清单逐行评估")
    args = parser.parse_args()
    evaluate_model_prediction(
        data_path=args.input,
        output_dir=args.output_dir,
        deduplicate=not args.no_dedup,
    )


if __name__ == "__main__":
    main()
