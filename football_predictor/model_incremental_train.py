"""
model_incremental_train.py —— 发单日志驱动的安全增量学习

触发条件：
1. order_log.csv 中存在已结算样本：赛后结果为 红 / 黑
2. 已结算样本数量 >= MIN_SAMPLES
3. 日志中包含当前模型训练所需的 FEATURE_COLS 特征快照

重要说明：
- 当前模型没有训练伤停特征，所以本脚本不会把 home_injury 等字段加入模型。
- 伤停字段目前只作为日志与诊断信息保存。
- 若未来要让伤停进入模型，需要用包含历史伤停的完整训练集重新训练新版本模型。
"""

import os
from datetime import datetime

import joblib
import pandas as pd

from daily_signal_filter import FEATURE_COLS, LOG_PATH, MODEL_PATH


MIN_SAMPLES = 20


def build_train_dataset():
    """从发单日志中提取已结算样本和模型特征。"""
    if not os.path.exists(LOG_PATH):
        print(f"未找到日志文件：{LOG_PATH}")
        return None

    try:
        log_df = pd.read_csv(LOG_PATH, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        print("日志文件为空，跳过增量学习")
        return None

    if log_df.empty:
        print("日志文件为空，跳过增量学习")
        return None

    required_cols = FEATURE_COLS + ["赛后结果"]
    missing = [col for col in required_cols if col not in log_df.columns]
    if missing:
        print(f"日志缺少模型特征快照，跳过增量学习：{missing}")
        print("说明：需要先用新版 daily_signal_filter.py 产生带特征列的日志，再结算红/黑后训练。")
        return None

    settled = log_df[log_df["赛后结果"].isin(["红", "黑"])].copy()
    if settled.empty:
        print("暂无已结算红/黑样本，跳过增量学习")
        return None

    settled["label"] = settled["赛后结果"].map({"红": 1, "黑": 0})

    for col in FEATURE_COLS:
        settled[col] = pd.to_numeric(settled[col], errors="coerce")

    before = len(settled)
    settled = settled.dropna(subset=FEATURE_COLS + ["label"]).reset_index(drop=True)
    dropped = before - len(settled)
    if dropped > 0:
        print(f"已剔除特征缺失样本：{dropped} 条")

    if len(settled) < MIN_SAMPLES:
        print(f"已结算可训练样本不足：{len(settled)} 条，至少需要 {MIN_SAMPLES} 条，跳过本次训练")
        return None

    if settled["label"].nunique() < 2:
        print("样本只有单一结果类别，无法训练二分类模型，跳过本次训练")
        return None

    return settled


def backup_model():
    """覆盖模型前先备份旧模型。"""
    if not os.path.exists(MODEL_PATH):
        return None

    backup_path = f"models/home_win_lgb_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    old_model = joblib.load(MODEL_PATH)
    joblib.dump(old_model, backup_path)
    return backup_path


def incremental_train():
    """在旧模型基础上继续学习已结算新样本。"""
    print("🔄 开始模型增量自主学习...")

    data = build_train_dataset()
    if data is None:
        print("本次未更新模型\n")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"未找到模型文件：{MODEL_PATH}")
        print("本次未更新模型\n")
        return

    model = joblib.load(MODEL_PATH)
    X_train = data[FEATURE_COLS]
    y_train = data["label"].astype(int)

    backup_path = backup_model()
    if backup_path:
        print(f"旧模型已备份：{backup_path}")

    try:
        init_model = model.booster_ if hasattr(model, "booster_") else model
        model.fit(X_train, y_train, init_model=init_model)
    except Exception as exc:
        print(f"增量训练失败，旧模型未覆盖：{exc}")
        return

    joblib.dump(model, MODEL_PATH)
    print(f"✅ 模型增量学习完成，训练样本：{len(data)} 条，已更新：{MODEL_PATH}\n")


if __name__ == "__main__":
    incremental_train()
