"""
daily_push.py —— 每日信号推送

支持三种推送方式（按需启用）：
1. 企业微信 Webhook（企业微信群机器人）
2. 飞书 Webhook（飞书群机器人）
3. 打印版日报（标准输出，适合无外网的机器）

用法：
python daily_push.py                    # 全部推送
python daily_push.py --wechat          # 仅企业微信
python daily_push.py --feishu          # 仅飞书
python daily_push.py --print            # 仅打印
python daily_push.py --all --dry-run    # 全部推送但先预览
"""

import argparse
import json
import os
import smtplib
import sys
import time
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import pandas as pd

# 同项目模块
from result_tracker import generate_stats_text

# ============================================================
# 推送配置（请根据实际情况修改）
# ============================================================

# 企业微信机器人 Webhook（从企业微信群设置 → 群机器人 → 添加机器人获取）
WECOM_WEBHOOK = os.environ.get("WECOM_WEBHOOK", "")

# 飞书机器人 Webhook（从飞书群设置 → 群机器人 → 自定义机器人获取）
FEISHU_WEBHOOK = os.environ.get("FEISHU_WEBHOOK", "")

# Telegram Bot（从 @BotFather 获取 Token，然后用 @userinfobot 获取 Chat ID）
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

# 邮件推送（使用环境变量，避免在代码里写邮箱授权码）
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.qq.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "465"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
RECEIVER_EMAIL = os.environ.get("RECEIVER_EMAIL", SMTP_USER)

DISCLAIMER = "⚠️ 本内容仅供娱乐交流，不构成任何投注建议，理性看待！"

# ============================================================
# 文件路径
# ============================================================

SIGNALS_CSV = "outputs/signals/today_signals.csv"
DOUBLE_CSV = "outputs/signals/today_double_combos.csv"
REPORT_TXT = "outputs/signals/daily_analysis_report.txt"
SETTLEMENT_SUMMARY = "outputs/signals/settlement_summary.csv"
PUSH_LOG = "outputs/logs/push_log.csv"

TODAY_STR = datetime.now().strftime("%Y-%m-%d")
DEFAULT_MARK = f"📅 {TODAY_STR} 世界杯信号推送"


# ============================================================
# 推送函数
# ============================================================

def _normalize_signals(df):
    """
    将 today_signals.csv 的中文列名映射为代码内部使用的英文列名。
    """
    if df.empty:
        return df
    col_map = {
        "日期": "date",
        "赛事日期": "event_date",
        "单子等级": "signal_level",
        "联赛": "league",
        "对阵": "match",
        "预测概率": "pred_prob",
        "主胜概率": "home_win_prob",
        "平局概率估算": "draw_prob",
        "客胜概率估算": "away_win_prob",
        "所选方向": "home_or_away",
        "信号状态": "signal_status",
        "质量评分": "quality_score",
        "风险提示": "risk_prompt",
        "风险标签": "risk_tags",
        "S级复核": "s_recheck",
        "备注": "notes",
        "赔率": "home_odds",
    }
    rename_cols = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename_cols)
    if "match" in df.columns and "home_team" not in df.columns:
        teams = df["match"].str.split(" vs ", expand=True)
        df["home_team"] = teams[0].str.strip() if 0 in teams.columns else ""
        df["away_team"] = teams[1].str.strip() if 1 in teams.columns else ""
    for col in ["home_win_prob", "draw_prob", "away_win_prob", "quality_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    dedup_cols = [c for c in ["date", "league", "home_team", "away_team", "home_or_away"] if c in df.columns]
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    return df


def _normalize_combos(df):
    """兼容中文/英文二串一组合列名。"""
    if df.empty:
        return df
    col_map = {
        "组合类型": "combo_type",
        "场次1": "match1",
        "场次2": "match2",
        "组合总赔率": "total_odds",
        "总赔率": "total_odds",
        "组合备注": "combo_mark",
    }
    rename_cols = {k: v for k, v in col_map.items() if k in df.columns}
    return df.rename(columns=rename_cols)


def _load_data():
    """加载所有数据源，返回结构化 dict。"""
    data = {
        "signals": pd.DataFrame(),
        "combos": pd.DataFrame(),
        "report": "",
        "settlement": pd.DataFrame(),
        "stats_report": "",
        "has_data": False,
    }

    if os.path.exists(SIGNALS_CSV):
        sig_df = pd.read_csv(SIGNALS_CSV, encoding="utf-8-sig")
        data["signals"] = _normalize_signals(sig_df)
        data["has_data"] = True

    if os.path.exists(DOUBLE_CSV):
        data["combos"] = _normalize_combos(pd.read_csv(DOUBLE_CSV, encoding="utf-8-sig"))

    if os.path.exists(REPORT_TXT):
        with open(REPORT_TXT, encoding="utf-8-sig") as f:
            data["report"] = f.read()

    if os.path.exists(SETTLEMENT_SUMMARY):
        data["settlement"] = pd.read_csv(SETTLEMENT_SUMMARY, encoding="utf-8-sig")

    # 战绩统计（result_tracker）
    try:
        stats_text, total, _ = generate_stats_text()
        data["stats_report"] = stats_text
        if total > 0:
            data["has_data"] = True
    except Exception as e:
        data["stats_report"] = f"[战绩统计加载失败：{e}]"

    return data


def _build_markdown(data) -> str:
    """构建 Markdown 格式的完整日报。"""
    lines = [f"# 🏆 世界杯每日信号推送\n", f"**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]
    sig_df = data["signals"]

    if not data["has_data"] or sig_df.empty:
        lines.append("⚠️ 今日暂无信号数据")
        return "\n".join(lines)

    # 统计
    for g, icon, label in [("S", "🔥", "S级必推"), ("A", "✅", "A级推荐"), ("B", "⚠️", "B级观望")]:
        sub = sig_df[sig_df["signal_level"] == g]
        if len(sub) > 0:
            lines.append(f"\n## {icon} {label}（{len(sub)} 场）\n")
            lines.append("| 时间 | 对阵 | 倾向 | 概率 | 风险 |")
            lines.append("|------|------|------|------|------|")
            for _, r in sub.iterrows():
                risk_parts = [
                    str(r.get("risk_prompt", "")).replace("\n", "；"),
                    str(r.get("risk_tags", "")).replace("\n", "；"),
                ]
                risk = "；".join([x for x in risk_parts if x and x != "nan"])[:30]
                prob = f"{float(r.get('home_win_prob', 0)):.1%}"
                date = str(r.get("date", ""))[-5:]
                match = f"{r['home_team']} vs {r['away_team']}"
                tend = r.get("home_or_away", "")
                lines.append(f"| {date} | {match} | {tend} | {prob} | {risk} |")

    # 二串一
    combo_df = data["combos"]
    if not combo_df.empty:
        lines.append(f"\n## 🎯 二串一组合（{len(combo_df)} 组）\n")
        for _, r in combo_df.iterrows():
            if "combo_mark" in r:
                lines.append(f"- {r['combo_mark']}")
            elif "match1" in r and "match2" in r:
                lines.append(f"- {r['match1']} × {r['match2']} | 总赔率：{r.get('total_odds', 'N/A')}")
            elif "combo_type" in r:
                lines.append(f"- {r.get('combo_type', '')} | 总赔率：{r.get('total_odds', 'N/A')}")

    # 命中率
    settle_df = data["settlement"]
    if not settle_df.empty and "grade" in settle_df.columns:
        lines.append(f"\n## 📊 近期命中率\n")
        for _, r in settle_df.iterrows():
            if r.get("grade") in ["全部", "S", "A", "B", "C"]:
                lines.append(
                    f"- {r.get('grade', '')}级：{int(r.get('total', 0))}场 "
                    f"命中率 **{r.get('hit_rate', 0):.1%}**"
                )

    # 战绩统计（result_tracker）
    stats = data.get("stats_report", "")
    if stats and "暂无" not in stats:
        lines.append("\n## 📈 累计战绩\n")
        lines.append("```\n" + stats + "\n```")

    lines.append(f"\n---\n{DISCLAIMER}")

    return "\n".join(lines)


def _build_text(data) -> str:
    """构建纯文本格式日报（适合 Telegram / 打印）。"""
    lines = [f"{'='*50}", DEFAULT_MARK, f"{'='*50}"]
    sig_df = data["signals"]

    if not data["has_data"] or sig_df.empty:
        lines.append("今日暂无信号数据")
        return "\n".join(lines)

    for g, icon, label in [("S", "🔥", "S级必推"), ("A", "✅", "A级推荐"), ("B", "⚠️", "B级观望")]:
        sub = sig_df[sig_df["signal_level"] == g]
        if len(sub) > 0:
            lines.append(f"\n{icon} {label}（{len(sub)} 场）")
            for _, r in sub.iterrows():
                prob = f"{float(r.get('home_win_prob', 0)):.1%}"
                risk_parts = [
                    str(r.get("risk_prompt", "")).replace("\n", "；"),
                    str(r.get("risk_tags", "")).replace("\n", "；"),
                ]
                risk = "；".join([x for x in risk_parts if x and x != "nan"])[:40]
                tend = r.get("home_or_away", "")
                status = r.get("signal_status", "")
                lines.append(
                    f"  • {r['home_team']} vs {r['away_team']} | "
                    f"{tend} {prob} {status} {risk}"
                )

    combo_df = data["combos"]
    if not combo_df.empty:
        lines.append(f"\n🎯 二串一（{len(combo_df)} 组）")
        for _, r in combo_df.iterrows():
            if "combo_mark" in r:
                lines.append(f"  → {r['combo_mark']}")
            elif "match1" in r and "match2" in r:
                lines.append(
                    f"  → {r.get('combo_type', '二串一')} | "
                    f"{r.get('match1', '')} × {r.get('match2', '')} | "
                    f"总赔率 {r.get('total_odds', 'N/A')}"
                )

    settle_df = data["settlement"]
    if not settle_df.empty and "grade" in settle_df.columns:
        lines.append(f"\n📊 近期命中率")
        for _, r in settle_df.iterrows():
            if r.get("grade") in ["全部", "S", "A", "B"]:
                lines.append(
                    f"  {r.get('grade','')}级：{int(r.get('total',0))}场 "
                    f"命中率 {r.get('hit_rate',0):.1%}"
                )

    # 战绩统计（result_tracker）
    stats = data.get("stats_report", "")
    if stats and "暂无" not in stats:
        lines.append("")
        lines.append(stats)

    lines.append(f"\n{'='*50}")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


# ============================================================
# 各平台推送实现
# ============================================================

def push_wechat(text: str) -> bool:
    """企业微信机器人推送。"""
    if not WECOM_WEBHOOK:
        print("[企业微信] 未配置 WECOM_WEBHOOK，跳过")
        return False
    if not text:
        print("[企业微信] 内容为空，跳过")
        return False
    try:
        import requests
        payload = {"msgtype": "text", "text": {"content": text[:2048]}}
        resp = requests.post(WECOM_WEBHOOK, json=payload, timeout=10)
        result = resp.json()
        if result.get("errcode") == 0:
            print(f"[企业微信] ✅ 推送成功")
            return True
        else:
            print(f"[企业微信] ❌ 推送失败：{result}")
            return False
    except Exception as e:
        print(f"[企业微信] ❌ 推送异常：{e}")
        return False


def push_feishu(markdown: str) -> bool:
    """飞书机器人推送（支持 Markdown）。"""
    if not FEISHU_WEBHOOK:
        print("[飞书] 未配置 FEISHU_WEBHOOK，跳过")
        return False
    if not markdown:
        print("[飞书] 内容为空，跳过")
        return False
    try:
        import requests
        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {
                    "title": {"tag": "plain_text", "content": "🏆 世界杯每日信号"},
                    "template": "purple" if "S级" in markdown else "blue",
                },
                "elements": [
                    {"tag": "markdown", "content": markdown[:4096]},
                ],
            },
        }
        resp = requests.post(FEISHU_WEBHOOK, json=payload, timeout=10)
        result = resp.json()
        if result.get("code") == 0 or result.get("StatusCode") == 0:
            print(f"[飞书] ✅ 推送成功")
            return True
        else:
            print(f"[飞书] ❌ 推送失败：{result}")
            return False
    except Exception as e:
        print(f"[飞书] ❌ 推送异常：{e}")
        return False


def push_telegram(text: str) -> bool:
    """Telegram Bot 推送。"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[Telegram] 未配置 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，跳过")
        return False
    if not text:
        print("[Telegram] 内容为空，跳过")
        return False
    try:
        import requests
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text[:4096],
            "parse_mode": "HTML",
        }
        resp = requests.post(url, json=payload, timeout=10)
        result = resp.json()
        if result.get("ok"):
            print(f"[Telegram] ✅ 推送成功")
            return True
        else:
            print(f"[Telegram] ❌ 推送失败：{result}")
            return False
    except Exception as e:
        print(f"[Telegram] ❌ 推送异常：{e}")
        return False


def push_email(text: str, subject=None) -> bool:
    """邮件推送，配置从环境变量读取。"""
    if not SMTP_USER or not SMTP_PASSWORD or not RECEIVER_EMAIL:
        print("[邮件] 未配置 SMTP_USER / SMTP_PASSWORD / RECEIVER_EMAIL，跳过")
        return False
    if not text:
        print("[邮件] 内容为空，跳过")
        return False
    try:
        msg = MIMEMultipart()
        msg["From"] = SMTP_USER
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject or f"世界杯赛事日报 - {TODAY_STR}"
        msg.attach(MIMEText(text, "plain", "utf-8"))

        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, timeout=20) as server:
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(msg)
        print("[邮件] ✅ 推送成功")
        return True
    except Exception as e:
        print(f"[邮件] ❌ 推送异常：{e}")
        return False


def push_print(text: str):
    """打印版日报（标准输出）。"""
    print(f"\n{'#'*60}")
    print(f"# 🏆 世界杯每日信号推送 | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'#'*60}")
    print(text)
    print(f"{'#'*60}\n")


# ============================================================
# 日志记录
# ============================================================

def log_push(channels, success_channels, fail_channels, text_preview):
    """记录推送日志到 CSV。"""
    os.makedirs(os.path.dirname(PUSH_LOG), exist_ok=True)
    row = {
        "push_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "channels": "|".join(channels),
        "success": "|".join(success_channels),
        "failed": "|".join(fail_channels),
        "preview": text_preview[:200],
    }
    if os.path.exists(PUSH_LOG):
        old = pd.read_csv(PUSH_LOG, encoding="utf-8-sig")
        new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    else:
        new = pd.DataFrame([row])
    new.to_csv(PUSH_LOG, index=False, encoding="utf-8-sig")


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="世界杯每日信号推送")
    parser.add_argument("--wechat", action="store_true", help="仅企业微信")
    parser.add_argument("--feishu", action="store_true", help="仅飞书")
    parser.add_argument("--telegram", action="store_true", help="仅 Telegram")
    parser.add_argument("--email", action="store_true", help="仅邮件")
    parser.add_argument("--print", dest="do_print", action="store_true", help="打印版日报")
    parser.add_argument("--all", action="store_true", help="全部推送方式")
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不实际推送")
    parser.add_argument("--full", action="store_true", help="启用三方向完整分析（胜平负 + 推断比分）")
    args = parser.parse_args()

    # 判断启用哪些渠道
    use_all = args.all or not any([args.wechat, args.feishu, args.telegram, args.email, args.do_print])
    channels = []
    if use_all or args.wechat:
        channels.append("wechat")
    if use_all or args.feishu:
        channels.append("feishu")
    if use_all or args.telegram:
        channels.append("telegram")
    if use_all or args.email:
        channels.append("email")
    if use_all or args.do_print:
        channels.append("print")

    print(f"📡 启动推送，渠道：{channels}")

    if args.full:
        try:
            from full_analysis_push import build_full_report
            markdown, text = build_full_report()
        except Exception as e:
            print(f"[完整日报] 加载失败，回退到标准日报：{e}")
            data = _load_data()
            text = _build_text(data)
            markdown = _build_markdown(data)
    else:
        data = _load_data()
        text = _build_text(data)
        markdown = _build_markdown(data)

    # Dry run：只打印
    if args.dry_run:
        print("\n[预览模式] 推送内容：")
        print(text)
        return

    # 实际推送
    success, failed = [], []
    for ch in channels:
        ok = False
        if ch == "wechat":
            ok = push_wechat(text)
        elif ch == "feishu":
            ok = push_feishu(markdown)
        elif ch == "telegram":
            ok = push_telegram(text)
        elif ch == "email":
            ok = push_email(text)
        elif ch == "print":
            push_print(text)
            ok = True
        if ok:
            success.append(ch)
        else:
            failed.append(ch)

    log_push(channels, success, failed, text[:200])

    print(f"\n✅ 推送完成：成功 {len(success)}/{len(channels)}")


if __name__ == "__main__":
    main()
