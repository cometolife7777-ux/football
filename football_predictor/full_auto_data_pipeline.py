"""
full_auto_data_pipeline.py —— 全自动采数 + 特征落地 + 赛果录入 + 对齐校验

每天定时（或手动）执行一次，完成以下闭环：
  1. 从 API-Football 抓取今日完场赛事
  2. 对每场比赛：
     - 保存球队攻防特征到 outputs/features/feat_{fixture_id}.csv
     - 保存伤停数据到 outputs/injury/inj_{fixture_id}.json
     - 通过 auto_main.py --record 录入赛果比分
  3. 最后做一次"预测 vs 赛果"对齐校验，给出模型优化建议

使用方式：
    python3 full_auto_data_pipeline.py            # 按环境变量配置运行
    python3 full_auto_data_pipeline.py --offline  # 离线模式，跳过 API 抓数，仅做对齐校验
    python3 full_auto_data_pipeline.py --date 2026-06-11   # 抓取指定日期

环境变量（请在 .env 或环境里配置）：
    API_FOOTBALL_KEY   —— API-Football 的 API key
    API_FOOTBALL_HOST  —— API-Football 的 host（默认 v3.football.api-sports.io）
    LEAGUE_ID          —— 联赛 ID（世界杯 = 1）
    SEASON             —— 赛季，默认 "2026"

定时执行（每 30 分钟跑一次，只抓当天新完场的比赛）：
    */30 * * * * /usr/bin/python3 /项目路径/full_auto_data_pipeline.py >> /项目路径/auto_log.txt 2>&1
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime

import pandas as pd

try:
    import requests
except ImportError:
    requests = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # 兜底读取 .env，避免环境未安装 python-dotenv 时 API 配置失效
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# ====================== 全局配置 ======================

API_KEY = os.getenv("API_FOOTBALL_KEY", "")
API_HOST = os.getenv("API_FOOTBALL_HOST", "v3.football.api-sports.io")
LEAGUE_ID = int(os.getenv("LEAGUE_ID", "1"))
SEASON = os.getenv("SEASON", "2026")

SIGNAL_FILE = os.getenv("SIGNAL_FILE", "outputs/signals/daily_signals_report.csv")
MATCH_RESULT_FILE = os.getenv("MATCH_RESULT_FILE", "outputs/stats/match_result.csv")
FEATURE_DIR = "outputs/features"
INJURY_DIR = "outputs/injury"

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(INJURY_DIR, exist_ok=True)

HEADERS = {
    "x-rapidapi-key": API_KEY,
    "x-rapidapi-host": API_HOST,
}
BASE_URL = f"https://{API_HOST}"


# ====================== 工具函数 ======================

def init_data_file(file_path, cols):
    """确保 CSV 文件存在并拥有指定列"""
    if not os.path.exists(file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        pd.DataFrame(columns=cols).to_csv(file_path, index=False, encoding="utf-8-sig")


def _api_get(path, params=None, timeout=15):
    """统一的 API GET 调用，失败返回 None"""
    if requests is None:
        print("❌ 缺少 requests 库，请 pip install requests")
        return None
    if not API_KEY:
        return None
    try:
        resp = requests.get(f"{BASE_URL}{path}", headers=HEADERS, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", [])
    except Exception as e:
        print(f"⚠️  API 请求失败 ({path}): {e}")
        return None


# ====================== 核心1：抓取今日完场赛事 ======================

def get_all_finished_matches(date_str=None):
    """
    抓取指定日期的完场赛事
    date_str 格式 "YYYY-MM-DD"，默认使用今天
    """
    if date_str is None:
        date_str = datetime.now().strftime("%Y-%m-%d")
    params = {
        "league": LEAGUE_ID,
        "season": SEASON,
        "date": date_str,
        "status": "FT",
    }
    data = _api_get("/fixtures", params=params)
    return data or []


def parse_fixture(fix):
    """把 API 返回的 fixture 结构解析成扁平 dict"""
    fixture = fix.get("fixture", {})
    teams = fix.get("teams", {})
    goals = fix.get("goals", {})
    date_str = fixture.get("date", "").split("T")[0]
    home_name = teams.get("home", {}).get("name", "")
    away_name = teams.get("away", {}).get("name", "")
    hg = goals.get("home")
    ag = goals.get("away")
    score = f"{hg}-{ag}" if hg is not None and ag is not None else "-"

    if hg is None or ag is None:
        res = "平局"
    elif hg > ag:
        res = "主胜"
    elif hg < ag:
        res = "客胜"
    else:
        res = "平局"

    return {
        "fixture_id": fixture.get("id"),
        "date": date_str,
        "home_team": home_name,
        "away_team": away_name,
        "result": res,
        "home_goals": hg,
        "away_goals": ag,
        "score": score,
    }


# ====================== 核心2：自动录入赛果 ======================

def auto_insert_result(match):
    """
    调用 auto_main.py --record --record-score 录入赛果
    返回是否成功
    """
    cmd = (
        f'python3 auto_main.py --record '
        f'"{match["date"]}" "{match["home_team"]}" "{match["away_team"]}" "{match["result"]}" '
        f'--record-score "{match["score"]}"'
    )
    print(f"▶ 执行录入: {cmd}")
    try:
        rc = os.system(cmd)
        return rc == 0
    except Exception as e:
        print(f"❌ 录入失败: {e}")
        return False


# ====================== 核心3：保存特征 & 伤停 ======================

def get_team_stats(fixture_id):
    """
    抓取某场比赛的攻防统计（射门/射正/控球/角球等）
    """
    if fixture_id is None:
        return []
    return _api_get("/fixtures/statistics", params={"fixture": fixture_id}) or []


def get_injuries(fixture_id):
    if fixture_id is None:
        return []
    return _api_get("/injuries", params={"fixture": fixture_id}) or []


def save_match_features(match_info, team_stats):
    """把攻防统计转成 CSV 保存"""
    feat_data = []
    for team in team_stats:
        tname = team.get("team", {}).get("name", "")
        stats_raw = team.get("statistics", [])
        stat_dict = {}
        for s in stats_raw:
            typ = s.get("type", "")
            val = s.get("value")
            if isinstance(val, str) and "%" in val:
                try:
                    stat_dict[typ] = float(val.replace("%", ""))
                except Exception:
                    stat_dict[typ] = 0
            else:
                try:
                    stat_dict[typ] = float(val) if val is not None else 0
                except Exception:
                    stat_dict[typ] = 0

        shots_on = float(stat_dict.get("Shots on Goal", 0))
        shots_off = float(stat_dict.get("Shots off Goal", 0))
        total_shots = shots_on + shots_off
        possession = stat_dict.get("Ball Possession", 50)
        fouls = stat_dict.get("Fouls", 0)
        corners = stat_dict.get("Corner Kicks", 0)

        feat_data.append({
            "fixture_id": match_info["fixture_id"],
            "date": match_info["date"],
            "team": tname,
            "home_team": match_info["home_team"],
            "away_team": match_info["away_team"],
            "shots": total_shots,
            "shots_on_target": shots_on,
            "possession": possession,
            "fouls": fouls,
            "corners": corners,
        })

    if not feat_data:
        print(f"⚠️  无特征可保存：fixture_id={match_info['fixture_id']}")
        return None

    feat_path = os.path.join(FEATURE_DIR, f"feat_{match_info['fixture_id']}.csv")
    pd.DataFrame(feat_data).to_csv(feat_path, index=False, encoding="utf-8-sig")
    print(f"✅ 攻防特征已保存: {feat_path}")
    return feat_path


def save_injury_data(match_info, injury_list):
    """把伤停数据保存为 JSON"""
    if not injury_list:
        print(f"⚠️  无伤停数据：fixture_id={match_info['fixture_id']}")
        return None
    inj_path = os.path.join(INJURY_DIR, f"inj_{match_info['fixture_id']}.json")
    with open(inj_path, "w", encoding="utf-8") as f:
        json.dump(injury_list, f, ensure_ascii=False, indent=2)
    print(f"✅ 伤停数据已保存: {inj_path}")
    return inj_path


# ====================== 核心4：预测 vs 赛果 对齐校验 ======================

def load_local_data():
    df_signal = (
        pd.read_csv(SIGNAL_FILE, encoding="utf-8-sig") if os.path.exists(SIGNAL_FILE)
        else pd.DataFrame()
    )
    df_result = (
        pd.read_csv(MATCH_RESULT_FILE, encoding="utf-8-sig") if os.path.exists(MATCH_RESULT_FILE)
        else pd.DataFrame()
    )
    return df_signal, df_result


def check_data_alignment(df_sig, df_res):
    """在信号和赛果中按日期+队名做匹配，统计预测命中情况"""
    issues = []
    if df_sig.empty or df_res.empty:
        return [], "暂无匹配数据，无需校验"

    # 尝试多种列名组合
    sig_date_col = "date" if "date" in df_sig.columns else df_sig.columns[0]
    sig_home_col = "home_team" if "home_team" in df_sig.columns else "主队"
    sig_away_col = "away_team" if "away_team" in df_sig.columns else "客队"
    res_date_col = "date" if "date" in df_res.columns else df_res.columns[0]
    res_home_col = "home_team"
    res_away_col = "away_team"
    res_result_col = "result" if "result" in df_res.columns else "actual_result"

    # 手动匹配
    matched = []
    for _, res_row in df_res.iterrows():
        rdate = str(res_row.get(res_date_col, "")).strip()
        rhome = str(res_row.get(res_home_col, "")).strip()
        raway = str(res_row.get(res_away_col, "")).strip()
        if not rhome or not raway:
            continue

        cand = df_sig[
            (df_sig[sig_date_col].astype(str).str.strip() == rdate)
            & (df_sig[sig_home_col].astype(str).str.strip() == rhome)
            & (df_sig[sig_away_col].astype(str).str.strip() == raway)
        ]
        if cand.empty:
            continue
        sig_row = cand.iloc[0]
        # 三方向概率
        home_p = float(sig_row.get("主胜概率", sig_row.get("home_win_prob", 0)) or 0)
        draw_p = float(sig_row.get("平局概率", sig_row.get("draw_prob", 0)) or 0)
        away_p = float(sig_row.get("客胜概率", sig_row.get("away_win_prob", 0)) or 0)
        prob_map = {"主胜": home_p, "平局": draw_p, "客胜": away_p}
        pred_res = max(prob_map, key=prob_map.get)
        max_p = prob_map[pred_res]
        actual_res = str(res_row.get(res_result_col, "")).strip()

        total_goals = None
        hg = res_row.get("home_goals")
        ag = res_row.get("away_goals")
        try:
            total_goals = float(hg) + float(ag) if hg is not None and ag is not None else None
        except Exception:
            total_goals = None

        # 大小球比对
        ou_hit = None
        if total_goals is not None and "大球2.5概率" in sig_row.index and "小球2.5概率" in sig_row.index:
            over_p = float(sig_row.get("大球2.5概率", 0))
            under_p = float(sig_row.get("小球2.5概率", 0))
            pred_ou = "大球" if over_p > under_p else "小球"
            actual_ou = "大球" if total_goals >= 3 else "小球"
            ou_hit = (pred_ou == actual_ou)

        matched.append({
            "date": rdate,
            "match": f"{rhome} vs {raway}",
            "predicted": pred_res,
            "predicted_prob": max_p,
            "actual": actual_res,
            "hit": pred_res == actual_res,
            "ou_hit": ou_hit,
            "total_goals": total_goals,
        })
        if pred_res != actual_res:
            issues.append(
                f"[{rdate}] {rhome} vs {raway} | 预测:{pred_res}({max_p:.1%}) 实际:{actual_res} → 方向不符"
            )
            if max_p > 0.7:
                issues.append(
                    f"[{rdate}] {rhome} vs {raway} | 高置信度翻车({max_p:.1%})，模型过度自信"
                )

    if not matched:
        return [], "暂无匹配数据，无需校验"

    total_cnt = len(matched)
    hit_cnt = sum(1 for m in matched if m["hit"])
    summary = (
        f"共 {total_cnt} 场有赛果，胜平负命中 {hit_cnt} 场 ({hit_cnt / total_cnt:.1%})；"
        f"大小球命中 {sum(1 for m in matched if m['ou_hit'] is True)} / "
        f"{sum(1 for m in matched if m['ou_hit'] is not None)} 场"
    )
    return issues, summary


def gen_optimize_suggest(issues):
    """根据问题给出模型优化建议"""
    if not issues:
        return "✅ 本批次预测与赛果对齐良好，暂无显著问题"
    text = "\n".join(issues)
    lines = []
    if "方向不符" in text:
        lines.append("1. 强化攻防统计、主客场、近期战绩特征权重，或基于新特征重训练主胜模型")
    if "高置信度翻车" in text:
        lines.append("2. 下调热门场次置信度，增加冷门容错系数（可在 daily_signal_filter.py 调整校准曲线）")
    if "大小球" in text:
        lines.append("3. 基于新攻防特征重新校准泊松 λ（generate_daily_report.py 已集成 feature_loader）")
    if len(issues) > 3:
        lines.append("4. 检查伤停特征权重，关键球员缺阵需加大修正幅度")
    return "\n".join(lines) if lines else "⚠️  存在对齐异常，建议人工复核"


# ====================== 主流程 ======================

def parse_args():
    p = argparse.ArgumentParser(description="全自动采数 / 特征落地 / 赛果录入 / 对齐校验")
    p.add_argument("--date", default=None, help="指定日期 YYYY-MM-DD，默认今天")
    p.add_argument("--offline", action="store_true", help="离线模式：跳过 API 抓取，仅做对齐校验")
    p.add_argument("--skip-insert", action="store_true", help="仅抓数和存特征，不自动录入赛果")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(f"⚽ 全自动采数 + 特征落地 + 赛果录入 + 对齐校验  @ {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 70)

    init_data_file(MATCH_RESULT_FILE, [
        "date", "home_team", "away_team", "result",
        "home_goals", "away_goals", "actual_total_goals",
    ])

    if not args.offline and not API_KEY:
        print("⚠️  未检测到 API_FOOTBALL_KEY，将跳过 API 抓数，仅执行对齐校验")
        args.offline = True

    fixture_list = []
    if not args.offline:
        print(f"\n▶ 抓取 {args.date or '今日'} 完场赛事（league={LEAGUE_ID}, season={SEASON}）...")
        fixture_list = get_all_finished_matches(date_str=args.date)
        if not fixture_list:
            print("ℹ️  今日暂无完场赛事")
        else:
            print(f"✅ 共抓取 {len(fixture_list)} 场完场比赛")
            for fix in fixture_list:
                match_info = parse_fixture(fix)
                fid = match_info["fixture_id"]
                print(
                    f"\n----- {match_info['home_team']} {match_info['score']} "
                    f"{match_info['away_team']} (fixture_id={fid}) -----"
                )
                # 抓取攻防+伤停
                team_stats = get_team_stats(fid)
                injury_list = get_injuries(fid)

                # 保存结构化特征 & 伤停
                save_match_features(match_info, team_stats)
                save_injury_data(match_info, injury_list)

                # 自动录入赛果
                if not args.skip_insert:
                    ok = auto_insert_result(match_info)
                    if ok:
                        print(f"✅ 赛果 {match_info['score']}({match_info['result']}) 录入成功")
                    else:
                        print(f"⚠️  赛果 {match_info['score']} 录入失败或部分字段为空")
                time.sleep(0.5)
    else:
        print("\n▶ 离线模式，跳过 API 抓数")

    # 对齐校验
    print("\n" + "=" * 70)
    print("▶ 预测 & 赛果 颗粒度对齐校验")
    df_sig, df_res = load_local_data()
    issues, summary_or_note = check_data_alignment(df_sig, df_res)
    print(summary_or_note)
    for item in issues:
        print(f"⚠ {item}")

    # 优化建议
    print("\n----- 模型优化建议 -----")
    print(gen_optimize_suggest(issues))

    print("\n" + "=" * 70)
    print("✅ 全流程执行完毕")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⏹️  用户中断")
        sys.exit(130)
