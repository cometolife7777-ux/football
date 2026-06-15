# -*- coding: utf-8 -*-
""" 单场预测模式的完整演示（模拟输入 y 后的流程） """
import main

print("=" * 60)
print(" 足球预测系统 MVP — 单场预测模式（演示版）")
print("=" * 60)

# 1) 加载数据 + 构建预测引擎
df_raw = main.load_or_generate_data()
predictor = main.build_predictor(df_raw)

# 2) 列出已收录的球队（供你参考）
known = sorted(predictor["elo_ratings"].keys())
print(f"\n 系统已收录 {len(known)} 支球队，示例：")
print("   " + "、".join(known[:30]))
print("   （球队名必须完全一致，中文标点、空格都不能错）")

# 3) 演示预测 3 场
matches = [
    ("曼城",     "利物浦",   "英超",     1.55, 4.20, 6.50),
    ("皇家马德里", "巴塞罗那", "西甲国家德比", 2.30, 3.30, 3.00),
    ("尤文图斯", "AC米兰",  "意甲",     2.10, 3.20, 3.50),
]

for i, (h, a, lg, ho, do, ao) in enumerate(matches, 1):
    print(f"\n=== 【演示第 {i} 场】主队={h} 客队={a} 赔率 {ho}/{do}/{ao} ===")
    main.predict_single_match(
        predictor,
        home_team=h,
        away_team=a,
        league_name=lg,
        home_odds=ho, draw_odds=do, away_odds=ao,
    )

print("\n" + "=" * 60)
print(" 演示结束！")
print(" 在你本机真实终端运行 `python main.py`，主流程跑完后")
print(" 输入 y 回车，就能自己输入球队和赔率进行预测。")
print("=" * 60)
