#!/bin/bash

echo "=== 步骤1：生成完整信号文件 daily_signals_report.csv ==="
python generate_daily_report.py

echo "=== 步骤2：打印三方向完整日报（含胜平负、比分、风控标签） ==="
python daily_push.py --print --full

echo "✅ 日报生成完成，上面就是完整的三方向分析内容"
chmod +x run_full_report.sh
