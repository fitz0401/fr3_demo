#!/usr/bin/env bash
# peel-v3 robot PC (2026-11-30): free-air force check before the trials (README step 3). No policy motion: each
# --check runs one inference and logs the force window the model sees. Needs server A on port 8005.
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
T=trials/peel_v3; mkdir -p "$T/logs"
run3() {
  for k in 1 2 3; do
    fr3-pi05-run --checkpoint peel_force --policy-port 8005 --prompt 'peel the lemon' --check --trial-log "$T/logs/air_$1_$k.json" \
      > "$T/logs/air_$1_$k.out" 2>&1 || { tail -5 "$T/logs/air_$1_$k.out"; echo "第 $k 次 --check 失败" >&2; exit 1; }
    python3 -c "import json,sys; e=[x for x in json.load(open(sys.argv[1]))['events'] if x['event']=='force']; print('  力窗口均值 fx fy fz mx my mz:', e[0]['wrench_mean'] if e else '无')" "$T/logs/air_$1_$k.json"
  done
}
echo "1) 取下柠檬。用手把刀带到训练高度时柠檬顶面上方约 10 mm、平时落刀的姿态，停住，刀不碰任何东西。"
read -r -p "   放好了按回车（会连做 3 次读数，机器人不动）: " _
run3 h0
echo "2) 把刀竖直抬高 40 mm，姿态尽量不变，停住。"
read -r -p "   放好了按回车: " _
run3 h40
echo "完成。日志在 $T/logs/air_*。之后运行 fr3_train/peel3/trial.sh 开始试验。"
