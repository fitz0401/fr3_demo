#!/usr/bin/env bash
# peel-v3 robot PC (2026-11-30): does the gel still feel the blade? Run after every re-grip, before the next trial.
# One --check run (the robot does not move) while you push the blade up by hand; passes above 1 px of gel shift.
# Basis: in the good L0 trials the gel read 1-6 px whenever the arm pressed with fz > 5 N; in trials 7-9 only 0.1-0.2 px.
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
T=trials/peel_v3; mkdir -p "$T/logs"; log=$T/logs/gelcheck_$(date +%Y%m%d_%H%M%S).json
echo "1) 刀悬空、不碰任何东西。按回车后程序先给凝胶归零，约 2 秒，这时别碰刀。"
echo "2) 看到 'Collecting wine proprio history' 后，用手指把刀刃往上顶住，用大约削皮时的力，一直顶到打印 'CHECK PASSED' 再松手（约 6 秒）。"
read -r -p "准备好了按回车: " _
fr3-pi05-run --checkpoint peel_force --policy-port 8005 --prompt 'peel the lemon' --check --trial-log "$log" \
  || { echo "--check 失败，见上面的报错" >&2; exit 1; }
python3 - "$log" <<'PY'
import json, math, sys
d = json.load(open(sys.argv[1]))
t = [e for e in d["events"] if e["event"] == "tactile"]; f = [e for e in d["events"] if e["event"] == "force"]
if not t:
    print("日志里没有凝胶读数，再做一次"); sys.exit(1)
v = t[-1]["values"]; s = math.hypot(v[0], v[1]); fz = f[-1]["wrench_mean"][2] if f else float("nan")
print(f"压着刀时：凝胶偏移 {s:.2f} px，力 fz {fz:+.1f} N")
if s > 1.0:
    print("通过：凝胶感觉得到刀上的力，可以继续试验。")
else:
    print("没通过：凝胶几乎感觉不到刀上的力。重新夹紧削皮器，让凝胶贴紧刀柄；看一眼凝胶表面有没有破损或起皱；再做一次。")
    sys.exit(2)
PY
