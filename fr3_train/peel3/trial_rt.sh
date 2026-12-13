#!/usr/bin/env bash
# peel-v3 re-timed round, robot PC (2026-12-07): run the next trial of the fixed order, or trial N again.
#   fr3_train/peel3/trial_rt.sh            next trial (first number without a log, from the current block on)
#   fr3_train/peel3/trial_rt.sh N          trial N (a repeat keeps the old log under logs/redo_<time>/)
#   fr3_train/peel3/trial_rt.sh block K    start (or skip to) block K: later calls without a number continue from there
# 2026-12-13: block 4 (trials 46-60, A P2 Q2) and one more question after every trial (aim).
# Every trial is at the RAISED height. Per trial: tells you what to set up, re-grip + grip check, checks that the server
# on the port runs the expected model, runs the policy (--execute --auto-stop --trial-log), then asks the questions and
# appends a row to trials/peel_v3rt/results.csv. The policy of a trial is NOT shown (blind scoring); SHOW=1 shows it.
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
source fr3_train/peel3/rt_models.sh
T=trials/peel_v3rt; mkdir -p "$T/logs"
log_of() { local f; for f in "$T"/logs/$(printf %02d "$1")_*.json; do [ -e "$f" ] && { echo "$f"; break; }; done; return 0; }

if [ "${1:-}" = block ]; then
  [[ "${2:-}" =~ ^[1234]$ ]] || { echo "用法：fr3_train/peel3/trial_rt.sh block <1|2|3|4>" >&2; exit 2; }
  echo $(( ($2 - 1) * 15 + 1 )) > "$T/block_start"
  echo "从块 $2 开始（第 $(( ($2 - 1) * 15 + 1 ))–$(( $2 * 15 )) 次）。GPU 机上要跑着 fr3_train/peel3/serve_rt.sh $2。"; exit 0
fi
if [ $# -ge 1 ]; then n=$1; else
  n=$(cat "$T/block_start" 2>/dev/null || echo 1); while [ -n "$(log_of $n)" ]; do n=$((n + 1)); done
  if [ $n -gt 60 ]; then echo "60 次已全部完成。"; exit 0; fi
fi
[[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -ge 1 ] && [ "$n" -le 60 ] || { echo "序号必须在 1-60 之间" >&2; exit 2; }
b=$(block_of "$n"); m=$(letter_of "$n"); k=$(( (n - 1) % 15 )); c=L20
p=${ONE_PORT:-$(port_of "$n")}
name=${BUNDLE[$m]%_9999}
who="策略不显示（盲评）"; [ "${SHOW:-0}" = 1 ] && who=${DESC[$m]}

echo "================ 第 $n 次：块 $b，第 $(( k / 3 + 1 )) 轮第 $(( k % 3 + 1 )) 个，垫高；$who ================"
lemon=$(cat "$T/lemon" 2>/dev/null || echo 1)
if [ $k -eq 0 ]; then
  echo "块 $b 开始：台钳下加垫块，柠檬要立得高（和 12-01 下午那一组一样），水平位置不动。换一个新柠檬。"
  echo "GPU 机上要跑着这一块的服务：fr3_train/peel3/serve_rt.sh $b"
  read -r -p "垫块实际厚度（mm）: " sp; echo "$sp" > "$T/spacer_mm"; ask_lemon=new
elif [ $(( k % 3 )) -eq 0 ]; then echo "新一轮：柠檬转面或换新。"; ask_lemon=round
else ask_lemon=; fi
[ $# -ge 1 ] && [ -z "$ask_lemon" ] && ask_lemon=explicit
if [ -n "$ask_lemon" ]; then
  read -r -p "柠檬编号（新柠檬写新号，转面写 2b 这样；回车 = 沿用 $lemon）: " x; lemon=${x:-$lemon}; echo "$lemon" > "$T/lemon"
fi
spacer=$(cat "$T/spacer_mm" 2>/dev/null || echo "?")

# As in the raised block of the first round: re-grip before every trial, then the grip check must pass.
read -r -p "先重夹削皮器（B 打开、A 合上），夹好按回车: " _
python3 fr3_train/peel3/gripcheck.py || { echo "夹持检查没过：再重夹一次，然后重新运行 trial_rt.sh $n" >&2; exit 1; }

echo "检查端口 $p 上的模型 ..."
out=$(fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --server-only 2>&1) \
  || { echo "连不上端口 $p：先在 GPU 机上运行 fr3_train/peel3/serve_rt.sh $b" >&2; exit 1; }
echo "$out" | grep -q "model $name step" \
  || { echo "端口 $p 上不是这次该测的模型（GPU 机上跑的可能是别的块）：tmux kill-session -t peel3rt，再 fr3_train/peel3/serve_rt.sh $b。这次不跑。" >&2; exit 1; }
echo "模型核对通过。"

base=$T/logs/$(printf %02d "$n")_${m}_${c}
old=$(log_of "$n"); redo=""
if [ -n "$old" ]; then
  d=$T/logs/redo_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "${old%.json}".* "$d"/; redo="重做（旧日志在 $d）"
  echo "第 $n 次已有日志，挪到 logs/redo_*"
fi
echo "注意：这一批里有的策略接近柠檬比上一批快。凝胶保护保持开启，手不离 Back 键和急停。"
echo "什么时候按 Back：等刀抬起、离开柠檬、手臂停下以后再按；切得太深、刀柄要碰台钳、卡住或有危险，随时按，别冒险。"
read -r -p "准备好了按回车开始。 " _
trap ':' INT
rc=0; fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --execute --auto-stop \
  --trial-log "$base.json" || rc=$?
trap - INT
end=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('end_reason',''))" "$base.json" 2>/dev/null || echo "无日志(rc=$rc)")
echo "结束原因：$end"
# Gel at rest after the trial (last logged sample, tool in the air): above 2 px the peeler has turned in the grip.
rest=$(python3 -c "import json,sys,math; v=[e['values'] for e in json.load(open(sys.argv[1]))['events'] if e['event']=='tactile']; print(f'{math.hypot(v[-1][0],v[-1][1]):.1f}' if v else 'nan')" "$base.json" 2>/dev/null || echo nan)
python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 2.0 else 1)" "$rest" 2>/dev/null \
  && echo "!! 结束时凝胶静止偏移 $rest px（训练时 90 % 在 1.4 px 以内）：削皮器在夹爪里转动了，下一次重夹时对照 placement_ref.png 最右列。"
# Where and how high did the blade first touch the lemon? A raised block needs contact clearly above the trained
# median: the raised block of 2026-12-01 had median 103 mm, the trained-height block 94 mm, the highest training
# contact 106 mm. Below 98 mm (halfway between the two block medians) the lemon is not raised enough.
python3 - "$base" <<'PY' 2>/dev/null || true
import json, math, sys
import numpy as np
from fr3_demo.kinematics import forward_kinematics
TRAIN = [(515,256),(587,279),(581,276),(596,268),(619,287),(540,323),(604,280),(539,237),(524,203),(447,233),(565,277),(594,302),(578,307),(551,234),(604,235),(629,245),(624,336),(596,283),(568,289),(609,288),(517,237),(573,314),(565,302),(551,318),(648,357),(565,361),(537,277),(589,367),(414,223)]  # first-contact x, y (mm) of the 29 training replays
b = sys.argv[1]; d = json.load(open(b + ".json")); z = np.load(b + ".npz")
gt = next((e["t"] for e in d["events"] if e["event"] == "tactile" and math.hypot(*e["values"][:2]) > 0.5), None)
if gt is None:
    print("这次凝胶没有记到接触（刀刃没碰到柠檬）。"); sys.exit()
j = min(int(np.searchsorted(z["steps_t"], gt)), len(z["steps_t"]) - 1); T = forward_kinematics(z["steps_q"][j])
c = (T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, 0.2])) * 1e3
near = min(math.hypot(c[0] - x, c[1] - y) for x, y in TRAIN)
print(f"刀刃碰到柠檬的位置：x {c[0]:.0f} y {c[1]:.0f} z {c[2]:.0f} mm；离最近的训练位置 {near:.0f} mm")
if c[2] < 98:
    print(f"!! 接触高度 {c[2]:.0f} mm，低于 98 mm：这不算垫高（上次垫高组中位数 103，训练里最高 106）。下一轮把柠檬夹得更高，或加厚垫块。")
if near > 30:
    print("!! 离所有训练过的位置都超过 30 mm，柠檬摆到训练范围外了：摆回训练用过的位置（placement_ref.png），这一轮重做。")
PY
read -r -p "是不是因为刀切得太深（或刀柄碰到台钳）才手动停的？[y/n]: " dp; case $dp in y|Y) deep="STOP_DEEP " ;; *) deep="" ;; esac
read -r -p "刀是不是在空中（没碰到柠檬）就开始削的动作？[y/n]: " ar; case $ar in y|Y) air="AIR_STROKE " ;; *) air="" ;; esac
# 2026-12-13 (block 4): aim is asked directly; in blocks 1-2 it was only in the free notes ("aim poor", "poke from side").
read -r -p "下刀的位置是不是没对准柠檬（落在柠檬旁边、从侧面戳、或刀柄先碰到柠檬）？[y/n]: " ai; case $ai in y|Y) aim="AIM_OFF " ;; *) aim="" ;; esac
read -r -p "削下果皮了吗？[y/n]: " pe; case $pe in y|Y) peeled=1 ;; *) peeled=0 ;; esac
read -r -p "削下的果皮大概多长（cm，回车 = 0）: " len; len=${len:-0}
read -r -p "备注（扎深、卡住等；回车跳过）: " note
csv=$T/results.csv
[ -f "$csv" ] || echo "trial,model,cond,spacer_mm,lemon,peeled,peel_len_cm,end,note" > "$csv"
echo "$n,$m,$c,$spacer,$lemon,$peeled,$len,\"$end\",\"${deep}${air}${aim}${note//\"/\'} gel_rest=${rest}px $redo\"" >> "$csv"
echo "已记入 $csv。"
if [ $k -lt 14 ]; then
  echo "下一次：第 $((n + 1)) 次（块 $b）。运行 fr3_train/peel3/trial_rt.sh"
else
  echo "块 $b 的 15 次全部完成。把结果推上去：git add trials/peel_v3rt && git commit -m 'peel-v3rt block $b' && git push"
  if [ "$b" -lt 4 ]; then
    echo "下一块（块 $((b + 1))）：GPU 机上 tmux kill-session -t peel3rt，再 fr3_train/peel3/serve_rt.sh $((b + 1))；然后这里运行 fr3_train/peel3/trial_rt.sh"
  fi
fi
