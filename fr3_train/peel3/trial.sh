#!/usr/bin/env bash
# peel-v3 robot PC (2026-11-30): run the next trial of the fixed order, or trial N again.
#   fr3_train/peel3/trial.sh        next trial (first number without a log)
#   fr3_train/peel3/trial.sh N      trial N (a repeat keeps the old log under logs/redo_<time>/)
# Per trial: tells you what to set up, checks that the server on the port runs the expected model, runs the policy
# (--execute --auto-stop --trial-log), then asks three questions and appends a row to trials/peel_v3/results.csv.
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
T=trials/peel_v3; mkdir -p "$T/logs"
# Order (README): 1-6 L0 = A B | B A | A B ; 7-21 L20 = A B W | W B A | A B W | W B A | A B W ; 22-36 = top-up, as 7-21.
ORDER=(- A B B A A B  A B W W B A A B W W B A A B W  A B W W B A A B W W B A A B W)
declare -A PORT=([A]=8005 [B]=8006 [W]=8007)
declare -A NAME=([A]=pi05_peel3_a_s0 [B]=pi05_peel3_b_s0 [W]=pi05_peel3_b_nowrist_s0)
declare -A DESC=([A]="A 常规训练" [B]="B 丢弃训练" [W]="W = B 关腕部相机")
log_of() { local f; for f in "$T"/logs/$(printf %02d "$1")_*.json; do [ -e "$f" ] && { echo "$f"; break; }; done; return 0; }

if [ $# -ge 1 ]; then n=$1; else
  n=1; while [ -n "$(log_of $n)" ]; do n=$((n + 1)); done
  if [ $n -eq 22 ]; then echo "21 次已全部完成。只有 JUPITER 那边说要补次数时，才运行 fr3_train/peel3/trial.sh 22。"; exit 0; fi
fi
[ "$n" -ge 1 ] && [ "$n" -le 36 ] || { echo "序号必须在 1-36 之间" >&2; exit 2; }
m=${ORDER[$n]}; if [ "$n" -le 6 ]; then c=L0; else c=L20; fi
p=${ONE_PORT:-${PORT[$m]}}

echo "================ 第 $n 次：${DESC[$m]}，条件 $c（$([ $c = L0 ] && echo 训练高度 || echo 垫高)） ================"
lemon=$(cat "$T/lemon" 2>/dev/null || echo 1)
case $n in
  1)  echo "块 1（训练高度）：台钳下不加垫块。柠檬放在训练时用过的位置，换一个新柠檬。"; ask_lemon=new ;;
  7)  echo "块 2（垫高）：台钳下加 15–20 mm 垫块，水平位置不动。换一个新柠檬。"
      read -r -p "垫块实际厚度（mm）: " sp; echo "$sp" > "$T/spacer_mm"; ask_lemon=new ;;
  22) echo "补测（垫高，同一个垫块）：换一个新柠檬。"; ask_lemon=new ;;
  3|5|10|13|16|19|25|28|31|34) echo "新一轮：柠檬转面或换新。"; ask_lemon=round ;;
  *) ask_lemon= ;;
esac
[ $# -ge 1 ] && [ -z "$ask_lemon" ] && ask_lemon=explicit
if [ -n "$ask_lemon" ]; then
  read -r -p "柠檬编号（新柠檬写新号，转面写 2b 这样；回车 = 沿用 $lemon）: " x; lemon=${x:-$lemon}; echo "$lemon" > "$T/lemon"
fi
if [ $c = L0 ]; then spacer=0; else spacer=$(cat "$T/spacer_mm" 2>/dev/null || echo "?"); fi

if [ "$c" = L20 ]; then
  # 2026-11-30 (user): re-grip before every raised trial, as in the 11-21 collection, then the grip check must pass.
  read -r -p "每次垫高试验之前先重夹削皮器（B 打开、A 合上），夹好按回车: " _
  if [ -f fr3_train/peel3/gripcheck.py ]; then
    python3 fr3_train/peel3/gripcheck.py || { echo "夹持检查没过：再重夹一次，然后重新运行 trial.sh $n" >&2; exit 1; }
  else
    echo "!! 还没有 fr3_train/peel3/gripcheck.py：先让 agent 写好并推上来再跑垫高试验" >&2; exit 1
  fi
fi
echo "检查端口 $p 上的模型 ..."
out=$(fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --server-only 2>&1) \
  || { echo "$out" | tail -5; echo "连不上端口 $p：先在 GPU 机上运行 fr3_train/peel3/serve.sh" >&2; exit 1; }
echo "$out" | grep -q "model ${NAME[$m]} step" \
  || { echo "$out" | grep "peel_force server" || true; echo "端口 $p 上不是 ${NAME[$m]}，这次不跑" >&2; exit 1; }
echo "$out" | grep "peel_force server"

base=$T/logs/$(printf %02d "$n")_${m}_${c}
old=$(log_of "$n"); redo=""
if [ -n "$old" ]; then
  d=$T/logs/redo_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "${old%.json}".* "$d"/; redo="重做（旧日志在 $d）"
  echo "第 $n 次已有日志，挪到 $d"
fi
echo "什么时候按 Back：等刀抬起、离开柠檬、手臂停下以后再按（收刀时刻要从日志里算）；切得太深、刀柄要碰台钳、卡住或有危险，随时按，别冒险。"
read -r -p "准备好了按回车开始。 " _
trap ':' INT
rc=0; fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --execute --auto-stop \
  --trial-log "$base.json" || rc=$?
trap - INT
end=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('end_reason',''))" "$base.json" 2>/dev/null || echo "无日志(rc=$rc)")
echo "结束原因：$end"
# Gel at rest after the trial (last logged sample, tool in the air): above 2 px the peeler has turned in the grip
# (training replays end at 0.76 px median, 1.44 px p90, 3.3 px max).
rest=$(python3 -c "import json,sys,math; v=[e['values'] for e in json.load(open(sys.argv[1]))['events'] if e['event']=='tactile']; print(f'{math.hypot(v[-1][0],v[-1][1]):.1f}' if v else 'nan')" "$base.json" 2>/dev/null || echo nan)
regrip=$(python3 -c "import sys; print(1 if float(sys.argv[1]) > 2.0 else 0)" "$rest" 2>/dev/null || echo 1)
if [ "$regrip" = 1 ]; then
  echo "!! 结束时凝胶静止偏移 $rest px（训练时 90 % 在 1.4 px 以内）：削皮器在夹爪里转动了。"
  echo "!! 下一次之前重新夹削皮器（B 打开、A 合上，凝胶会在新夹持上归零），对照 fr3_train/peel3/placement_ref.png 最右列。"
fi
# Where did the blade first touch the lemon? Warn only when that place is outside the trained placements (no training
# contact within 30 mm; the trained placements' own spread is <= 24 mm). Within a round all arms face the same lemon.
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
if near > 30:
    print("!! 离所有训练过的位置都超过 30 mm，柠檬摆到训练范围外了：摆回训练用过的位置（placement_ref.png），这一轮重做。")
PY
read -r -p "是不是因为刀切得太深（或刀柄碰到台钳）才手动停的？[y/n]: " dp; case $dp in y|Y) deep="STOP_DEEP " ;; *) deep="" ;; esac
read -r -p "削下果皮了吗？[y/n]: " pe; case $pe in y|Y) peeled=1 ;; *) peeled=0 ;; esac
read -r -p "削下的果皮大概多长（cm，回车 = 0）: " len; len=${len:-0}
read -r -p "备注（扎深、空中削、卡住等；回车跳过）: " note
csv=$T/results.csv
[ -f "$csv" ] || echo "trial,model,cond,spacer_mm,lemon,peeled,peel_len_cm,end,note" > "$csv"
echo "$n,$m,$c,$spacer,$lemon,$peeled,$len,\"$end\",\"${deep}${note//\"/\'} gel_rest=${rest}px $redo\"" >> "$csv"
echo "已记入 $csv。"
nx=$((n + 1))
if [ $nx -le 21 ] || { [ $n -ge 22 ] && [ $nx -le 36 ]; }; then
  echo "下一次：第 $nx 次，${DESC[${ORDER[$nx]}]}，$([ $nx -le 6 ] && echo L0 || echo L20)。运行 fr3_train/peel3/trial.sh"
else
  echo "这一批全部完成。把结果推上去：git add trials/peel_v3 && git commit -m 'peel-v3 trials' && git push"
fi
