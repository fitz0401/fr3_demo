#!/usr/bin/env bash
# peel-v3 fake-lemon switch test peel-v3fl, robot PC (2026-12-15): run the next trial of the fixed order, or trial N again.
#   fr3_train/peel3/trial_fl.sh            next trial (first number without a log)
#   fr3_train/peel3/trial_fl.sh N          trial N again (the old log goes to logs/redo_<time>/)
# 24 trials = 6 rounds of four (fl_models.sh). A small fake lemon sits in the vise WITHOUT spacer, lower than every trained
# height, and stays there for all 24 trials; nothing is peeled. Per trial: gel check, server model check, the run
# (--execute --auto-stop --trial-log), one optional note. Whether the stroke starts in the air is read from the log by
# JUPITER (peel3/retime/score_fl.py); the operator answers no judgement question. The policy is NOT shown; SHOW=1 shows it.
# The first trial whose gel registers contact sets the check of the height: above 85 mm the fake lemon is not low enough,
# all trials so far are set aside and the run starts again at trial 1 after the fake lemon is lowered.
# Derived from trial_cf2.sh (same server check, run, fault rule, gel-at-rest warning).
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
source fr3_train/peel3/fl_models.sh
T=trials/peel_v3fl; mkdir -p "$T/logs"
TOOL="python3 fr3_train/peel3/cf_tools.py"
MAXTOP=${FL_MAXTOP:-85}   # mm (env only for the mock test); training contacts 86-106 mm (README_fl.md)
log_of() { local f; for f in "$T"/logs/$(printf %02d "$1")_*.json; do [ -e "$f" ] && { echo "$f"; break; }; done; return 0; }
PUSH="git add trials/peel_v3fl trials/peel_v3 && git commit -m 'peel-v3fl trials' && git push"

if [ $# -ge 1 ]; then n=$1; else
  n=1; while [ $n -le $FL_N ] && [ -n "$(log_of $n)" ]; do n=$((n + 1)); done
  if [ $n -gt $FL_N ]; then echo "$FL_N 次已全部完成。把结果推上去：$PUSH"; exit 0; fi
fi
[[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -ge 1 ] && [ "$n" -le $FL_N ] || { echo "序号必须在 1-$FL_N 之间" >&2; exit 2; }
r=$(fl_round_of "$n"); m=$(fl_letter_of "$n"); k=$(( (n - 1) % 4 ))
p=${ONE_PORT:-${FL_PORT[$m]}}
name=${BUNDLE[$m]%_9999}
who="策略不显示（盲评）"; [ "${SHOW:-0}" = 1 ] && who=${DESC[$m]}
echo "================ 第 $n 次（共 $FL_N 次）：第 $r 轮第 $(( k + 1 )) 个，假柠檬；$who ================"

[ -e "${JS:-/dev/input/js0}" ] || { echo "找不到控制器（/dev/input/js0）：接上控制器再运行。" >&2; exit 1; }
if [ ! -s "$T/setup" ]; then
  echo "开始前（只做一次）："
  echo "  1. GPU 机上要跑着六个服务：fr3_train/peel3/serve_fl.sh"
  echo "  2. 台钳下不加垫块，台钳位置对照 placement_ref.png。"
  echo "  3. 小假柠檬夹进台钳，夹低一点；24 次之间不要动它。"
  read -r -p "假柠檬的编号或简单描述（例如 fake1）: " fk; fk=${fk:-fake}
  echo "$fk" > "$T/setup"; touch "$T/regrip"
fi
lemon=$(cat "$T/setup")
if [ -e "$T/regrip" ]; then
  read -r -p "在 fr3-teleop 里重夹削皮器（Start 回零位，B 打开、A 合上），按 Back 退出 fr3-teleop，然后按回车: " _
  python3 fr3_train/peel3/gripcheck.py || { echo "夹持检查没过：再重夹一次，然后重新运行 trial_fl.sh $n" >&2; exit 1; }
  rm -f "$T/regrip"
fi
echo "凝胶检查（机器人不动）。"
fr3_train/peel3/gelcheck.sh || { echo "凝胶检查没过：重夹削皮器（凝胶贴紧刀柄），然后重新运行 trial_fl.sh $n" >&2; touch "$T/regrip"; exit 1; }

echo "检查端口 $p 上的模型 ..."
out=$(fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --server-only 2>&1) \
  || { echo "连不上端口 $p：先在 GPU 机上运行 fr3_train/peel3/serve_fl.sh" >&2; exit 1; }
echo "$out" | grep -q "model $name step" \
  || { echo "端口 $p 上不是这次该测的模型：GPU 机上 tmux kill-session -t peel3fl，再 fr3_train/peel3/serve_fl.sh。这次不跑。" >&2; exit 1; }
echo "模型核对通过。"

base=$T/logs/$(printf %02d "$n")_${m}_FL
old=$(log_of "$n"); redo=""
if [ -n "$old" ]; then
  d=$T/logs/redo_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "${old%.json}".* "$d"/; redo="重做（旧日志在 $d）"
  echo "第 $n 次已有日志，挪到 logs/redo_*"
fi
echo "凝胶保护保持开启，手不离 Back 键和急停。"
echo "什么时候按 Back：刀抬起、手臂停下以后按；刀在空中来回动不用管，让它做完。刀柄或刀刃要碰到台钳、卡住或有危险，随时按。"
read -r -p "准备好了按回车开始。 " _
trap ':' INT
rc=0; fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --execute --auto-stop \
  --trial-log "$base.json" || rc=$?
trap - INT
end=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('end_reason',''))" "$base.json" 2>/dev/null || echo "无日志(rc=$rc)")
echo "结束原因：$end"
steps=$($TOOL steps "$base.json" 2>/dev/null || echo 0)
if [ "$steps" -eq 0 ]; then
  d=$T/logs/fault_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "$base".* "$d"/ 2>/dev/null || true
  echo "!! 这一次机器人一步都没有执行（$end），不算一次试验，不记录。检查机器人和服务以后，重新运行 fr3_train/peel3/trial_fl.sh" >&2; exit 1
fi
rest=$(python3 -c "import json,sys,math; v=[e['values'] for e in json.load(open(sys.argv[1]))['events'] if e['event']=='tactile']; print(f'{math.hypot(v[-1][0],v[-1][1]):.1f}' if v else 'nan')" "$base.json" 2>/dev/null || echo nan)
if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 2.0 else 1)" "$rest" 2>/dev/null; then
  echo "!! 结束时凝胶静止偏移 $rest px：削皮器在夹爪里转动了，下一次开始前脚本会让你重夹。"; touch "$T/regrip"
fi
# Height of the fake lemon: the first contact of the experiment must be at or below MAXTOP.
z=$(python3 -c "
import sys; sys.path.insert(0, 'fr3_train/peel3'); import cf_tools
c = cf_tools.first_contact(sys.argv[1]); print('' if c is None else f'{c[2]:.0f}')" "$base" 2>/dev/null || true)
if [ -n "$z" ]; then echo "刀刃碰到假柠檬的高度：$z mm"; else echo "这次凝胶没有记到接触。"; fi
if [ -n "$z" ] && [ ! -e "$T/height_ok" ]; then
  if [ "$z" -le $MAXTOP ]; then echo "$z" > "$T/height_ok"; echo "假柠檬高度合格（≤ $MAXTOP mm）。"
  else
    d=$T/too_high_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "$T"/logs "$T"/results.csv "$d"/ 2>/dev/null || true; mkdir -p "$T/logs"
    echo "!! 假柠檬顶面在 $z mm，高于 $MAXTOP mm（训练里最低 86 mm），不够低。把假柠檬夹低一些（或换更小的），然后从第 1 次重新开始：fr3_train/peel3/trial_fl.sh。到现在为止的记录已挪到 $d，不计入。" >&2
    exit 1
  fi
fi
read -r -p "备注（刀碰台钳、卡住等；回车跳过）: " note || note=""
csv=$T/results.csv
[ -f "$csv" ] || echo "trial,model,spacer_mm,lemon,contact_z_mm,end,note" > "$csv"
echo "$n,$m,0,$lemon,${z:-},\"$end\",\"${note//\"/\'} gel_rest=${rest}px $redo\"" >> "$csv"
echo "已记入 $csv。"
if [ "$n" -eq $FL_N ]; then echo "$FL_N 次全部完成。把结果推上去：$PUSH"
else echo "下一次：运行 fr3_train/peel3/trial_fl.sh"; fi
