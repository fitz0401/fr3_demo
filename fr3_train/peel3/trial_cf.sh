#!/usr/bin/env bash
# peel-v3 confirmatory round, robot PC (2026-12-13): run the next trial of the fixed order, or trial N again.
#   fr3_train/peel3/trial_cf.sh            next trial (first number without a log)
#   fr3_train/peel3/trial_cf.sh N          trial N again (the old log goes to logs/redo_<time>/)
# 80 trials = 20 rounds of four; every round runs A twice, P2 once and Q2 once, in the order fixed in cf_models.sh. Every trial is at
# the RAISED height. Per trial: tells you what to set up, re-grip + grip check, checks that the server on the port runs
# the expected model, runs the policy (--execute --auto-stop --trial-log), asks the questions and appends a row to
# trials/peel_v3cf/results.csv. The policy of a trial is NOT shown (blind scoring); SHOW=1 shows it.
# After a round: the script checks the round (contact height, placement) and says whether it stands or is redone.
# After round 10 (trial 40): the script compares the peeled counts once and prints only "continue" or "stop".
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
source fr3_train/peel3/cf_models.sh
T=trials/peel_v3cf; mkdir -p "$T/logs"
TOOL="python3 fr3_train/peel3/cf_tools.py"
log_of() { local f; for f in "$T"/logs/$(printf %02d "$1")_*.json; do [ -e "$f" ] && { echo "$f"; break; }; done; return 0; }

if [ $# -ge 1 ]; then n=$1; else
  n=1; while [ $n -le $CF_N ] && [ -n "$(log_of $n)" ]; do n=$((n + 1)); done
  if [ $n -gt $CF_N ]; then echo "$CF_N 次已全部完成。把结果推上去：git add trials/peel_v3cf && git commit -m 'peel-v3cf rounds 11-20' && git push"; exit 0; fi
fi
[[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -ge 1 ] && [ "$n" -le $CF_N ] || { echo "序号必须在 1-$CF_N 之间" >&2; exit 2; }
if [ "$n" -gt $CF_LOOK ]; then
  case $($TOOL look "$T/results.csv" $CF_LOOK) in
    continue) ;;
    stop) echo "中期检查的结论是停止：实验在第 $CF_LOOK 次结束，后面的不做。把结果推上去。" >&2; exit 1 ;;
    *) echo "前 $CF_LOOK 次还没有全部记入 results.csv，先把它们做完。" >&2; exit 1 ;;
  esac
fi
r=$(cf_round_of "$n"); m=$(cf_letter_of "$n"); k=$(( (n - 1) % 4 )); c=L20
p=${ONE_PORT:-${CF_PORT[$m]}}
name=${BUNDLE[$m]%_9999}
who="策略不显示（盲评）"; [ "${SHOW:-0}" = 1 ] && who=${DESC[$m]}

echo "================ 第 $n 次：第 $r 轮（共 20 轮）第 $(( k + 1 )) 个，垫高；$who ================"
lemon=$(cat "$T/lemon" 2>/dev/null || echo 1)
if [ ! -s "$T/spacer_mm" ]; then
  echo "开始：台钳下加垫块，柠檬要立得高（和块 4 一样），水平位置不动。"
  echo "GPU 机上要跑着三个服务：fr3_train/peel3/serve_cf.sh"
  read -r -p "垫块实际厚度（mm）: " sp; echo "$sp" > "$T/spacer_mm"
fi
if [ $k -eq 0 ]; then
  echo "新一轮：柠檬转面或换新。这一轮的 4 次之间台钳和柠檬都不动。"
  read -r -p "在俯视相机里对照 placement_ref.png 确认台钳位置，对上了按回车: " _
  ask_lemon=round
else ask_lemon=; fi
[ $# -ge 1 ] && [ -z "$ask_lemon" ] && ask_lemon=explicit
if [ -n "$ask_lemon" ]; then
  read -r -p "柠檬编号（新柠檬写新号，转面写 2b 这样；回车 = 沿用 $lemon）: " x; lemon=${x:-$lemon}; echo "$lemon" > "$T/lemon"
fi
spacer=$(cat "$T/spacer_mm")

# As in every raised block: re-grip before every trial, then the grip check must pass.
# Without the controller (KB=1, or no /dev/input/js0) the re-grip goes through the keyboard helper, and a run is stopped
# with Ctrl+C in this window instead of Back.
kb=0; if [ "${KB:-0}" = 1 ] || [ ! -e /dev/input/js0 ]; then kb=1; fi
if [ "$kb" = 1 ]; then
  echo "没有控制器：用键盘重夹（回零位、打开、摆好、合上）。"
  python3 fr3_train/peel3/kb_regrip.py ${KB_MOCK:+--mock} || { echo "键盘重夹没有完成：重新运行 trial_cf.sh $n" >&2; exit 1; }
else
  read -r -p "先重夹削皮器（B 打开、A 合上），夹好按回车: " _
fi
python3 fr3_train/peel3/gripcheck.py || { echo "夹持检查没过：再重夹一次，然后重新运行 trial_cf.sh $n" >&2; exit 1; }

echo "检查端口 $p 上的模型 ..."
out=$(fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --server-only 2>&1) \
  || { echo "连不上端口 $p：先在 GPU 机上运行 fr3_train/peel3/serve_cf.sh" >&2; exit 1; }
echo "$out" | grep -q "model $name step" \
  || { echo "端口 $p 上不是这次该测的模型：GPU 机上 tmux kill-session -t peel3cf，再 fr3_train/peel3/serve_cf.sh。这次不跑。" >&2; exit 1; }
echo "模型核对通过。"

base=$T/logs/$(printf %02d "$n")_${m}_${c}
old=$(log_of "$n"); redo=""
if [ -n "$old" ]; then
  d=$T/logs/redo_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "${old%.json}".* "$d"/; redo="重做（旧日志在 $d）"
  echo "第 $n 次已有日志，挪到 logs/redo_*"
fi
if [ "$kb" = 1 ]; then
  echo "凝胶保护保持开启。没有控制器：停止用 Ctrl+C（在这个窗口里按，跑的时候不要切到别的窗口），手不离急停。"
  echo "什么时候按 Ctrl+C：等刀抬起、离开柠檬、手臂停下以后再按；切得太深、刀柄要碰台钳、卡住或有危险，随时按，来不及就拍急停。"
else
  echo "凝胶保护保持开启，手不离 Back 键和急停。"
  echo "什么时候按 Back：等刀抬起、离开柠檬、手臂停下以后再按；切得太深、刀柄要碰台钳、卡住或有危险，随时按，别冒险。"
fi
read -r -p "准备好了按回车开始。 " _
trap ':' INT
rc=0; fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --execute --auto-stop \
  --trial-log "$base.json" || rc=$?
trap - INT
end=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('end_reason',''))" "$base.json" 2>/dev/null || echo "无日志(rc=$rc)")
echo "结束原因：$end"
# A run that never executed a step (or wrote no log) is a runner fault, not a trial: its files are set aside, nothing is
# recorded, and the next call runs the same number again.
steps=$($TOOL steps "$base.json" 2>/dev/null || echo 0)
if [ "$steps" -eq 0 ]; then
  d=$T/logs/fault_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "$base".* "$d"/ 2>/dev/null || true
  echo "!! 这一次机器人一步都没有执行（$end），不算一次试验，不记录。检查机器人和服务以后，重新运行 fr3_train/peel3/trial_cf.sh" >&2; exit 1
fi
# Gel at rest after the trial (last logged sample, tool in the air): above 2 px the peeler has turned in the grip.
rest=$(python3 -c "import json,sys,math; v=[e['values'] for e in json.load(open(sys.argv[1]))['events'] if e['event']=='tactile']; print(f'{math.hypot(v[-1][0],v[-1][1]):.1f}' if v else 'nan')" "$base.json" 2>/dev/null || echo nan)
python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 2.0 else 1)" "$rest" 2>/dev/null \
  && echo "!! 结束时凝胶静止偏移 $rest px（训练时 90 % 在 1.4 px 以内）：削皮器在夹爪里转动了，下一次重夹时对照 placement_ref.png 最右列。"
$TOOL contact "$base" 2>/dev/null || true
read -r -p "是不是因为刀切得太深（或刀柄碰到台钳）才手动停的？[y/n]: " dp; case $dp in y|Y) deep="STOP_DEEP " ;; *) deep="" ;; esac
read -r -p "刀是不是在空中（没碰到柠檬）就开始削的动作？[y/n]: " ar; case $ar in y|Y) air="AIR_STROKE " ;; *) air="" ;; esac
read -r -p "下刀的位置是不是没对准柠檬（落在柠檬旁边、从侧面戳、或刀柄先碰到柠檬）？[y/n]: " ai; case $ai in y|Y) aim="AIM_OFF " ;; *) aim="" ;; esac
read -r -p "削下果皮了吗？[y/n]: " pe; case $pe in y|Y) peeled=1 ;; *) peeled=0 ;; esac
# New in this round: "shallow" is asked directly (in block 4 it was derived: contact, not unsafe, nothing peeled).
sh=""; len=0
if [ $peeled -eq 0 ]; then
  read -r -p "刀碰到了柠檬、位置也对，但削得太浅（只蹭到表面）所以没削下果皮，是这样吗？[y/n]: " s; case $s in y|Y) sh="SHALLOW " ;; esac
else
  read -r -p "削下的果皮多长（用尺量，cm，一位小数）: " len; len=${len:-0}
fi
read -r -p "备注（扎深、卡住等；回车跳过）: " note
csv=$T/results.csv
[ -f "$csv" ] || echo "trial,model,cond,spacer_mm,lemon,peeled,peel_len_cm,end,note" > "$csv"
echo "$n,$m,$c,$spacer,$lemon,$peeled,$len,\"$end\",\"${deep}${air}${aim}${sh}${note//\"/\'} gel_rest=${rest}px $redo\"" >> "$csv"
echo "已记入 $csv。"
if [ $k -eq 3 ]; then
  echo "---- 第 $r 轮做完，检查这一轮 ----"
  $TOOL round "$T" $((n - 3)) 2>/dev/null || echo "（这一轮的自动检查没有跑成，按 PROCEDURE.md 第 6 节自己判断是否重做。）"
fi
if [ "$n" -eq $CF_LOOK ]; then
  echo "==== 第 10 轮做完：中期检查（规则在试验前已定，这里只给结论，不显示各策略的数字）===="
  echo "若上面提示这一轮要重做，先重做，再运行 fr3_train/peel3/trial_cf.sh，它会重新做这个检查。"
  case $($TOOL look "$csv" $CF_LOOK) in
    continue) echo "结论：继续，做第 41–80 次。先把前 10 轮推上去：git add trials/peel_v3cf && git commit -m 'peel-v3cf rounds 1-10' && git push" ;;
    stop) echo "结论：停止，实验到这里结束。把结果推上去：git add trials/peel_v3cf && git commit -m 'peel-v3cf rounds 1-10 (stopped at the look)' && git push" ;;
    *) echo "前 $CF_LOOK 次的记录不全，检查 results.csv。" ;;
  esac
elif [ "$n" -eq $CF_N ]; then
  echo "$CF_N 次全部完成。把结果推上去：git add trials/peel_v3cf && git commit -m 'peel-v3cf rounds 11-20' && git push"
else
  echo "下一次：运行 fr3_train/peel3/trial_cf.sh"
fi
