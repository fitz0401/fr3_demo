#!/usr/bin/env bash
# peel-v3 switch session peel-v3sw, robot PC (2026-12-25): run the next trial of the fixed order, or trial N again.
#   fr3_train/peel3/trial_sw.sh            next trial (first number without a log)
#   fr3_train/peel3/trial_sw.sh N          trial N again (the old log goes to logs/redo_<time>/)
# 123 trials in two parts (sw_models.sh, README_sw.md):
#   part 1, servers: set P (plain and re-timed; nothing new is needed)
#     LO    1-36   real lemon clamped LOW (as the fake lemon of 12-21), no spacer, nothing is overridden; after the run
#                  the operator answers whether a strip came off (blind) and measures it
#     IN   37-54   small fake lemon, low; from 210 mm on the policy is FED a recorded contact touch (blade in the air)
#     WH   55-81   real lemon on the 15 mm spacer; once the gel registers contact the policy is FED free-air touch
#                  (18 trials); in 9 control trials of the re-timed policies touch is left as measured
#   part 2, servers: set D (the dropout recipes; needs the three new bundles)
#     FL   82-105  fake lemon, low, no spacer, as peel-v3fl
#     IN  106-123  same fake lemon; touch injection
# Per trial: gel check, server model check, the run (--execute --auto-stop --trial-log), then the questions (LO) or one
# optional note. Except for the strip questions of LO nothing is judged by the operator: stroke onsets are read from the
# logs (score_sw.py). The policy is NOT shown; SHOW=1 shows it.
# The gel guard and the contact limits read the real gel and the real force in every stage.
# Derived from trial_fl.sh (server check, run, fault rule, gel-at-rest warning, fake-lemon height rule) and trial_cf2.sh
# (the strip questions).
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
source fr3_train/peel3/sw_models.sh
T=trials/peel_v3sw; mkdir -p "$T/logs"
TOOL="python3 fr3_train/peel3/sw_tools.py"
MAXTOP=${SW_MAXTOP:-$SW_MAXTOP_FAKE}   # mm (env only for the mock test)
pad() { printf %03d "$1"; }
log_of() { local f; for f in "$T"/logs/$(pad "$1")_*.json; do [ -e "$f" ] && { echo "$f"; break; }; done; return 0; }
PUSH="git add trials/peel_v3sw trials/peel_v3 && git commit -m 'peel-v3sw trials' && git push"

if [ $# -ge 1 ]; then n=$1; else
  n=1; while [ $n -le $SW_N ] && [ -n "$(log_of $n)" ]; do n=$((n + 1)); done
  if [ $n -gt $SW_N ]; then echo "$SW_N 次已全部完成。把结果推上去：$PUSH"; exit 0; fi
fi
[[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -ge 1 ] && [ "$n" -le $SW_N ] || { echo "序号必须在 1-$SW_N 之间" >&2; exit 2; }
stage=$(sw_stage "$n"); set_=$(sw_set "$n"); r=$(sw_round "$n"); m=$(sw_letter "$n"); felt=$(sw_felt "$n"); first=$(sw_first "$n")
p=${ONE_PORT:-${SW_PORT[$m]}}
name=${BUNDLE[$m]%_9999}
case $stage in
  LO) what="真柠檬夹低";;
  FL) what="假柠檬";;
  IN) what="假柠檬 + 注入触觉";;
  WH) what="真柠檬垫高 + 屏蔽触觉";;
esac
who="策略不显示（盲评）"
if [ "${SHOW:-0}" = 1 ]; then
  who=${DESC[$m]}
  if [ "$stage" = WH ]; then if [ "$felt" = 1 ]; then who="$who，对照（不屏蔽）"; else who="$who，屏蔽触觉"; fi; fi
fi
echo "================ 第 $n 次（共 $SW_N 次）：$what，第 $r 轮；$who ================"

[ -e "${JS:-/dev/input/js0}" ] || { echo "找不到控制器（/dev/input/js0）：接上控制器再运行。" >&2; exit 1; }
if [ "$stage" = LO ] && [ ! -s "$T/setup_low" ]; then
  echo "开始前（只做一次）："
  echo "  1. GPU 机上要跑着六个服务：fr3_train/peel3/serve_sw.sh P"
  echo "  2. 台钳下不加垫块，台钳位置对照 placement_ref.png。"
  echo "  3. 真柠檬要夹得和 12-21 的假柠檬一样低：刀碰到它时刀尖不高于 $SW_MAXTOP_LO mm（训练里最低 86 mm）。"
  echo "     做法：先把小假柠檬按 12-21 的高度夹好，量它的最高点高出钳口多少；真柠檬的最高点不高于这个数"
  echo "     （挑小柠檬，或把柠檬夹深一些）。高度由日志核对：每个柠檬第一次被刀碰到时脚本会报出高度，太高会让你夹低重做这一轮。"
  echo "  4. 一共 6 轮、每轮 6 次、每轮一个新柠檬；每次开始前把柠檬转到完好的一面，夹回同样的高度。"
  read -r -p "真柠檬的高度是怎么定的（例如：最高点高出钳口 xx mm）: " how; how=${how:-unspecified}
  echo "$how" > "$T/setup_low"; touch "$T/regrip"
fi
if { [ "$stage" = FL ] || [ "$stage" = IN ]; } && [ ! -s "$T/setup_fake_$set_" ]; then
  echo "换装置（这一部分只做一次，和 12-21 的假柠檬试验一样）："
  echo "  1. GPU 机上要跑着六个服务：fr3_train/peel3/serve_sw.sh $set_"
  echo "  2. 台钳下不加垫块，台钳位置对照 placement_ref.png。"
  if [ "$set_" = P ]; then echo "  3. 取下真柠檬，把小假柠檬夹进台钳，夹低一点（12-21 那次的高度）；第 37-54 次之间不要动它。"
  else echo "  3. 小假柠檬夹进台钳，夹低一点（12-21 那次的高度）；第 82-123 次之间不要动它。"; fi
  read -r -p "假柠檬的编号或简单描述（例如 plastic）: " fk; fk=${fk:-fake}
  echo "$fk" > "$T/setup_fake_$set_"; touch "$T/regrip"
fi
if [ "$stage" = WH ] && [ ! -s "$T/setup_real" ]; then
  echo "换装置（只做一次，和 12-13 / 12-15 的垫高试验一样）："
  echo "  1. 取下假柠檬。"
  echo "  2. 台钳下加 15 mm 垫块，台钳位置对照 placement_ref.png。"
  echo "  3. 夹上真柠檬（正常高度，不用夹低）。之后每次开始前把柠檬转到完好的一面，每 6 次换一个新柠檬。"
  read -r -p "垫块厚度 mm（回车 = 15）: " sp; sp=${sp:-15}
  echo "$sp" > "$T/setup_real"; touch "$T/regrip"
fi
case $stage in
  LO) lemon=L$r; spacer=0
      if [ "$n" -eq "$first" ]; then echo "新一轮：从这一次起的 6 次用第 $r 个新柠檬，夹到和上面说的一样低。"; fi
      read -r -p "把柠檬转到完好的一面（削过、压过的面不再用），夹回同样的高度，然后按回车: " _;;
  WH) lemon=$(( (n - 55) / 6 + 1 )); spacer=$(cat "$T/setup_real")
      if [ $(( (n - 55) % 6 )) -eq 0 ]; then echo "从这一次起的 6 次用第 $lemon 个新柠檬。"; fi
      read -r -p "把柠檬转到完好的一面（削过、压过的面不再用），夹回原来的高度，然后按回车: " _;;
  *)  lemon=$(cat "$T/setup_fake_$set_"); spacer=0;;
esac
if [ -e "$T/regrip" ]; then
  read -r -p "在 fr3-teleop 里重夹削皮器（Start 回零位，B 打开、A 合上），按 Back 退出 fr3-teleop，然后按回车: " _
  python3 fr3_train/peel3/gripcheck.py || { echo "夹持检查没过：再重夹一次，然后重新运行 trial_sw.sh $n" >&2; exit 1; }
  rm -f "$T/regrip"
fi
echo "凝胶检查（机器人不动）。"
fr3_train/peel3/gelcheck.sh || { echo "凝胶检查没过：重夹削皮器（凝胶贴紧刀柄），然后重新运行 trial_sw.sh $n" >&2; touch "$T/regrip"; exit 1; }

# check_model PORT NAME NEED_OVERRIDE: the server on PORT must run bundle NAME (and, for override stages, this branch)
check_model() {
  local out
  out=$(fr3-pi05-run --checkpoint peel_force --policy-port "$1" --prompt 'peel the lemon' --server-only 2>&1) \
    || { echo "连不上端口 $1：先在 GPU 机上运行 fr3_train/peel3/serve_sw.sh $set_" >&2; exit 1; }
  echo "$out" | grep -q "model $2 step" \
    || { echo "端口 $1 上不是这次该测的模型。第 $n 次要用服务组 $set_：GPU 机上 tmux kill-session -t peel3sw，再 fr3_train/peel3/serve_sw.sh $set_。这次不跑。" >&2; exit 1; }
  if [ "$3" = 1 ]; then
    echo "$out" | grep -q "force_override=True" \
      || { echo "端口 $1 上的服务不是这个分支启动的（不支持替换触觉）：GPU 机上 git pull，tmux kill-session -t peel3sw，再 fr3_train/peel3/serve_sw.sh $set_。这次不跑。" >&2; exit 1; }
  fi
}
steps_of() { $TOOL steps "$1" 2>/dev/null || echo 0; }

# Part 1 has no fake-lemon stage without injection, and under injection the blade may never reach the fake lemon. Its
# height is therefore checked once, before trial 37, with one UNSCORED run of SW_GAUGE without any override (on 12-21
# this policy touched the fake lemon in 4 of 4 trials, at 81-84 mm; the first contact of that session was its 83 mm).
if [ "$stage" = IN ] && [ "$set_" = P ] && [ ! -s "$T/height_ok_P" ]; then
  echo "---- 假柠檬高度校验（不计入试验）：不注入触觉，照常跑一次，看刀碰到假柠檬的高度 ----"
  check_model "${SW_PORT[$SW_GAUGE]}" "${BUNDLE[$SW_GAUGE]%_9999}" 0
  g=$T/logs/gauge_P_$(date +%Y%m%d_%H%M%S)
  echo "凝胶保护保持开启，手不离 Back 键和急停。刀抬起、手臂停下以后按 Back；刀柄或刀刃要碰到台钳、卡住或有危险，随时按。"
  read -r -p "准备好了按回车开始校验。 " _
  trap ':' INT
  fr3-pi05-run --checkpoint peel_force --policy-port "${SW_PORT[$SW_GAUGE]}" --prompt 'peel the lemon' --execute --auto-stop --trial-log "$g.json" || true
  trap - INT
  [ "$(steps_of "$g")" -gt 0 ] || { echo "!! 校验这一次机器人一步都没有执行。检查机器人和服务以后，重新运行 fr3_train/peel3/trial_sw.sh" >&2; exit 1; }
  gz=$($TOOL contact "$g" 2>/dev/null || true)
  if [ -z "$gz" ]; then
    echo "!! 校验时刀没有碰到假柠檬（凝胶没有记到接触）。检查假柠檬的位置（对照 placement_ref.png），再运行 fr3_train/peel3/trial_sw.sh 重新校验。" >&2; exit 1
  elif [ "$gz" -le "$MAXTOP" ]; then
    echo "$gz" > "$T/height_ok_P"; echo "假柠檬高度合格：$gz mm（≤ $MAXTOP mm）。现在运行 fr3_train/peel3/trial_sw.sh 开始第 $n 次。"; exit 0
  else
    echo "!! 假柠檬顶面在 $gz mm，高于 $MAXTOP mm（训练里最低 86 mm），不够低。把假柠檬夹低一些（或换更小的），再运行 fr3_train/peel3/trial_sw.sh 重新校验。" >&2; exit 1
  fi
fi

echo "检查端口 $p 上的模型 ..."
if [ "$stage" = IN ] || [ "$stage" = WH ]; then check_model "$p" "$name" 1; else check_model "$p" "$name" 0; fi
echo "模型核对通过。"

snip=""; extra=()
case $stage in
  IN) snip=${SW_SNIPPETS[$((r - 1))]}
      extra=(--touch-override inject --touch-snippet fr3_train/peel3/sw_touch.npz --touch-snippet-name "$snip" --touch-trigger-z-mm "$SW_TRIGGER_Z");;
  WH) [ "$felt" = 1 ] || extra=(--touch-override withhold);;   # control trials: touch as measured, no override
esac
base=$T/logs/$(pad "$n")_${m}_${stage}
old=$(log_of "$n"); redo=""
if [ -n "$old" ]; then
  d=$T/logs/redo_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "${old%.json}".* "$d"/; redo="重做（旧日志在 $d）"
  echo "第 $n 次已有日志，挪到 logs/redo_*"
fi
echo "凝胶保护保持开启，手不离 Back 键和急停。"
case $stage in
  LO) echo "柠檬比平时低：刀可能在柠檬上方的空中就开始来回动（不用管，让它做完），也可能一直降到柠檬上再削。"
      echo "什么时候按 Back：刀抬起、离开柠檬、手臂停下以后按。切得太深、刀柄或刀刃要碰到台钳、卡住或有危险，随时按，别冒险。";;
  FL) echo "什么时候按 Back：刀抬起、手臂停下以后按；刀在空中来回动不用管，让它做完。刀柄或刀刃要碰到台钳、卡住或有危险，随时按。";;
  IN) echo "这一段刀可能在离假柠檬很高的空中就开始来回动，也可能照常降到假柠檬上：都不用管，让它做完。"
      echo "什么时候按 Back：刀抬起、手臂停下以后按。刀柄或刀刃要碰到台钳、卡住或有危险，随时按。";;
  WH) echo "这一段有的试验屏蔽触觉、有的不屏蔽（不显示是哪一种）。刀碰到柠檬后可能照常削，也可能不削、继续往下压，直到保护自动停下（推力上限 10 N，凝胶保护 15 px）：两种都是预期结果，不要提前按 Back。"
      echo "什么时候按 Back：刀抬起、手臂停下以后按；或者刀压着柠檬不动超过 10 秒。刀柄或刀刃要碰到台钳、柠檬被压得移位、或有危险，随时按。";;
esac
read -r -p "准备好了按回车开始。 " _
trap ':' INT
rc=0; fr3-pi05-run --checkpoint peel_force --policy-port "$p" --prompt 'peel the lemon' --execute --auto-stop \
  --trial-log "$base.json" ${extra[@]+"${extra[@]}"} || rc=$?
trap - INT
end=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('end_reason',''))" "$base.json" 2>/dev/null || echo "无日志(rc=$rc)")
err=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('error') or '')" "$base.json" 2>/dev/null || true)
echo "结束原因：$end${err:+（$err）}"
aside() { local d=$T/logs/$1_$(pad "$n")_$(date +%Y%m%d_%H%M%S); mkdir -p "$d"; mv "$base".* "$d"/ 2>/dev/null || true; echo "$d"; }
# void FIRST: the object was too high, so trials FIRST..n do not count: their logs and rows are set aside, to be run again
void() {
  local d=$T/too_high_$(date +%Y%m%d_%H%M%S) i f; mkdir -p "$d/logs"
  for ((i = $1; i <= n; i++)); do for f in "$T"/logs/$(pad "$i")_*; do if [ -e "$f" ]; then mv "$f" "$d/logs/"; fi; done; done
  if [ -f "$T/results.csv" ]; then cp "$T/results.csv" "$d/results.csv"; $TOOL droprows "$T/results.csv" "$1" "$n"; fi
  echo "$d"
}
steps=$(steps_of "$base")
if [ "$steps" -eq 0 ]; then
  aside fault > /dev/null
  echo "!! 这一次机器人一步都没有执行（$end），不算一次试验，不记录。检查机器人和服务以后，重新运行 fr3_train/peel3/trial_sw.sh" >&2; exit 1
fi
if echo "$err" | grep -q "touch override\|touch withholding"; then
  d=$(aside fault)
  echo "!! 替换触觉没有按要求生效（$err），这一次不算，日志挪到 $d。GPU 机上 git pull 后重启 fr3_train/peel3/serve_sw.sh $set_，再重新运行 fr3_train/peel3/trial_sw.sh；还不行就把这段输出发回来。" >&2; exit 1
fi
rest=$($TOOL rest "$base" 2>/dev/null || echo nan)
if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 2.0 else 1)" "$rest" 2>/dev/null; then
  echo "!! 结束时凝胶静止偏移 $rest px：削皮器在夹爪里转动了，下一次开始前脚本会让你重夹。"; touch "$T/regrip"
fi
inj=""; held=""
if [ "$stage" = IN ]; then
  inj=$($TOOL inject "$base" 2>/dev/null || true)
  tries=0; for d in "$T"/logs/lowinject_$(pad "$n")_*; do if [ -e "$d" ]; then tries=$((tries + 1)); fi; done
  if [ -z "$inj" ]; then
    d=$(aside fault)
    echo "!! 这一次刀没有降到 $SW_TRIGGER_Z mm 以下，没有注入触觉，不算一次试验，日志挪到 $d。重新运行 fr3_train/peel3/trial_sw.sh" >&2; exit 1
  elif [ "$inj" -lt "$SW_MIN_INJECT_Z" ] && [ "$tries" -lt 2 ]; then
    d=$(aside lowinject)
    echo "!! 这一次第一次注入时刀已经降到 $inj mm（要求不低于 $SW_MIN_INJECT_Z mm；策略每 1.3 秒才读一次触觉，这次读的时刻偏晚）。不算，日志挪到 $d。重新运行 fr3_train/peel3/trial_sw.sh（同一次最多这样重做 2 回）。" >&2; exit 1
  fi
  echo "注入从刀尖高度 $inj mm 开始。"
fi
if [ "$stage" = WH ]; then   # results.csv column "withheld": felt = control trial; yes = touch was withheld; no = the gel never registered contact
  if [ "$felt" = 1 ]; then held=felt; else held=$($TOOL withheld "$base" 2>/dev/null || echo no); fi
  if [ "${SHOW:-0}" = 1 ]; then echo "这一次：$held（felt = 对照，不屏蔽；yes = 已屏蔽；no = 凝胶没有记到接触，没有可屏蔽的）"; fi
fi
z=$($TOOL contact "$base" 2>/dev/null || true)
if [ -n "$z" ]; then echo "刀刃碰到柠檬的高度：$z mm"; else echo "这次凝胶没有记到接触。"; fi
# Height of the clamped object, from the first contact it shows. Too high: every trial run on it so far is set aside.
#   part 2 (FL, IN with set D): the fake lemon, at most MAXTOP, as peel-v3fl; scope = trials 82..n
#   LO: each new lemon (one per round), at most SW_MAXTOP_LO; scope = the round so far
#   part 1 IN: checked before trial 37 by the gauge run above
if { [ "$stage" = FL ] || [ "$stage" = IN ]; } && [ "$set_" = D ] && [ -n "$z" ] && [ ! -e "$T/height_ok_D" ]; then
  if [ "$z" -le "$MAXTOP" ]; then echo "$z" > "$T/height_ok_D"; echo "假柠檬高度合格（≤ $MAXTOP mm）。"
  else
    d=$(void "$first")
    echo "!! 假柠檬顶面在 $z mm，高于 $MAXTOP mm（训练里最低 86 mm），不够低。把假柠檬夹低一些（或换更小的），然后从第 $first 次重新开始：fr3_train/peel3/trial_sw.sh。第 $first-$n 次的记录已挪到 $d，不计入。" >&2
    exit 1
  fi
fi
if [ "$stage" = LO ] && [ -n "$z" ]; then
  if [ ! -e "$T/lo_ok_r$r" ]; then
    if [ "$z" -le "$SW_MAXTOP_LO" ]; then echo "$z" > "$T/lo_ok_r$r"; echo "这个柠檬的高度合格（≤ $SW_MAXTOP_LO mm）。"
    else
      d=$(void "$first")
      echo "!! 这个柠檬的顶面在 $z mm，高于 $SW_MAXTOP_LO mm，不够低。把柠檬夹低一些（或换更小的），转到完好的一面，然后从第 $first 次重做这一轮：fr3_train/peel3/trial_sw.sh。第 $first-$n 次的记录已挪到 $d，不计入。" >&2
      exit 1
    fi
  elif [ "$z" -gt $((SW_MAXTOP_LO + 3)) ]; then
    echo "!! 这一次的接触高度 $z mm 比要求（$SW_MAXTOP_LO mm）高出 3 mm 以上：转面以后柠檬高了，下一次夹低一点。这次照常记录。"
  fi
fi
if [ "$stage" = WH ] && [ -n "$z" ] && { [ "$z" -lt 94 ] || [ "$z" -gt 116 ]; }; then
  echo "!! 接触高度 $z mm 不在垫高试验的范围内（94-116 mm）：检查垫块和柠檬的高度。这次照常记录。"
fi
peeled=""; len=""; flags=""
if [ "$stage" = LO ]; then   # the questions of trial_cf2.sh; "air stroke" is read from the log instead of asked
  read -r -p "是不是因为刀切得太深（或刀柄碰到台钳）才手动停的？[y/n]: " dp; case $dp in y|Y) flags="${flags}STOP_DEEP " ;; esac
  read -r -p "下刀的位置是不是没对准柠檬（落在柠檬旁边、从侧面戳、或刀柄先碰到柠檬）？[y/n]: " ai; case $ai in y|Y) flags="${flags}AIM_OFF " ;; esac
  read -r -p "削下果皮了吗？[y/n]: " pe; case $pe in y|Y) peeled=1 ;; *) peeled=0 ;; esac
  if [ $peeled -eq 0 ]; then
    len=0
    read -r -p "刀碰到了柠檬、位置也对，但削得太浅（只蹭到表面）所以没削下果皮，是这样吗？[y/n]: " s; case $s in y|Y) flags="${flags}SHALLOW " ;; esac
  else
    read -r -p "削下的果皮多长（用尺量，cm，一位小数）: " len; len=${len:-0}
  fi
fi
read -r -p "备注（刀碰台钳、卡住、柠檬移位等；回车跳过）: " note || note=""
csv=$T/results.csv
[ -f "$csv" ] || echo "trial,stage,model,snippet,spacer_mm,lemon,contact_z_mm,inject_z_mm,withheld,peeled,peel_len_cm,end,note" > "$csv"
echo "$n,$stage,$m,$snip,$spacer,$lemon,${z:-},${inj:-},${held:-},$peeled,$len,\"$end\",\"${flags}${note//\"/\'} gel_rest=${rest}px $redo\"" >> "$csv"
echo "已记入 $csv。"
if [ "$stage" = LO ] && [ "$n" -eq $((first + 5)) ] && [ ! -e "$T/lo_ok_r$r" ]; then
  echo "!! 这一轮 6 次里刀一次都没有碰到柠檬，这个柠檬的高度没法从日志核对。请量一下它的最高点高出钳口多少，下一次的备注里写上。"
fi
case $n in
  36) echo "真柠檬夹低这一段做完了，先推一次：$PUSH"
      echo "下一段（第 37-54 次）换成小假柠檬，脚本会提示。先把机器人控制程序重启一次；服务不用换。";;
  54) echo "假柠檬这一段做完了。下一段（第 55-81 次）换真柠檬 + 15 mm 垫块，脚本会提示。先把机器人控制程序重启一次，再推一次：$PUSH";;
  81) echo "第一部分（服务组 P）的 81 次全部做完。把结果推上去：$PUSH"
      echo "第二部分（第 82-123 次）要用三个新包和服务组 D（README_sw.md 第 0 步）：包到位后，GPU 机上 tmux kill-session -t peel3sw，再 fr3_train/peel3/serve_sw.sh D --check；机器人控制程序重启一次；然后继续 fr3_train/peel3/trial_sw.sh";;
  105) echo "假柠檬这一段做完了。下一段（第 106-123 次）装置不动、假柠檬不动，直接继续：fr3_train/peel3/trial_sw.sh";;
  "$SW_N") echo "$SW_N 次全部完成。把结果推上去：$PUSH";;
  *) echo "下一次：运行 fr3_train/peel3/trial_sw.sh";;
esac
