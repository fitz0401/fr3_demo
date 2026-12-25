#!/usr/bin/env bash
# peel-v3 switch session peel-v3sw, robot PC (2026-12-25): bench check of touch injection and touch withholding.
# THE ROBOT DOES NOT MOVE: step 1 is a --check run (one inference), step 2 an inference-only rollout (no --execute,
# --no-home), so no action reaches the arm. Run it once before trial 37 (the first injection trial), with the six
# servers up; about 1 minute. It exercises, on the real machines, the path that trial_sw.sh uses in stages IN and WH:
#   robot PC builds the observation with the touch to feed -> server replaces its force inputs -> server echoes what it
#   fed and what it measured -> robot PC compares the echo with what it sent.
#   fr3_train/peel3/swcheck.sh           (uses the server on port 8005; ONE_PORT=8007 picks another)
# A failure here does not concern stage LO (trials 1-36 use no override): send the output back and carry on with LO.
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd); cd "$FR3"
T=trials/peel_v3sw; mkdir -p "$T/check"
port=${ONE_PORT:-8005}; ts=$(date +%Y%m%d_%H%M%S)
RUN=(fr3-pi05-run --checkpoint peel_force --policy-port "$port" --prompt 'peel the lemon')
out=$("${RUN[@]}" --server-only 2>&1) || { echo "连不上端口 $port：先在 GPU 机上运行 fr3_train/peel3/serve_sw.sh P" >&2; exit 1; }
echo "$out" | grep -q "force_override=True" \
  || { echo "端口 $port 上的服务不是这个分支启动的（不支持替换触觉）：GPU 机上 git pull，tmux kill-session -t peel3sw，再 fr3_train/peel3/serve_sw.sh P" >&2; exit 1; }

echo "==== 1/2 注入（机器人不动，约 15 秒）===="
echo "刀悬空、不碰任何东西。按回车后别碰刀，等它打印 'CHECK PASSED'。"
read -r -p "准备好了按回车: " _
log=$T/check/inject_$ts.json
"${RUN[@]}" --check --trial-log "$log" --touch-override inject --touch-snippet fr3_train/peel3/sw_touch.npz \
  --touch-snippet-name ep099 --touch-trigger-z-mm 2000 \
  || { echo "!! 注入自检没有跑完，见上面的报错。把这段输出发回来。" >&2; exit 1; }
python3 - "$log" <<'PY' || { echo "!! 注入自检没通过。把这段输出发回来。" >&2; exit 1; }
import json, math, sys
d = json.load(open(sys.argv[1])); ev = d["events"]
fed = [e for e in ev if e["event"] == "touch_fed"]; trig = [e for e in ev if e["event"] == "touch_trigger"]
force = [e for e in ev if e["event"] == "force"]
if d.get("error"): print("运行报错：", d["error"]); sys.exit(1)
if not trig or not fed or fed[0].get("source") != "snippet": print("没有注入：日志里没有 touch_trigger / 来源不是录音"); sys.exit(1)
m = math.hypot(*fed[0]["measured"][:2]); f = math.hypot(*fed[0]["fed"][:2])
print(f"实测凝胶偏移 {m:.2f} px（刀悬空），喂给策略的 {f:.2f} px（录下来的接触）")
if not (m < 0.2 and f > 0.5): print("数值不对：实测应低于 0.2 px，喂入应高于 0.5 px（刀是不是碰着东西了？）"); sys.exit(1)
if not force or "measured_wrench_mean" not in force[-1]: print("服务端没有回传『力已替换』"); sys.exit(1)
print("注入通过：策略读到的触觉和力都换成了录音，服务端回传一致。")
PY

echo "==== 2/2 屏蔽（机器人不动，约 30 秒）===="
echo "刀悬空。按回车后先别碰刀；等屏幕出现一行『>>> 现在用手指把刀刃往上顶住 <<<』，再用手指把刀刃往上顶住"
echo "（和凝胶检查一样的力），一直顶到程序自己结束（约 10 秒）。"
read -r -p "准备好了按回车: " _
log=$T/check/withhold_$ts.json
rc=0
PYTHONUNBUFFERED=1 "${RUN[@]}" --no-home --auto-stop --stall-s 16 --max-duration-s 40 --trial-log "$log" --touch-override withhold 2>&1 \
  | while IFS= read -r line; do
      echo "$line"
      case "$line" in *"Inference-only rollout"*)
        ( sleep 5; echo; echo ">>> 现在用手指把刀刃往上顶住，顶到程序结束 <<<"; echo ) & echo $! > "$T/check/.cue_pid" ;;
      esac
    done || rc=$?
if [ -e "$T/check/.cue_pid" ]; then kill "$(cat "$T/check/.cue_pid")" 2>/dev/null || true; rm -f "$T/check/.cue_pid"; fi   # run ended before the cue
python3 - "$log" <<'PY' || { echo "!! 屏蔽自检没通过（如果是顶得太早或没顶到，重新运行 fr3_train/peel3/swcheck.sh；否则把这段输出发回来）。" >&2; exit 1; }
import json, math, sys
try: d = json.load(open(sys.argv[1]))
except Exception as e: print("没有日志：", e); sys.exit(1)
ev = d["events"]; fed = [e for e in ev if e["event"] == "touch_fed"]; latch = [e for e in ev if e["event"] == "touch_latch"]
held = [e for e in fed if e.get("source") == "held"]
if d.get("error"): print("运行报错：", d["error"]); sys.exit(1)
if not latch: print(f"凝胶没有记到接触（{len(fed)} 次读取都在 0.2 px 以下）：手指顶得不够，或顶的时间不对"); sys.exit(1)
if not held: print("凝胶记到了接触，但之后没有再读触觉：顶得太晚，重做一次"); sys.exit(1)
m = max(math.hypot(*e["measured"][:2]) for e in held); f = max(math.hypot(*e["fed"][:2]) for e in held)
print(f"顶住以后：实测凝胶偏移最大 {m:.2f} px，喂给策略的最大 {f:.2f} px（{len(held)} 次读取）")
if f > 0.2: print("数值不对：喂给策略的应该一直低于 0.2 px"); sys.exit(1)
print("屏蔽通过：凝胶记到接触以后，策略读到的仍是接触前的触觉，服务端回传一致。")
PY
echo "两项都通过。日志在 $T/check/。"
