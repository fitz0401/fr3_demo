#!/usr/bin/env bash
# peel-v3 re-timed round, GPU machine (2026-12-07): start the three policy servers of one block in tmux session "peel3rt".
#   fr3_train/peel3/serve_rt.sh 1            block 1 (A P Q) on ports 8005 / 8006 / 8007
#   fr3_train/peel3/serve_rt.sh 4            block 4 (A P2 Q2), added 2026-12-13
#   fr3_train/peel3/serve_rt.sh 1 --check    first self-test + golden check of the block's three bundles (~3 min), then start
# To change block: tmux kill-session -t peel3rt, then serve_rt.sh <next block>. The robot PC checks the model name on
# every trial, so a block that is not being served cannot be run by mistake.
# Env: MODELS (default /mnt/data/yurui/models/peel3), OPENPI_DIR (default $HOME/openpi_wine, OpenPI 15a9616 + deploy.patch),
#      GPUS (e.g. "0 0 1"; default: all three on the GPU with most free memory if >= 40 GB free, else the top three).
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd)
source "$FR3/fr3_train/peel3/rt_models.sh"
b=${1:-}
[[ "$b" =~ ^[1234]$ ]] || { echo "用法：fr3_train/peel3/serve_rt.sh <块 1|2|3|4> [--check]" >&2; exit 2; }
MODELS=${MODELS:-/mnt/data/yurui/models/peel3}
OPENPI_DIR=${OPENPI_DIR:-$HOME/openpi_wine}
LOG=${LOG:-$HOME/peel3rt_server_logs}
read -r -a L <<< "${BLOCKS[$b]}"
for m in "${L[@]}"; do
  [ -f "$MODELS/${BUNDLE[$m]}/BUNDLE.json" ] && [ -d "$MODELS/${BUNDLE[$m]}/params/" ] \
    || { echo "缺少 $MODELS/${BUNDLE[$m]}（或其中的 params）。先把这个包从 JUPITER 拉下来（见 README_rt.md 第 0 步）。" >&2; exit 2; }
done
grep -q "absent_cameras" "$FR3/fr3_train/serve_peel.py" \
  || { echo "这份 fr3_demo 不是 deploy/peel-v3：git checkout deploy/peel-v3 && git pull" >&2; exit 2; }
for s in peel3 peel3rt; do
  tmux has-session -t $s 2>/dev/null && { echo "tmux 会话 $s 还在运行（占着端口）。先 tmux kill-session -t $s，再运行本脚本。" >&2; exit 1; }
done
mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr)

if [ "${2:-}" = "--check" ]; then
  g=${FREE[0]%%,*}
  for m in "${L[@]}"; do
    echo "== 自检 $m (${BUNDLE[$m]}) GPU $g"
    out=$(cd "$OPENPI_DIR" && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$FR3 .venv/bin/python "$FR3/fr3_train/serve_peel.py" \
          --checkpoint-dir "$MODELS/${BUNDLE[$m]}" --self-test --golden "$MODELS/${BUNDLE[$m]}/golden.npz" 2>&1) \
      || { echo "$out" | tail -25; echo "自检失败：$m" >&2; exit 1; }
    echo "$out" | grep -E "declared absent:|self-test OK|golden check"
  done
fi

if [ -z "${GPUS:-}" ]; then
  best=${FREE[0]%%,*}; bestfree=${FREE[0]##*,}; bestfree=${bestfree// /}
  if [ "$bestfree" -ge 40000 ]; then GPUS="$best $best $best"
  else GPUS="${FREE[0]%%,*} ${FREE[1 % ${#FREE[@]}]%%,*} ${FREE[2 % ${#FREE[@]}]%%,*}"; fi
fi
read -r -a G <<< "$GPUS"
mkdir -p "$LOG"
for i in 0 1 2; do
  m=${L[$i]}; port=${PORTS[$i]}
  : > "$LOG/$m.log"
  cmd="CUDA_VISIBLE_DEVICES=${G[$i]} PORT=$port OPENPI_DIR=$OPENPI_DIR $FR3/fr3_pi05/remote/start_checkpoint.sh peel_force $MODELS/${BUNDLE[$m]} 2>&1 | tee $LOG/$m.log"
  if [ $i -eq 0 ]; then tmux new-session -d -s peel3rt -n $m; else tmux new-window -t peel3rt -n $m; fi
  tmux send-keys -t peel3rt:$m "$cmd" Enter
  echo "启动 $m：${BUNDLE[$m]}，端口 $port，GPU ${G[$i]}"
done
echo "等服务就绪（每个约 1-3 分钟）..."
for m in "${L[@]}"; do
  for k in $(seq 1 120); do
    grep -q "listening on" "$LOG/$m.log" && break
    if grep -q "Traceback" "$LOG/$m.log"; then tail -20 "$LOG/$m.log"; echo "$m 启动失败，见 $LOG/$m.log" >&2; exit 1; fi
    sleep 5
  done
  grep -q "listening on" "$LOG/$m.log" || { echo "$m 10 分钟内没有就绪，见 $LOG/$m.log" >&2; exit 1; }
  echo "$m 就绪"
done
echo "块 $b 的服务都在线（${BLOCKS[$b]}）（tmux attach -t peel3rt 可查看；Ctrl-b d 退出查看）。机器人电脑上运行 fr3_train/peel3/trial_rt.sh。"
