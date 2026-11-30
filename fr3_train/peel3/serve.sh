#!/usr/bin/env bash
# peel-v3 GPU machine (2026-11-30): start the three policy servers A 8005 / B 8006 / W 8007 in tmux session "peel3".
#   fr3_train/peel3/serve.sh            start the servers
#   fr3_train/peel3/serve.sh --check    first self-test + golden check of the three bundles (~5 min), then start
# Env: MODELS (default /mnt/data/yurui/models/peel3), OPENPI_DIR (default $HOME/openpi_wine, OpenPI 15a9616 + deploy.patch),
#      GPUS (e.g. "0 0 1"; default: all three on the GPU with most free memory if >= 40 GB free, else the top three),
#      ONLY (e.g. ONLY=B: start just that server, on its own port, when memory allows only one at a time).
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd)
MODELS=${MODELS:-/mnt/data/yurui/models/peel3}
OPENPI_DIR=${OPENPI_DIR:-$HOME/openpi_wine}
LOG=${LOG:-$HOME/peel3_server_logs}
START=${ONLY:-A B W}
declare -A BUNDLE=([A]=pi05_peel3_a_s0_9999 [B]=pi05_peel3_b_s0_9999 [W]=pi05_peel3_b_nowrist_s0_9999)
declare -A PORT=([A]=8005 [B]=8006 [W]=8007)
for m in A B W; do
  [ -f "$MODELS/${BUNDLE[$m]}/BUNDLE.json" ] && [ -d "$MODELS/${BUNDLE[$m]}/params/" ] \
    || { echo "缺少 $MODELS/${BUNDLE[$m]}（或其中的 params）。三个包必须在同一个文件夹里。" >&2; exit 2; }
done
grep -q "absent_cameras" "$FR3/fr3_train/serve_peel.py" \
  || { echo "这份 fr3_demo 不是 deploy/peel-v3（serve_peel.py 不支持 absent_cameras）：git checkout deploy/peel-v3" >&2; exit 2; }
mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr)

if [ "${1:-}" = "--check" ]; then
  g=${FREE[0]%%,*}
  for m in A B W; do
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
tmux has-session -t peel3 2>/dev/null && { echo "tmux 会话 peel3 已在运行。要重启：tmux kill-session -t peel3，再运行本脚本。" >&2; exit 1; }
mkdir -p "$LOG"
i=0
for m in $START; do
  : > "$LOG/$m.log"
  cmd="CUDA_VISIBLE_DEVICES=${G[$i]} PORT=${PORT[$m]} OPENPI_DIR=$OPENPI_DIR $FR3/fr3_pi05/remote/start_checkpoint.sh peel_force $MODELS/${BUNDLE[$m]} 2>&1 | tee $LOG/$m.log"
  if [ $i -eq 0 ]; then tmux new-session -d -s peel3 -n $m; else tmux new-window -t peel3 -n $m; fi
  tmux send-keys -t peel3:$m "$cmd" Enter
  echo "启动 $m：${BUNDLE[$m]}，端口 ${PORT[$m]}，GPU ${G[$i]}"
  i=$((i + 1))
done
echo "等服务就绪（每个约 1-3 分钟）..."
for m in $START; do
  for k in $(seq 1 120); do
    grep -q "listening on" "$LOG/$m.log" && break
    if grep -q "Traceback" "$LOG/$m.log"; then tail -20 "$LOG/$m.log"; echo "$m 启动失败，见 $LOG/$m.log" >&2; exit 1; fi
    sleep 5
  done
  grep -q "listening on" "$LOG/$m.log" || { echo "$m 10 分钟内没有就绪，见 $LOG/$m.log" >&2; exit 1; }
  echo "$m 就绪：$(grep -m1 "cameras declared absent" "$LOG/$m.log" | sed 's/.*cameras declared/cameras declared/')"
done
echo "服务都在线（$START）（tmux attach -t peel3 可查看；Ctrl-b d 退出查看）。机器人电脑上运行 fr3_train/peel3/trial.sh。"
