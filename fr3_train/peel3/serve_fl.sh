#!/usr/bin/env bash
# peel-v3 fake-lemon switch test peel-v3fl, GPU machine (2026-12-15): start the six policy servers in tmux session "peel3fl".
# Derived from serve_cf.sh: six policies instead of three, checksums from cf_sha256.txt + fl_sha256.txt, GPUs by free memory.
#   fr3_train/peel3/serve_fl.sh            A / P2 / Q2 / C / E / E2 on ports 8005 / 8006 / 8007 / 8008 / 8009 / 8010
#   fr3_train/peel3/serve_fl.sh --check    first checksum + self-test + golden check of the six bundles (~10 min), then start
# The robot PC checks the model name on every trial, so a wrong server cannot be run by mistake.
# Env: MODELS (default /mnt/data/yurui/models/peel3), OPENPI_DIR (default $HOME/openpi_wine, OpenPI 15a9616 + deploy.patch),
#      GPUS (six GPU numbers, e.g. "1 1 1 1 1 1"; default: each GPU takes as many servers as it has MB_PER free, the GPU
#      with most free memory first; serve_cf.sh put three servers on one GPU with >= 40 GB free).
set -euo pipefail
FR3=$(cd "$(dirname "$0")/../.." && pwd)
source "$FR3/fr3_train/peel3/fl_models.sh"
[ $# -eq 0 ] || [ "${1:-}" = "--check" ] || { echo "用法：fr3_train/peel3/serve_fl.sh [--check]" >&2; exit 2; }
MODELS=${MODELS:-/mnt/data/yurui/models/peel3}
OPENPI_DIR=${OPENPI_DIR:-$HOME/openpi_wine}
LOG=${LOG:-$HOME/peel3fl_server_logs}
# 2026-12-21: GPU memory per server, measured (one A bundle, warm-up + 10 inferences): default BFC allocator 8.8 GB
# (6.7 GB in use, pool grown by doubling to 8 GiB), platform allocator 7.2 GB. Six servers fit one 48 GB card
# (RTX A6000, 48.7 GB free) only with the platform allocator; on the robot it cost 4 ms per inference (148 vs 144 ms).
XLA_ALLOC=${XLA_ALLOC:-platform}
MB_PER=${MB_PER:-$([ "$XLA_ALLOC" = platform ] && echo 7500 || echo 9000)}
L=("${FL_LETTERS[@]}")
for m in "${L[@]}"; do
  [ -f "$MODELS/${BUNDLE[$m]}/BUNDLE.json" ] && [ -d "$MODELS/${BUNDLE[$m]}/params/" ] \
    || { echo "缺少 $MODELS/${BUNDLE[$m]}（或其中的 params）。先把这个包拉下来（见 README_fl.md 第 0 步）。" >&2; exit 2; }
done
grep -q "absent_cameras" "$FR3/fr3_train/serve_peel.py" \
  || { echo "这份 fr3_demo 不是 deploy/peel-v3：git checkout deploy/peel-v3 && git pull" >&2; exit 2; }
for s in peel3 peel3rt peel3cf peel3fl; do
  tmux has-session -t $s 2>/dev/null && { echo "tmux 会话 $s 还在运行（占着端口）。先 tmux kill-session -t $s，再运行本脚本。" >&2; exit 1; }
done
mapfile -t FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr)

if [ "${1:-}" = "--check" ]; then
  # 1. The bundle's bytes equal those on JUPITER, where its golden check reproduces the training pipeline exactly.
  for m in "${L[@]}"; do
    b=${BUNDLE[$m]}; want=$(cat "$FR3/fr3_train/peel3/cf_sha256.txt" "$FR3/fr3_train/peel3/fl_sha256.txt" | awk -v b="$b" '$1 == b {print $2}')
    [ -n "$want" ] || { echo "cf_sha256.txt / fl_sha256.txt 里没有 $b 的校验值：先 git pull。" >&2; exit 1; }
    got=$(cd "$MODELS/$b" && find params assets force_model.json BUNDLE.json golden.npz -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "校验值不一致：$b 和 JUPITER 上的不是同一份文件。重新同步这个包（README_fl.md 第 0 步），再运行本脚本。" >&2; exit 1; }
    echo "== 校验值一致 $m ($b)"
  done
  # 2. Self-test and golden check through the deployment loader. The golden check compares actions with the training
  # pipeline at an absolute tolerance of 2e-2. On this GPU the difference is not zero (12-13: A 7.5e-3, P2 5.4e-3, Q2 2.4e-2
  # on one approach frame whose largest action is 0.35, 8 other frames <= 5e-3), while a wrong loader gives a difference
  # near the size of the actions. So: a bundle above 2e-2 is accepted as numerical difference only if its checksum matched
  # (step 1), its force inputs agree, its difference stays within 5e-2, and at least one other bundle passes at 2e-2
  # through the same loader. 5e-2 is a judgement number: twice the largest value seen here, a seventh of the approach action.
  g=${FREE[0]%%,*}; npass=0; soft=()
  for m in "${L[@]}"; do
    echo "== 自检 $m (${BUNDLE[$m]}) GPU $g"
    rc=0; out=$(cd "$OPENPI_DIR" && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$FR3 .venv/bin/python "$FR3/fr3_train/serve_peel.py" \
          --checkpoint-dir "$MODELS/${BUNDLE[$m]}" --self-test --golden "$MODELS/${BUNDLE[$m]}/golden.npz" 2>&1) || rc=$?
    echo "$out" | grep -E "declared absent:|self-test OK|golden check" || true
    echo "$out" | grep -q "self-test OK" || { echo "$out" | tail -25; echo "自检失败：$m" >&2; exit 1; }
    if echo "$out" | grep -q "golden check PASS"; then npass=$((npass + 1)); continue; fi
    line=$(echo "$out" | grep "golden check FAIL: actions" | tail -1)
    ok=$(python3 - "$line" <<'PY'
import re, sys
m = re.search(r"actions ([0-9.e+-]+) \(tolerance [0-9.e+-]+\), force inputs ([0-9.e+-]+)", sys.argv[1])
print("soft" if m and float(m.group(1)) <= 5e-2 and float(m.group(2)) <= 1e-3 else "hard")
PY
)
    [ "$ok" = soft ] || { echo "$out" | tail -25; echo "自检失败：$m（golden check，rc=$rc）" >&2; exit 1; }
    soft+=("$m")
  done
  if [ ${#soft[@]} -gt 0 ]; then
    [ $npass -ge 1 ] || { echo "所有包的 golden check 都超过 2e-2：这不是个别帧的数值差异，先别开始试验，把上面的输出发回来。" >&2; exit 1; }
    echo "== ${soft[*]} 的 golden check 超过 2e-2 但在 5e-2 以内，文件校验值一致，同一加载程序下另有 $npass 个包通过：按数值差异处理，继续。"
  fi
fi

if [ -z "${GPUS:-}" ]; then
  GPUS=""
  for row in "${FREE[@]}"; do
    idx=${row%%,*}; fr=${row##*,}; fr=${fr// /}
    for _ in $(seq 1 $(( fr / MB_PER ))); do GPUS="$GPUS $idx"; done
  done
fi
read -r -a G <<< "$GPUS"
[ ${#G[@]} -ge ${#L[@]} ] || { echo "GPU 显存不够放 ${#L[@]} 个服务（每个约 $((MB_PER / 1000)) GB，现在只放得下 ${#G[@]} 个）。关掉别的 GPU 程序，或用 GPUS=\"1 1 1 1 1 1\" 指定。" >&2; exit 2; }
mkdir -p "$LOG"
for i in "${!L[@]}"; do
  m=${L[$i]}; port=${FL_PORT[$m]}
  : > "$LOG/$m.log"
  cmd="XLA_PYTHON_CLIENT_ALLOCATOR=$XLA_ALLOC CUDA_VISIBLE_DEVICES=${G[$i]} PORT=$port OPENPI_DIR=$OPENPI_DIR $FR3/fr3_pi05/remote/start_checkpoint.sh peel_force $MODELS/${BUNDLE[$m]} 2>&1 | tee $LOG/$m.log"
  if [ $i -eq 0 ]; then tmux new-session -d -s peel3fl -n $m; else tmux new-window -t peel3fl -n $m; fi
  tmux send-keys -t peel3fl:$m "$cmd" Enter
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
echo "${#L[@]} 个服务都在线（${L[*]}）（tmux attach -t peel3fl 可查看；Ctrl-b d 退出查看）。机器人电脑上运行 fr3_train/peel3/trial_fl.sh。"
