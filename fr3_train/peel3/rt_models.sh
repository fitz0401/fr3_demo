# peel-v3 re-timed round (2026-12-07): the policies and the fixed trial order, sourced by serve_rt.sh and trial_rt.sh.
# Three blocks of 15 raised-lemon trials; within a block the three policies run interleaved, five trials each.
# 2026-12-13: block 4 (trials 46-60) = A against re-timed touch v2 (P2, Q2: only samples carried across contact are re-timed).
declare -A BUNDLE=(
  [A]=pi05_peel3_a_s0_9999  [P]=pi05_peel3_ar_s0_9999 [Q]=pi05_peel3_ar_s1_9999
  [B]=pi05_peel3_b_s0_9999  [D]=pi05_peel3_b_s1_9999  [R]=pi05_peel3_br_s1_9999
  [S]=pi05_peel3_br_s0_9999 [T]=pi05_peel3_bt_s0_9999
  [P2]=pi05_peel3_ar2_s0_9999 [Q2]=pi05_peel3_ar2_s1_9999)
declare -A DESC=(
  [A]="A 常规训练（种子 42）" [P]="P 常规训练 + 重定时（种子 42）" [Q]="Q 常规训练 + 重定时（种子 43）"
  [B]="B 丢弃训练（种子 42）" [D]="D 丢弃训练（种子 43）" [R]="R 丢弃训练 + 重定时（种子 43）"
  [S]="S 丢弃训练 + 重定时（种子 42）" [T]="T 丢弃训练、触觉从不丢（种子 42）"
  [P2]="P2 常规训练 + 重定时新版（种子 42）" [Q2]="Q2 常规训练 + 重定时新版（种子 43）")
BLOCKS=("" "A P Q" "B D R" "A S T" "A P2 Q2")   # block 1 / 2 / 3 / 4: the server on port 8005 / 8006 / 8007 is the 1st / 2nd / 3rd letter
PORTS=(8005 8006 8007)
# Trials 1-15 = block 1, 16-30 = block 2, 31-45 = block 3, 46-60 = block 4. Order inside a block, by position in BLOCKS:
# 1 2 3 | 3 2 1 | 1 2 3 | 3 2 1 | 1 2 3   (| = turn the lemon or take a new one), as trials 7-21 of the first round.
POS=(1 2 3 3 2 1 1 2 3 3 2 1 1 2 3)
block_of() { echo $(( ($1 - 1) / 15 + 1 )); }
letter_of() { local b; b=$(block_of "$1"); set -- ${BLOCKS[$b]} ${POS[$(( ($1 - 1) % 15 ))]}; local k=${!#}; echo "${!k}"; }
port_of() { echo "${PORTS[$(( ${POS[$(( ($1 - 1) % 15 ))]} - 1 ))]}"; }
