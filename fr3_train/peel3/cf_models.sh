# peel-v3 confirmatory round (2026-12-13, changed 2026-12-14): the policies and the fixed trial order, sourced by serve_cf.sh and
# trial_cf.sh. Question: does re-timed touch v2 (P2, Q2) raise the share of raised-lemon trials that peel, against the plain
# policy A? 80 trials = 20 rounds of four; every round runs A twice, P2 once and Q2 once (A 40, P2 20, Q2 20 trials).
# 2026-12-14: the round uses the existing checkpoints only; the slot first planned for C (plain, seed 43) is run by A.
source "$(dirname "${BASH_SOURCE[0]}")/rt_models.sh"
CF_LETTERS=(A P2 Q2)
declare -A CF_PORT=([A]=8005 [P2]=8006 [Q2]=8007)   # one fixed port per policy, as in block 4
CF_N=80      # 20 rounds of four
CF_LOOK=40   # after round 10 the script compares the peeled counts once (see trial_cf.sh)
# Order: five Williams squares over four slots (4 x 4 Latin squares in which every slot follows every other slot once),
# slots and row order drawn once with random.Random(20261213); two of the four slots are A. Over the 20 rounds A runs 10
# times in each of the four positions, P2 and Q2 5 times each; over rounds 1-10 the mean position of A and of P2 + Q2 is 2.5.
CF_ORDER=(
  "A Q2 P2 A" "Q2 A A P2" "A P2 Q2 A" "P2 A A Q2"
  "Q2 A A P2" "P2 A A Q2" "A P2 Q2 A" "A Q2 P2 A"
  "P2 Q2 A A" "A A Q2 P2" "Q2 A P2 A" "A P2 A Q2"
  "A Q2 A P2" "A A P2 Q2" "P2 A Q2 A" "Q2 P2 A A"
  "A A Q2 P2" "A P2 A Q2" "Q2 A P2 A" "P2 Q2 A A")
cf_round_of() { echo $(( ($1 - 1) / 4 + 1 )); }
cf_letter_of() { local r=$(( ($1 - 1) / 4 )) k=$(( ($1 - 1) % 4 )); set -- ${CF_ORDER[$r]}; shift $k; echo "$1"; }
