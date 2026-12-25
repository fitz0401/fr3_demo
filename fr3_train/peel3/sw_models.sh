# peel-v3 switch session peel-v3sw (2026-12-25): the policies, the server sets and the fixed trial order, sourced by
# serve_sw.sh and trial_sw.sh. Three experiments in one session of 78 trials (README_sw.md):
#   FL  fake lemon, as peel-v3fl, for the three dropout recipes                       trials  1-24  server set D
#   IN  touch injection: blade in the air, the policy is fed a recorded contact touch  trials 25-42  server set D
#                                                                                      trials 43-60  server set P
#   WH  touch withholding: blade on a raised real lemon, the policy is fed free air    trials 61-78  server set P
# Server set D = the dropout recipes (B D S2 R2 T U); set P = plain and re-timed (A C E P2 Q2 E2, the six of peel-v3fl).
# Six servers run at a time (one 48 GB GPU); the servers are switched once, before trial 43.
source "$(dirname "${BASH_SOURCE[0]}")/rt_models.sh"
BUNDLE[C]=pi05_peel3_a_s1_9999;    DESC[C]="C 常规训练（种子 43）"
BUNDLE[E]=pi05_peel3_a_s2_9999;    DESC[E]="E 常规训练（种子 44）"
BUNDLE[E2]=pi05_peel3_ar2_s2_9999; DESC[E2]="E2 常规训练 + 重定时新版（种子 44）"
BUNDLE[S2]=pi05_peel3_br2_s0_9999; DESC[S2]="S2 丢弃训练 + 重定时新版（种子 42）"
BUNDLE[R2]=pi05_peel3_br2_s1_9999; DESC[R2]="R2 丢弃训练 + 重定时新版（种子 43）"
BUNDLE[U]=pi05_peel3_bt_s1_9999;   DESC[U]="U 丢弃训练、触觉从不丢（种子 43）"
SW_SET_D=(B D S2 R2 T U)
SW_SET_P=(A P2 Q2 C E E2)
declare -A SW_PORT=([B]=8005 [D]=8006 [S2]=8007 [R2]=8008 [T]=8009 [U]=8010
                    [A]=8005 [P2]=8006 [Q2]=8007 [C]=8008 [E]=8009 [E2]=8010)   # set P keeps the ports of peel-v3fl
# Order: fr3_train/peel3/sw_order.py (random.Random(20261225); neighbours never of the same recipe, no policy twice in the
# same position of a stage). One string = one round = each of the six policies once.
SW_ORDER_FL=("U D T S2 B R2" "D R2 B T S2 U" "B T R2 D U S2" "T S2 U B R2 D")
SW_ORDER_IN1=("T S2 D U R2 B" "U D R2 B S2 T" "B R2 T S2 D U")
SW_ORDER_IN2=("Q2 E E2 A P2 C" "P2 C Q2 E E2 A" "E2 A P2 C Q2 E")
SW_ORDER_WH=("E2 A Q2 C P2 E" "Q2 E P2 A E2 C" "P2 C E2 E Q2 A")
SW_N=78
# Recorded contact touch for IN (sw_touch.npz, make_sw_touch.py): round 1 / 2 / 3 of each IN stage uses snippet 1 / 2 / 3,
# so every policy is fed each recording once.
SW_SNIPPETS=(ep099 ep093 ep119)
# Injection starts at the first inference with the knife point at or below SW_TRIGGER_Z. A policy infers every 1.27 s; in
# the 144 logged rollouts of 12-13..12-21 the knife point at successive inferences is near 410, 365, 295, 185, 135, 118,
# 108 mm, and the first inference at or below 210 mm fell at 119-209 mm (median 156-188 by policy), the next one at
# 101-156 mm. No policy started a stroke by itself above 117.2 mm on the fake lemon (24 trials of 12-21).
SW_TRIGGER_Z=210
SW_MIN_INJECT_Z=140   # mm: a first injected inference below this leaves no injected reading clearly above every self-start -> redo
# sw_stage N -> FL | IN | WH ;  sw_set N -> D | P ;  sw_round N -> round inside its stage (1-based) ;  sw_letter N -> policy
sw_stage() { if [ "$1" -le 24 ]; then echo FL; elif [ "$1" -le 60 ]; then echo IN; else echo WH; fi; }
sw_set() { if [ "$1" -le 42 ]; then echo D; else echo P; fi; }
_sw_offset() { if [ "$1" -le 24 ]; then echo 0; elif [ "$1" -le 42 ]; then echo 24; elif [ "$1" -le 60 ]; then echo 42; else echo 60; fi; }
sw_round() { echo $(( ($1 - $(_sw_offset "$1") - 1) / 6 + 1 )); }
sw_letter() {
  local i=$(( $1 - $(_sw_offset "$1") - 1 )) row
  if [ "$1" -le 24 ]; then row=${SW_ORDER_FL[$((i / 6))]}; elif [ "$1" -le 42 ]; then row=${SW_ORDER_IN1[$((i / 6))]}
  elif [ "$1" -le 60 ]; then row=${SW_ORDER_IN2[$((i / 6))]}; else row=${SW_ORDER_WH[$((i / 6))]}; fi
  set -- $row; shift $((i % 6)); echo "$1"
}
