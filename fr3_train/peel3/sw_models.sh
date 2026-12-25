# peel-v3 switch session peel-v3sw (2026-12-25): the policies, the server sets and the fixed trial order, sourced by
# serve_sw.sh, trial_sw.sh and swcheck.sh. Four experiments, 123 trials, in two parts (README_sw.md):
#   part 1, server set P (plain and re-timed; every bundle is already on the GPU machine), trials 1-81
#     LO  low real lemon, no override: does the switch pay off as peeled strips        trials   1-36
#     IN  touch injection: blade in the air, the policy is fed a recorded contact touch trials  37-54
#     WH  touch withholding: blade on a raised real lemon, the policy is fed free air   trials  55-81
#         (18 trials with touch withheld, all six policies; 9 control trials of the re-timed policies with touch as measured)
#   part 2, server set D (the dropout recipes; needs three new bundles from JUPITER), trials 82-123
#     FL  fake lemon, as peel-v3fl, no override                                         trials  82-105
#     IN  touch injection                                                               trials 106-123
# Server set P = plain and re-timed (A C E P2 Q2 E2, the six of peel-v3fl); set D = the dropout recipes (B D S2 R2 T U).
# Six servers run at a time (one 48 GB GPU); the servers are switched once, before trial 82.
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
# same position of a stage). One string = one round = each of the six policies once. WH: one round = nine trials, the six
# policies with touch withheld plus the three re-timed policies with touch as measured (the control, marked "+").
# LO (added 2026-12-25, random.Random(20261227)): plain and re-timed alternate inside a round, the rounds start alternately
# with a re-timed and a plain policy, and over the six rounds every policy sits once in every position.
SW_ORDER_LO=("E2 C Q2 A P2 E" "C P2 E E2 A Q2" "Q2 A P2 E E2 C" "A E2 C Q2 E P2" "P2 E E2 C Q2 A" "E Q2 A P2 C E2")
SW_ORDER_FL=("U D T S2 B R2" "D R2 B T S2 U" "B T R2 D U S2" "T S2 U B R2 D")
SW_ORDER_IN1=("T S2 D U R2 B" "U D R2 B S2 T" "B R2 T S2 D U")
SW_ORDER_IN2=("Q2 E E2 A P2 C" "P2 C Q2 E E2 A" "E2 A P2 C Q2 E")
SW_ORDER_WH=("Q2+ E2 A P2+ Q2 E2+ P2 C E" "E2+ Q2 P2+ C Q2+ E2 A E P2" "E P2+ E2 Q2+ A P2 Q2 E2+ C")
SW_N=123
# Recorded contact touch for IN (sw_touch.npz, make_sw_touch.py): round 1 / 2 / 3 of each IN stage uses snippet 1 / 2 / 3,
# so every policy is fed each recording once.
SW_SNIPPETS=(ep099 ep093 ep119)
# Injection starts at the first inference with the knife point at or below SW_TRIGGER_Z. A policy infers every 1.27 s; in
# the 144 logged rollouts of 12-13..12-21 the knife point at successive inferences is near 410, 365, 295, 185, 135, 118,
# 108 mm, and the first inference at or below 210 mm fell at 119-209 mm (median 156-188 by policy), the next one at
# 101-156 mm. No policy started a stroke by itself above 117.2 mm on the fake lemon (24 trials of 12-21).
SW_TRIGGER_Z=210
SW_MIN_INJECT_Z=140   # mm: a first injected inference below this leaves no injected reading clearly above every self-start -> redo
# Height rules (knife point at the first gel contact). Fake lemon: at most 85 mm, the rule of peel-v3fl (training contacts
# 86-106 mm). Low real lemon: at most 88 mm, the highest contact recorded on the fake lemon on 12-21 (81-88 mm, 13 contacts).
SW_MAXTOP_FAKE=85
SW_MAXTOP_LO=88
SW_GAUGE=Q2           # part 1: the fake lemon's height is checked with one unscored run of this policy (its 12-21 contacts: 81-84 mm)
# sw_stage N -> LO | IN | WH | FL ;  sw_set N -> P | D ;  sw_round N -> round inside its stage (1-based) ;  sw_letter N -> policy ;
# sw_felt N -> 1 for a WH control trial (touch is NOT withheld), else 0 ;  sw_first N -> first trial of the round (LO) or of
# the fake-lemon block (IN of part 1; FL + IN of part 2) whose clamped object N shares -- the scope of a height redo
sw_stage() { if [ "$1" -le 36 ]; then echo LO; elif [ "$1" -le 54 ]; then echo IN; elif [ "$1" -le 81 ]; then echo WH; elif [ "$1" -le 105 ]; then echo FL; else echo IN; fi; }
sw_set() { if [ "$1" -le 81 ]; then echo P; else echo D; fi; }
_sw_offset() { if [ "$1" -le 36 ]; then echo 0; elif [ "$1" -le 54 ]; then echo 36; elif [ "$1" -le 81 ]; then echo 54; elif [ "$1" -le 105 ]; then echo 81; else echo 105; fi; }
_sw_per() { if [ "$1" -ge 55 ] && [ "$1" -le 81 ]; then echo 9; else echo 6; fi; }   # trials per round
sw_round() { echo $(( ($1 - $(_sw_offset "$1") - 1) / $(_sw_per "$1") + 1 )); }
_sw_entry() {
  local i=$(( $1 - $(_sw_offset "$1") - 1 )) per=$(_sw_per "$1") row
  if [ "$1" -le 36 ]; then row=${SW_ORDER_LO[$((i / per))]}; elif [ "$1" -le 54 ]; then row=${SW_ORDER_IN2[$((i / per))]}
  elif [ "$1" -le 81 ]; then row=${SW_ORDER_WH[$((i / per))]}; elif [ "$1" -le 105 ]; then row=${SW_ORDER_FL[$((i / per))]}
  else row=${SW_ORDER_IN1[$((i / per))]}; fi
  set -- $row; shift $((i % per)); echo "$1"
}
sw_letter() { local e; e=$(_sw_entry "$1"); echo "${e%+}"; }
sw_felt() { local e; e=$(_sw_entry "$1"); if [ "${e%+}" != "$e" ]; then echo 1; else echo 0; fi; }
sw_first() { if [ "$1" -le 36 ]; then echo $(( ($1 - 1) / 6 * 6 + 1 )); elif [ "$1" -le 54 ]; then echo 37; elif [ "$1" -le 81 ]; then echo "$1"; else echo 82; fi; }
