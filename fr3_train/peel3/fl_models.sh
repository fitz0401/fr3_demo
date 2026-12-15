# peel-v3 fake-lemon switch test peel-v3fl (2026-12-15): the policies and the fixed trial order, sourced by serve_fl.sh and
# trial_fl.sh. Question: with a small fake lemon set LOWER than every trained height, does the plain policy start its
# back-and-forth stroke in the air above it (it starts at the height it learned), while the re-timed policy keeps descending
# and starts only when the gel feels the lemon? 24 trials = 6 rounds of four; every round runs two plain seeds and two
# re-timed seeds; every one of the six policies runs 4 times.
source "$(dirname "${BASH_SOURCE[0]}")/rt_models.sh"
BUNDLE[C]=pi05_peel3_a_s1_9999;  DESC[C]="C 常规训练（种子 43，Leonardo）"
BUNDLE[E]=pi05_peel3_a_s2_9999;  DESC[E]="E 常规训练（种子 44，Leonardo）"
BUNDLE[E2]=pi05_peel3_ar2_s2_9999; DESC[E2]="E2 常规训练 + 重定时新版（种子 44，Leonardo）"
FL_LETTERS=(A P2 Q2 C E E2)
declare -A FL_PORT=([A]=8005 [P2]=8006 [Q2]=8007 [C]=8008 [E]=8009 [E2]=8010)   # A / P2 / Q2 keep their ports
FL_N=24
# Plain seeds per round A+C, C+E, E+A, A+C, C+E, E+A; re-timed P2+Q2, Q2+E2, E2+P2, Q2+E2, E2+P2, P2+Q2. Order inside a
# round drawn with random.Random(20261215) until plain policies sit 3 times in each of the four positions and no policy
# runs twice in a row.
FL_ORDER=("C Q2 P2 A" "C E E2 Q2" "A P2 E2 E" "E2 A C Q2" "E2 E C P2" "Q2 P2 A E")
fl_round_of() { echo $(( ($1 - 1) / 4 + 1 )); }
fl_letter_of() { local r=$(( ($1 - 1) / 4 )) k=$(( ($1 - 1) % 4 )); set -- ${FL_ORDER[$r]}; shift $k; echo "$1"; }
