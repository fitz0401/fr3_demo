# peel-v3 single-operator experiment peel-v3cf2 (2026-12-15): the policies and the fixed trial order, sourced by trial_cf2.sh.
# Question as in peel-v3cf: does re-timed touch v2 (P2, Q2) raise the share of raised-lemon trials that peel, against the
# plain policy A? One operator for all 80 trials; no interim look. Pre-registration: JUPITER RUNNING_LOG 2026-12-15.
# Same policies, bundles, ports and servers as peel-v3cf (serve_cf.sh); a new order, not the one of peel-v3cf.
source "$(dirname "${BASH_SOURCE[0]}")/cf_models.sh"
CF_N=80      # 20 rounds of four: A 40, P2 20, Q2 20
CF_LOOK=0    # no interim look
# Order: 20 rounds drawn from the 12 orderings of A A P2 Q2 (random seed recorded on JUPITER), kept only if A runs 10 times
# in each position (5 in each half), P2 and Q2 5 times each, and no round repeats the one before.
CF_ORDER=(
  "A A Q2 P2" "A P2 A Q2" "P2 Q2 A A" "A A Q2 P2"
  "P2 A Q2 A" "Q2 P2 A A" "A A P2 Q2" "P2 Q2 A A"
  "A A Q2 P2" "P2 Q2 A A" "A A P2 Q2" "Q2 P2 A A"
  "A Q2 P2 A" "A P2 A Q2" "P2 A Q2 A" "A Q2 A P2"
  "Q2 A P2 A" "Q2 P2 A A" "A A P2 Q2" "Q2 A A P2")
