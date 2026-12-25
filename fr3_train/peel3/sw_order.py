"""peel-v3sw (2026-12-25): the fixed, blind trial order of the switch session. Prints the arrays copied into sw_models.sh.

    python3 fr3_train/peel3/sw_order.py

Stage LO (low real lemon, added 2026-12-25): six rounds of the six set-P policies, see draw_lo.

Stages FL and IN are made of rounds in which each of their six policies runs once. Drawn with random.Random(20261225)
under two rules: neighbouring trials (also across rounds of a stage, and across the two stages that share servers) are
never two policies of the same training recipe, and over the rounds of a stage no policy sits twice in the same position.

Stage WH has rounds of nine trials: the six policies with touch withheld, plus the three re-timed policies once more with
touch left as measured (the control, written with a trailing "+"). Six of the nine are re-timed, so the first rule
becomes: neighbouring trials are never the same policy and never two controls; the second rule is kept per entry.
"""
import random

FAMILY = {"B": "b", "D": "b", "S2": "br2", "R2": "br2", "T": "bt", "U": "bt",
          "A": "a", "C": "a", "E": "a", "P2": "ar2", "Q2": "ar2", "E2": "ar2"}
SET_D = ["B", "D", "S2", "R2", "T", "U"]      # dropout recipes
SET_P = ["A", "C", "E", "P2", "Q2", "E2"]     # plain and re-timed


def draw(rng, letters, rounds, previous=None):
    while True:
        out, last, used = [], previous, {m: set() for m in letters}
        for _ in range(rounds):
            for _attempt in range(2000):
                perm = letters[:]
                rng.shuffle(perm)
                seq = ([last] if last else []) + perm
                if all(FAMILY[a] != FAMILY[b] for a, b in zip(seq, seq[1:])) and \
                        all(i not in used[m] for i, m in enumerate(perm)):
                    break
            else:
                break
            for i, m in enumerate(perm):
                used[m].add(i)
            out.append(perm)
            last = perm[-1]
        if len(out) == rounds:
            return out


WH = SET_P + ["P2+", "Q2+", "E2+"]            # "+" = control: touch is not withheld


def draw_wh(rng, rounds, previous):
    """Rounds of the nine WH entries: neighbours are never the same policy nor two controls; no entry twice in a position."""
    def ok(a, b):
        return a.rstrip("+") != b.rstrip("+") and not (a.endswith("+") and b.endswith("+"))
    while True:
        out, last, used = [], previous, {m: set() for m in WH}
        for _ in range(rounds):
            for _attempt in range(20000):
                perm = WH[:]
                rng.shuffle(perm)
                seq = [last] + perm
                if all(ok(a, b) for a, b in zip(seq, seq[1:])) and all(i not in used[m] for i, m in enumerate(perm)):
                    break
            else:
                break
            for i, m in enumerate(perm):
                used[m].add(i)
            out.append(perm)
            last = perm[-1]
        if len(out) == rounds:
            return out


def draw_lo(rng, rounds):
    """Rounds of the six set-P policies for the low real lemon (stage LO): plain and re-timed alternate inside a round;
    the rounds start alternately with a re-timed and a plain policy, so the first trial on a new lemon is not always the
    same recipe; over the six rounds every policy sits once in every position."""
    plain, retimed = ["A", "C", "E"], ["P2", "Q2", "E2"]
    while True:
        out, used = [], {m: set() for m in plain + retimed}
        for r in range(rounds):
            for _attempt in range(2000):
                a, b = plain[:], retimed[:]
                rng.shuffle(a)
                rng.shuffle(b)
                first, second = (b, a) if r % 2 == 0 else (a, b)
                perm = [m for pair in zip(first, second) for m in pair]
                if all(i not in used[m] for i, m in enumerate(perm)):
                    break
            else:
                break
            for i, m in enumerate(perm):
                used[m].add(i)
            out.append(perm)
        if len(out) == rounds:
            return out


def main():
    lo = draw_lo(random.Random(20261227), 6)   # added 2026-12-25 with its own generator: the four orders below stay as first drawn
    print("SW_ORDER_LO=(" + " ".join('"' + " ".join(r) + '"' for r in lo) + ")")
    rng = random.Random(20261225)
    fl = draw(rng, SET_D, 4)
    in1 = draw(rng, SET_D, 3, fl[-1][-1])
    in2 = draw(rng, SET_P, 3)
    wh = draw_wh(random.Random(20261226), 3, in2[-1][-1])   # its own generator: the three orders above stay as first drawn
    for name, order in (("SW_ORDER_FL", fl), ("SW_ORDER_IN1", in1), ("SW_ORDER_IN2", in2), ("SW_ORDER_WH", wh)):
        print(f"{name}=(" + " ".join('"' + " ".join(r) + '"' for r in order) + ")")


if __name__ == "__main__":
    main()
