"""peel-v3sw (2026-12-25): the fixed, blind trial order of the switch session. Prints the arrays copied into sw_models.sh.

    python3 fr3_train/peel3/sw_order.py

Every stage is made of rounds in which each of its six policies runs once. Drawn with random.Random(20261225) under
two rules: neighbouring trials (also across rounds of a stage, and across the two stages that share servers) are never
two policies of the same training recipe, and over the rounds of a stage no policy sits twice in the same position.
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


def main():
    rng = random.Random(20261225)
    fl = draw(rng, SET_D, 4)
    in1 = draw(rng, SET_D, 3, fl[-1][-1])
    in2 = draw(rng, SET_P, 3)
    wh = draw(rng, SET_P, 3, in2[-1][-1])
    for name, order in (("SW_ORDER_FL", fl), ("SW_ORDER_IN1", in1), ("SW_ORDER_IN2", in2), ("SW_ORDER_WH", wh)):
        print(f"{name}=(" + " ".join('"' + " ".join(r) + '"' for r in order) + ")")


if __name__ == "__main__":
    main()
