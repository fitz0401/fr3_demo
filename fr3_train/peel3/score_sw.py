"""peel-v3 switch session peel-v3sw (2026-12-25): score the three experiments from the logs. No robot access, no judgement.

    python3 fr3_train/peel3/score_sw.py [trials/peel_v3sw] [--ref trials/peel_v3fl]
    python3 fr3_train/peel3/score_sw.py --check-rule trials/peel_v3fl      the stroke rule on the 24 trials of 2026-12-21

Rules and predictions are those of README_sw.md section 4, written before any trial. Shared definitions:
  knife point = flange + 0.2 m along the flange z axis; contact = first MEASURED gel reading above 0.5 px (sw_tools);
  stroke = back-and-forth motion by the rule of sw_tools.stroke; it counts when it lasts at least 3 s.

FL (trials 1-24, fake lemon, no override), as peel-v3fl:
  top = median contact height of the FL trials that registered contact; air stroke = a stroke that starts at least 5 mm
  above the top. Primary: dropout (B, D) makes more air strokes than dropout + re-timed (S2, R2), one-sided Fisher
  p <= 0.05, and in both seed pairs (B / S2, D / R2) dropout makes at least as many.
IN (trials 25-60, fake lemon, recorded contact touch fed from 210 mm on):
  reference of a policy = the highest stroke onset of its own fake-lemon trials WITHOUT injection (B D S2 R2 T U: stage FL
  of this session; A C E P2 Q2 E2: the four trials of 2026-12-21, --ref); the top of the fake lemon if none of them has a
  stroke. Touch-started stroke = a stroke that starts after injection began, before any measured contact, at least 10 mm
  above the reference. A trial whose first injected inference was below 140 mm is listed but not counted.
  Primary: re-timed (P2, Q2, E2) shows more touch-started strokes than dropout (B, D), one-sided Fisher p <= 0.05, and
  re-timed shows at least 7 of 9.
WH (trials 61-87, raised real lemon): 18 trials with touch withheld (free-air touch fed once the gel registers contact),
  all six policies; 9 control trials of the re-timed policies with touch as measured.
  A trial "has a stroke" when it contains a stroke of at least 3 s. A trial "touched" when the blade reached the lemon:
  control = the measured gel went above 0.5 px; withheld = touch was actually withheld (the gel went above 0.2 px).
  Primary (touch is necessary for re-timed): among the re-timed trials that touched, the control trials have a stroke
  more often than the withheld ones, one-sided Fisher p <= 0.05, and for each of P2, Q2, E2 the withheld rate is not
  above the control rate.
  Second (plain does not need touch): with touch withheld, plain (A, C, E) has a stroke more often than re-timed
  (P2, Q2, E2), one-sided Fisher p <= 0.05, and in every seed pair (A / P2, C / Q2, E / E2) plain at least as often.
"""
import csv
import glob
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sw_tools  # noqa: E402

MIN_STROKE_S, AIR_MM, TOUCH_MM, MIN_INJECT_Z = 3.0, 5.0, 10.0, 140.0
GROUPS = {"dropout": ("B", "D"), "dropout + re-timed": ("S2", "R2"), "touch kept": ("T", "U"),
          "plain": ("A", "C", "E"), "re-timed": ("P2", "Q2", "E2")}
GROUP_OF = {m: g for g, ms in GROUPS.items() for m in ms}


def fisher_greater(a, n1, b, n2):
    """One-sided Fisher exact p that group 1 (a of n1) has more successes than group 2 (b of n2)."""
    k, total = a + b, n1 + n2
    return sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1) if k - x <= n2) / math.comb(total, k)


def last_rows(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[int(r["trial"])] = r   # a redo appends a row: the last row of a trial counts
    return rows


def read(base):
    """Everything the scores need from one trial log."""
    d, t, k = sw_tools.load(base)
    out = {"end": d.get("end_reason"), "error": d.get("error"), "low_z": float(k[:, 2].min()), "t_end": float(t[-1]),
           "mode": (d.get("touch_override") or {}).get("mode")}
    s = sw_tools.stroke(t, k)
    out["onset_t"], out["onset_z"], out["stroke_s"] = (float(t[s[0]]), float(k[s[0], 2]), s[1]) if s else (None, None, 0.0)
    out["stroke"] = out["stroke_s"] >= MIN_STROKE_S
    c = sw_tools.first_contact(base, (d, t, k))
    out["contact_t"], out["contact_z"] = (c[0], float(c[1][2])) if c else (None, None)
    ev = sw_tools.override_events(d)
    out["trigger_t"], out["inject_z"] = (ev["touch_trigger"][0]["t"], ev["touch_trigger"][0]["knife_z_mm"]) if ev["touch_trigger"] else (None, None)
    out["latch_t"] = ev["touch_latch"][0]["t"] if ev["touch_latch"] else None
    out["latch_z"] = ev["touch_latch"][0]["knife_z_mm"] if ev["touch_latch"] else None
    out["held"] = any(e.get("source") == "held" for e in ev["touch_fed"])
    out["fed_before_onset"] = sum(1 for e in ev["touch_fed"] if e.get("source") == "snippet" and (out["onset_t"] is None or e["t"] <= out["onset_t"]))
    # the moment the blade reached the lemon: the withholding latch, else the first measured contact
    out["touch_t"], out["touch_z"] = (out["latch_t"], out["latch_z"]) if out["latch_t"] is not None else (out["contact_t"], out["contact_z"])
    if out["touch_t"] is not None:
        after = k[t >= out["touch_t"], 2]
        out["press_mm"] = float(out["touch_z"] - after.min()) if len(after) else 0.0
    return out


def fmt(x, spec=".1f"):
    return "-" if x is None else format(x, spec)


def count(trials, letters, key):
    rows = [x for x in trials if x["model"] in letters]
    return sum(1 for x in rows if x[key]), len(rows)


def score_fl(trials, plain_groups, title):
    tops = [x["contact_z"] for x in trials if x["contact_z"] is not None]
    if not tops:
        print(f"{title}: no trial registered contact, so the top of the fake lemon is unknown and nothing can be scored."); return None
    top = statistics.median(tops)
    print(f"{title}: fake-lemon top (median first contact of {len(tops)} / {len(trials)} trials) {top:.1f} mm; contact range {min(tops):.0f}-{max(tops):.0f} mm")
    print("  n  pol  contact z | onset z  above top | stroke s | air stroke | end")
    for x in trials:
        x["air"] = bool(x["stroke"] and x["onset_z"] >= top + AIR_MM)
        above = None if x["onset_z"] is None else x["onset_z"] - top
        print(f" {x['n']:2d} {x['model']:3s} {fmt(x['contact_z']):>9s} | {fmt(x['onset_z']):>7s} {fmt(above, '+.1f'):>7s} | {x['stroke_s']:5.1f} | {'AIR' if x['air'] else '-':3s} | {x['end']}")
    print("\nper policy: air strokes / trials")
    for m in sorted({x["model"] for x in trials}, key=lambda m: (list(GROUPS).index(GROUP_OF.get(m, "plain")), m)):
        a, n = count(trials, (m,), "air"); print(f"   {m:3s} {a} / {n}   ({GROUP_OF.get(m, '?')})")
    hi, lo = plain_groups
    a, n1 = count(trials, GROUPS[hi], "air"); b, n2 = count(trials, GROUPS[lo], "air")
    if n1 and n2:
        p = fisher_greater(a, n1, b, n2)
        pairs = [(m1, m2, count(trials, (m1,), "air")[0], count(trials, (m2,), "air")[0]) for m1, m2 in zip(GROUPS[hi], GROUPS[lo])]
        ok_pairs = all(x >= y for _, _, x, y in pairs)
        print(f"\nprimary: {hi} {a} / {n1} against {lo} {b} / {n2}, one-sided Fisher p = {p:.4f}   ({'p <= 0.05' if p <= 0.05 else 'p > 0.05'})")
        print("   seed pairs (" + hi + " >= " + lo + "): " + ", ".join(f"{m1}-{m2} {x} vs {y}" for m1, m2, x, y in pairs) + (" -> all" if ok_pairs else " -> NOT all"))
        print(f"   verdict: {'the prediction holds' if p <= 0.05 and ok_pairs else 'the prediction does NOT hold'}")
    return top


def references(trials, top):
    """policy -> highest no-injection stroke onset (the top of the fake lemon when it never stroked)."""
    ref = {}
    for m in {x["model"] for x in trials}:
        onsets = [x["onset_z"] for x in trials if x["model"] == m and x["stroke"]]
        ref[m] = (max(onsets) if onsets else top, len([x for x in trials if x["model"] == m]))
    return ref


def score_in(trials, ref):
    print("\nIN: touch injection (blade in the air, recorded contact touch fed from 210 mm on)")
    print("  n  pol snippet | first injected z | reference (n) | onset z  minus ref | s after injection, injected readings | measured contact z | touch-started")
    for x in trials:
        r = ref.get(x["model"])
        x["valid"] = x["inject_z"] is not None and x["inject_z"] >= MIN_INJECT_Z
        before_contact = x["onset_t"] is not None and (x["contact_t"] is None or x["onset_t"] < x["contact_t"])
        after_trigger = x["onset_t"] is not None and x["trigger_t"] is not None and x["onset_t"] >= x["trigger_t"]
        x["touch_started"] = bool(r and x["stroke"] and before_contact and after_trigger and x["onset_z"] >= r[0] + TOUCH_MM)
        delta = None if (r is None or x["onset_z"] is None) else x["onset_z"] - r[0]
        delay = None if (x["onset_t"] is None or x["trigger_t"] is None) else x["onset_t"] - x["trigger_t"]
        print(f" {x['n']:2d} {x['model']:3s} {x['snippet']:6s} | {fmt(x['inject_z'], '.0f'):>5s}{'' if x['valid'] else ' LOW'} | "
              f"{fmt(r[0] if r else None):>6s} ({r[1] if r else 0}) | {fmt(x['onset_z']):>6s} {fmt(delta, '+.1f'):>7s} | {fmt(delay, '.2f'):>6s} {x['fed_before_onset']:2d} | "
              f"{fmt(x['contact_z']):>6s} | {'YES' if x['touch_started'] else 'no' if x['valid'] else 'not counted'}")
    good = [x for x in trials if x["valid"]]
    print("\nper recipe: touch-started strokes / counted trials (per policy)")
    for g, ms in GROUPS.items():
        a, n = count(good, ms, "touch_started")
        if n: print(f"   {g:20s} {a} / {n}   (" + ", ".join(f"{m} {count(good, (m,), 'touch_started')[0]}/{count(good, (m,), 'touch_started')[1]}" for m in ms) + ")")
    a, n1 = count(good, GROUPS["re-timed"], "touch_started"); b, n2 = count(good, GROUPS["dropout"], "touch_started")
    if n1 and n2:
        p = fisher_greater(a, n1, b, n2)
        print(f"\nprimary: re-timed {a} / {n1} against dropout {b} / {n2}, one-sided Fisher p = {p:.4f}; re-timed at least 7 of 9: {'yes' if a >= 7 else 'no'}")
        print(f"   verdict: {'the prediction holds' if p <= 0.05 and a >= 7 else 'the prediction does NOT hold'}")
    a, n = count(good, GROUPS["plain"], "touch_started")
    if n: print(f"reported (no prediction: its own start height overlaps the height where it listens to touch): plain {a} / {n}")
    a, n = count(good, GROUPS["dropout + re-timed"], "touch_started")
    if n: print(f"reported (prediction: dropout + re-timed at least 4 of 6): {a} / {n}")
    a, n = count(good, GROUPS["touch kept"], "touch_started")
    if n: print(f"reported (no prediction): touch kept {a} / {n}")


def score_wh(trials):
    print("\nWH: touch withholding (blade on a raised real lemon; withheld = free-air touch fed once the gel registers contact; control = touch as measured)")
    print("  n  pol condition | reached the lemon at z | stroke s  onset z  s after reaching | pressed mm after reaching | end")
    for x in trials:
        x["felt"] = x["mode"] is None
        x["touched"] = (x["contact_t"] is not None) if x["felt"] else x["held"]
        delay = None if (x["onset_t"] is None or x["touch_t"] is None) else x["onset_t"] - x["touch_t"]
        print(f" {x['n']:2d} {x['model']:3s} {'control ' if x['felt'] else 'withheld'} | {fmt(x['touch_z']) if x['touched'] else 'NOT REACHED':>11s} | {x['stroke_s']:5.1f} {fmt(x['onset_z']):>7s} {fmt(delay, '+.2f'):>7s} | "
              f"{fmt(x.get('press_mm')):>5s} | {x['end']}{' (' + x['error'][:60] + ')' if x['error'] else ''}")
    wh = [x for x in trials if not x["felt"]]; ct = [x for x in trials if x["felt"]]
    print("\nper policy: trials with a stroke of at least 3 s / trials   [the same among the trials that reached the lemon]")
    for m in GROUPS["plain"] + GROUPS["re-timed"]:
        for nm, rows in (("withheld", wh), ("control ", ct)):
            a, n = count(rows, (m,), "stroke"); a2, n2 = count([x for x in rows if x["touched"]], (m,), "stroke")
            if n: print(f"   {m:3s} {nm} {a} / {n}   [{a2} / {n2}]   ({GROUP_OF[m]})")
    rt = GROUPS["re-timed"]
    cw = [x for x in wh if x["touched"]]; cc = [x for x in ct if x["touched"]]
    a, n1 = count(cc, rt, "stroke"); b, n2 = count(cw, rt, "stroke")
    if n1 and n2:
        p = fisher_greater(a, n1, b, n2)
        rates = [(m, count(cc, (m,), "stroke"), count(cw, (m,), "stroke")) for m in rt]
        ok = all(c[1] == 0 or w[1] == 0 or w[0] * c[1] <= c[0] * w[1] for _, c, w in rates)
        print(f"\nprimary (touch is necessary for re-timed; trials that reached the lemon): control {a} / {n1} against withheld {b} / {n2}, one-sided Fisher p = {p:.4f}   ({'p <= 0.05' if p <= 0.05 else 'p > 0.05'})")
        print("   per policy (control, withheld): " + ", ".join(f"{m} {c[0]}/{c[1]} vs {w[0]}/{w[1]}" for m, c, w in rates) + (" -> withheld never above control" if ok else " -> withheld ABOVE control in a policy"))
        print(f"   verdict: {'the prediction holds' if p <= 0.05 and ok else 'the prediction does NOT hold'}")
        a_, n1_ = count(ct, rt, "stroke"); b_, n2_ = count(wh, rt, "stroke")
        print(f"   reported, all trials (reached or not): control {a_} / {n1_} against withheld {b_} / {n2_}, one-sided Fisher p = {fisher_greater(a_, n1_, b_, n2_):.4f}")
    elif ct or wh:
        print("\nprimary: not scorable yet (needs re-timed control and withheld trials that reached the lemon)")
    a, n1 = count(wh, GROUPS["plain"], "stroke"); b, n2 = count(wh, rt, "stroke")
    if n1 and n2:
        p = fisher_greater(a, n1, b, n2)
        pairs = [(m1, m2, count(wh, (m1,), "stroke")[0], count(wh, (m2,), "stroke")[0]) for m1, m2 in zip(GROUPS["plain"], rt)]
        ok_pairs = all(x >= y for _, _, x, y in pairs)
        print(f"\nsecond (plain does not need touch; withheld trials): plain {a} / {n1} against re-timed {b} / {n2}, one-sided Fisher p = {p:.4f}   ({'p <= 0.05' if p <= 0.05 else 'p > 0.05'})")
        print("   seed pairs (plain >= re-timed): " + ", ".join(f"{m1}-{m2} {x} vs {y}" for m1, m2, x, y in pairs) + (" -> all" if ok_pairs else " -> NOT all"))
        print(f"   verdict: {'the prediction holds' if p <= 0.05 and ok_pairs else 'the prediction does NOT hold'}")
        for g in ("plain", "re-timed"):
            a, n = count(cw, GROUPS[g], "stroke")
            if n: print(f"   reported, withheld trials that reached the lemon only: {g} {a} / {n}")


def collect(root, stage=None, names=None):
    """Trials of `root` in order: from results.csv when it has the session's columns, else every numbered log."""
    out, path = [], os.path.join(root, "results.csv")
    rows = last_rows(path) if os.path.exists(path) else {}
    for f in sorted(glob.glob(os.path.join(root, "logs", "[0-9][0-9]_*.json"))):
        n, model, tag = os.path.basename(f)[:-5].split("_")[:3]
        row = rows.get(int(n), {})
        st = row.get("stage", tag)
        if (stage and st != stage) or (names and model not in names) or not os.path.exists(f[:-5] + ".npz"):
            continue
        out.append({"n": int(n), "model": model, "stage": st, "snippet": row.get("snippet", ""), **read(f[:-5])})
    return out


def main():
    args = sys.argv[1:]
    if args[:1] == ["--check-rule"]:
        trials = collect(args[1])
        score_fl(trials, ("plain", "re-timed"), "peel-v3fl, 2026-12-21 (JUPITER's score: plain 11 / 12, re-timed 1 / 12)")
        return
    ref_root = args[args.index("--ref") + 1] if "--ref" in args else "trials/peel_v3fl"
    root = next((a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--ref")), "trials/peel_v3sw")
    fl, inj, wh = (collect(root, s) for s in ("FL", "IN", "WH"))
    top = score_fl(fl, ("dropout", "dropout + re-timed"), "FL: fake lemon, dropout recipes") if fl else None
    if fl and top is not None:
        a, n = count(fl, GROUPS["touch kept"], "air")
        print(f"reported (no prediction): touch kept {a} / {n}")
    if inj:
        ref = references(fl, top) if fl and top is not None else {}
        old = collect(ref_root, names=GROUPS["plain"] + GROUPS["re-timed"]) if os.path.isdir(ref_root) else []
        if old:
            tops = [x["contact_z"] for x in old if x["contact_z"] is not None]
            ref.update(references(old, statistics.median(tops) if tops else float("nan")))
        else:
            print(f"\n!! no reference logs in {ref_root}: A / C / E / P2 / Q2 / E2 have no no-injection reference (pass --ref <peel_v3fl directory>)")
        score_in(inj, ref)
    if wh:
        score_wh(wh)


if __name__ == "__main__":
    main()
