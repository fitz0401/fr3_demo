"""peel-v3 switch session peel-v3sw (2026-12-25): what trial_sw.sh and score_sw.py read from a trial log. No robot access.

    python3 fr3_train/peel3/sw_tools.py steps   <log base>   executed steps (0 = the run never moved)
    python3 fr3_train/peel3/sw_tools.py rest    <log base>   MEASURED gel shift (px) at the last inference
    python3 fr3_train/peel3/sw_tools.py contact <log base>   knife height (mm) at the first MEASURED gel reading above 0.5 px, or nothing
    python3 fr3_train/peel3/sw_tools.py inject  <log base>   knife height (mm) of the first injected inference, or nothing
    python3 fr3_train/peel3/sw_tools.py withheld <log base>  yes | no (was touch withheld, i.e. did the gel register contact)
    python3 fr3_train/peel3/sw_tools.py droprows <results.csv> A B   remove the rows of trials A..B (a round or block that is run again)

In a touch-override run (fr3_pi05/touch_override.py) the log's `tactile` events hold what the model was FED; the gel's
own readings are in `touch_fed` (field `measured`). Everything here uses the measured gel.

Stroke rule (fixed before the trials; fitted on the 24 logs of peel-v3fl so that it reproduces JUPITER's score of
2026-12-21: onset height within 0.3 mm in the median and 5.1 mm at most, "stroke of at least 3 s" 24 / 24, air stroke
24 / 24). With the knife point p(t) at the 15 Hz control steps:
  - a step is "back and forth" when, over the 0.5 s after it, the path of p is at least 8 mm long and at least 1.35
    times the straight distance between its ends;
  - the stroke's onset is the first such step after the knife point has moved 100 mm from where the run started;
  - the stroke lasts until the last such step that is followed by another within 1.5 s, plus 0.5 s.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root, for fr3_demo.kinematics

CONTACT_PX = 0.5
OSC_WINDOW_S, OSC_PATH_MM, OSC_RATIO, OSC_GAP_S, APPROACH_MM = 0.5, 8.0, 1.35, 1.5, 100.0


def load(base):
    """(log dict, steps_t, knife point [n, 3] in mm) of the trial whose files are <base>.json / <base>.npz."""
    import numpy as np
    from fr3_demo.kinematics import forward_kinematics
    d = json.load(open(base + ".json")); z = np.load(base + ".npz")
    k = np.array([(lambda T: T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, 0.2]))(forward_kinematics(q)) for q in z["steps_q"]]) * 1e3
    return d, z["steps_t"], k


def measured_gel(d):
    """[(t, shift px)] of the gel's own readings at the inferences (touch_fed.measured in an override run, else tactile)."""
    fed = [(e["t"], math.hypot(*e["measured"][:2])) for e in d["events"] if e["event"] == "touch_fed"]
    return fed or [(e["t"], math.hypot(*e["values"][:2])) for e in d["events"] if e["event"] == "tactile"]


def knife_at(t, k, when):
    import numpy as np
    return k[min(int(np.searchsorted(t, when)), len(t) - 1)]


def first_contact(base, loaded=None):
    """(time, knife point mm) at the first measured gel reading above 0.5 px, or None: the rule of cf_tools.first_contact."""
    d, t, k = loaded or load(base)
    when = next((x for x, g in measured_gel(d) if g > CONTACT_PX), None)
    return None if when is None else (when, knife_at(t, k, when))


def stroke(t, k):
    """(onset index, duration s) of the back-and-forth stroke by the rule in the module docstring, or None."""
    import numpy as np
    far = np.flatnonzero(np.linalg.norm(k - k[0], axis=1) > APPROACH_MM)
    if not len(far):
        return None
    cum = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(k, axis=0), axis=1)]); hits = []
    for i in range(int(far[0]), len(t)):
        j = int(np.searchsorted(t, t[i] + OSC_WINDOW_S))
        if j >= len(t):
            break
        path = cum[j] - cum[i]
        if path >= OSC_PATH_MM and path >= OSC_RATIO * max(float(np.linalg.norm(k[j] - k[i])), 1e-6):
            hits.append(i)
    if not hits:
        return None
    last = hits[0]
    for i in hits[1:]:
        if t[i] - t[last] > OSC_GAP_S:
            break
        last = i
    return hits[0], float(t[last] - t[hits[0]] + OSC_WINDOW_S)


def override_events(d):
    ev = d["events"]
    return {name: [e for e in ev if e["event"] == name] for name in ("touch_trigger", "touch_latch", "gel_contact", "touch_fed")}


def drop_rows(path, first, last):
    """Rewrite results.csv without the rows of trials first..last (the header and every other row are kept as written)."""
    lines = open(path).read().splitlines()
    keep = [lines[0]] + [ln for ln in lines[1:] if not (ln.split(",", 1)[0].isdigit() and first <= int(ln.split(",", 1)[0]) <= last)]
    with open(path, "w") as f:
        f.write("\n".join(keep) + "\n")
    return len(lines) - len(keep)


def main():
    cmd, base = sys.argv[1], sys.argv[2]
    if cmd == "droprows":
        drop_rows(base, int(sys.argv[3]), int(sys.argv[4]))
        return
    base = base[:-5] if base.endswith(".json") else base
    d = json.load(open(base + ".json"))
    if cmd == "steps":
        print(int(d.get("steps", 0)))
    elif cmd == "rest":
        g = measured_gel(d); print(f"{g[-1][1]:.1f}" if g else "nan")
    elif cmd == "contact":
        c = first_contact(base); print("" if c is None else f"{c[1][2]:.0f}")
    elif cmd == "inject":
        e = override_events(d)["touch_trigger"]; print(f"{e[0]['knife_z_mm']:.0f}" if e else "")
    elif cmd == "withheld":
        print("yes" if any(e.get("source") == "held" for e in override_events(d)["touch_fed"]) else "no")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
