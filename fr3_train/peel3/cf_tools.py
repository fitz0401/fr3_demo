"""peel-v3 confirmatory round (2026-12-13), helpers of trial_cf.sh. No robot access; reads trial logs and results.csv.

    python3 fr3_train/peel3/cf_tools.py steps  <log.json>            number of executed steps (0 = the run never moved)
    python3 fr3_train/peel3/cf_tools.py contact <log base>           where the blade first touched the lemon + warnings
    python3 fr3_train/peel3/cf_tools.py round <trials dir> <first n> check of a finished round of four: prints OK or what to redo
    python3 fr3_train/peel3/cf_tools.py look <results.csv> <n>       continue | stop | incomplete (never prints counts: blind)
"""
import csv, glob, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root, for fr3_demo.kinematics

TRAIN = [(515,256),(587,279),(581,276),(596,268),(619,287),(540,323),(604,280),(539,237),(524,203),(447,233),(565,277),(594,302),(578,307),(551,234),(604,235),(629,245),(624,336),(596,283),(568,289),(609,288),(517,237),(573,314),(565,302),(551,318),(648,357),(565,361),(537,277),(589,367),(414,223)]  # first-contact x, y (mm) of the 29 training replays
V2, PLAIN = ("P2", "Q2"), ("A",)


def first_contact(base):
    """x, y, z (mm) of the knife point at the first gel sample above 0.5 px, or None (same rule as trial_rt.sh)"""
    import numpy as np
    from fr3_demo.kinematics import forward_kinematics
    d = json.load(open(base + ".json")); z = np.load(base + ".npz")
    gt = next((e["t"] for e in d["events"] if e["event"] == "tactile" and math.hypot(*e["values"][:2]) > 0.5), None)
    if gt is None:
        return None
    j = min(int(np.searchsorted(z["steps_t"], gt)), len(z["steps_t"]) - 1); T = forward_kinematics(z["steps_q"][j])
    return (T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, 0.2])) * 1e3


def last_rows(path):
    rows = {}
    try:
        for r in csv.DictReader(open(path)):
            rows[int(r["trial"])] = r   # a redo appends a row: the last row of a trial counts
    except FileNotFoundError:
        pass
    return rows


def main():
    cmd = sys.argv[1]
    if cmd == "steps":
        print(int(json.load(open(sys.argv[2])).get("steps", 0)))
    elif cmd == "contact":
        c = first_contact(sys.argv[2])
        if c is None:
            print("这次凝胶没有记到接触（刀刃没碰到柠檬）。"); return
        near = min(math.hypot(c[0] - x, c[1] - y) for x, y in TRAIN)
        print(f"刀刃碰到柠檬的位置：x {c[0]:.0f} y {c[1]:.0f} z {c[2]:.0f} mm；离最近的训练位置 {near:.0f} mm")
        if c[2] < 98:
            print(f"!! 接触高度 {c[2]:.0f} mm，低于 98 mm：这不算垫高（垫高组中位数 103–109，训练里最高 106）。")
        if near > 30:
            print("!! 离所有训练过的位置都超过 30 mm，柠檬摆到训练范围外了。")
    elif cmd == "round":
        # PROCEDURE.md sec. 6 + README_rt.md: a round is a setup fault, and is redone as a whole, when none of its trials
        # registered contact, when the median contact height is below 98 mm, or when a contact is over 30 mm from every
        # trained placement.
        root, first = sys.argv[2], int(sys.argv[3]); zs, far = [], []
        for n in range(first, first + 4):
            f = sorted(glob.glob(f"{root}/logs/{n:02d}_*.json"))
            if not f:
                print(f"第 {n} 次没有日志，这一轮还没做完。"); return
            c = first_contact(f[0][:-5])
            if c is not None:
                zs.append(float(c[2]))
                if min(math.hypot(c[0] - x, c[1] - y) for x, y in TRAIN) > 30: far.append(n)
        redo = f"这一轮算装置问题，4 次都重做：依次运行 fr3_train/peel3/trial_cf.sh {first}、{first + 1}、{first + 2}、{first + 3}。"
        if not zs:
            print(f"!! 这一轮 4 次凝胶都没有记到接触。先对照 placement_ref.png 摆好台钳，{redo}"); return
        med = sorted(zs)[len(zs) // 2] if len(zs) % 2 else sum(sorted(zs)[len(zs) // 2 - 1:len(zs) // 2 + 1]) / 2
        if med < 98:
            print(f"!! 这一轮接触高度的中位数 {med:.0f} mm，低于 98 mm（不算垫高）。把柠檬夹高或加厚垫块，{redo}"); return
        if far:
            print(f"!! 第 {'、'.join(map(str, far))} 次的接触点离所有训练位置超过 30 mm。把台钳摆回 placement_ref.png 的位置，{redo}"); return
        print(f"这一轮有效（{len(zs)} 次记到接触，高度中位数 {med:.0f} mm）。")
    elif cmd == "look":
        rows, n = last_rows(sys.argv[2]), int(sys.argv[3]); R = [rows[i] for i in range(1, n + 1) if i in rows]
        if len(R) < n:
            print("incomplete"); return
        v = sum(int(r["peeled"]) for r in R if r["model"] in V2); p = sum(int(r["peeled"]) for r in R if r["model"] in PLAIN)
        print("continue" if v > p else "stop")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
