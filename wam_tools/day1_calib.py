#!/usr/bin/env python3
"""WAM real robot, checklist step 5: both cameras' poses in the FR3 base frame and the held block's pose in the flange frame, from the
snapshots of `wam_snap.py snap --robot` (NNN_front.png, NNN_top.png, NNN.json with qpos, intrinsics.json).

Model: a corner c of a detected sticker of the held block (measured sticker map) is seen by camera k in snapshot i at
    proj(K_k, R_k (F_i X c) + t_k)        F_i = FR3 flange pose from qpos (fr3_demo's kinematics), X = block -> flange, (R_k, t_k) = base -> camera k.
Unknowns: (R_k, t_k) for front and top, X: 18 numbers. All corners of all snapshots by robust least squares (soft L1, 1 px).
Start: per camera, the block's pose in the camera from each snapshot with >= 2 faces (SQPnP); block centre in the flange frame and the camera
pose by alternating Kabsch / linear least squares; X's rotation as the chordal mean.
Reported: residuals per snapshot and camera; parameter standard deviations from the Jacobian (sigma from the residuals), in particular the block
offset along the tool axis, which is not observable when the tool points straight down in every snapshot (it moves with a vertical shift of
both cameras); per-camera leave-one-out error: refit without snapshot i, then locate the block from that camera alone with its fitted pose and
compare with F_i X (mm); table height from the snapshots where the block touches the table (--touch): lowest block corner, base z.
usage: python day1_calib.py SNAP_DIR [--use 0-14] [--touch 12,13,14] [--out DIR] [--truth truth.json] [--nominal] [--no-loo]"""
import argparse, json, os, sys
import numpy as np, cv2
from scipy.optimize import least_squares
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import day1_common as C
S = C.S

ap = argparse.ArgumentParser(); ap.add_argument("snap"); ap.add_argument("--out"); ap.add_argument("--block", type=int, default=0); ap.add_argument("--use", default="all")
ap.add_argument("--touch", default="12,13,14"); ap.add_argument("--truth"); ap.add_argument("--nominal", action="store_true"); ap.add_argument("--no-loo", action="store_true")
ap.add_argument("--map"); a = ap.parse_args()
OUT = a.out or a.snap.rstrip("/") + "_calib"; os.makedirs(OUT, exist_ok=True)
CAMS = C.load_cams(a.snap); KS = [k for k in ("front", "top") if k in CAMS]; det = C.detector(); corners = C.sticker_corners(C.load_map(a.map, a.nominal)); b = a.block
CB = {f: corners(b, f) for f in range(6)}


def rng_list(s, n_max):
    if s == "all": return list(range(n_max))
    out = []
    for part in s.split(","):
        lo, _, hi = part.partition("-"); out += list(range(int(lo), int(hi or lo) + 1))
    return out


idx = sorted(int(f[:3]) for f in os.listdir(a.snap) if f.endswith(".json") and f[:3].isdigit())
use = [i for i in rng_list(a.use, max(idx) + 1) if i in idx]; touch = [i for i in rng_list(a.touch, max(idx) + 1) if i in use] if a.touch else []
SN = {}
for i in use:
    rec = json.load(open(os.path.join(a.snap, f"{i:03d}.json")))
    if "qpos" not in rec: print(f"{i:03d}: no qpos, skipped"); continue
    F = C.FK(np.array(rec["qpos"])); obs = {}
    for k in KS:
        p = os.path.join(a.snap, f"{i:03d}_{k}.png")
        if not os.path.exists(p): continue
        img, raw, und = C.detect(det, p, CAMS[k]); obs[k] = {m - 6 * b: und[m] for m in und if 6 * b <= m < 6 * b + 6}
        obs[k + "_other"] = sorted(m for m in und if not 6 * b <= m < 6 * b + 6)
    SN[i] = dict(F=F, obs=obs, gripper=rec.get("gripper_width_m"))
print(f"{a.snap}: {len(SN)} snapshots with qpos; faces of B{b:02d} per snapshot (front / top): " + " ".join(f"{i:03d}:{len(s['obs'].get('front', {}))}/{len(s['obs'].get('top', {}))}" for i, s in SN.items()))


def Rv(r): return cv2.Rodrigues(np.asarray(r, float))[0]
def rv(R): return cv2.Rodrigues(np.asarray(R, float))[0].ravel()


def kabsch(A, B):
    """R, t with B ~ R A + t"""
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T; return R, cb - R @ ca


def pnp_block(o, K):
    """block -> camera from >= 2 faces"""
    fs = sorted(o); obj = np.concatenate([CB[f] for f in fs]); img = np.concatenate([o[f] for f in fs])
    ok, r, t = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok: return None
    r, t = cv2.solvePnPRefineLM(obj, img, K, None, r, t); e = np.sqrt(np.mean((cv2.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2) - img) ** 2))
    return Rv(r), t.ravel(), float(e)


def initial():
    xs, Ys, RXs = [], {}, []
    for k in KS:
        pairs = []
        for i, s in SN.items():
            o = s["obs"].get(k, {})
            if len(o) >= 2:
                r = pnp_block(o, CAMS[k].K)
                if r and r[2] < 3.0: pairs.append((i, *r))
        if len(pairs) < 4: print(f"init {k}: only {len(pairs)} snapshots with >= 2 faces"); continue
        x = np.array([0, 0, 0.16])
        for _ in range(50):
            A = np.array([SN[i]["F"][:3, 3] + SN[i]["F"][:3, :3] @ x for i, *_ in pairs]); B = np.array([t for _, _, t, _ in pairs]); R, t = kabsch(A, B)
            M = np.zeros((3 * len(pairs), 6)); y = np.zeros(3 * len(pairs))
            for j, (i, _, tb, _) in enumerate(pairs): M[3 * j: 3 * j + 3, :3] = R @ SN[i]["F"][:3, :3]; M[3 * j: 3 * j + 3, 3:] = np.eye(3); y[3 * j: 3 * j + 3] = tb - R @ SN[i]["F"][:3, 3]
            sol = np.linalg.solve(M.T @ M + 1e-6 * np.eye(6), M.T @ y + 1e-6 * np.r_[x, t]); x = sol[:3]
        Ys[k] = (R, sol[3:]); xs.append(x); RXs += [SN[i]["F"][:3, :3].T @ R.T @ Rb for i, Rb, _, _ in pairs]
    if not Ys: sys.exit("no camera has >= 4 snapshots showing >= 2 faces of the block: cannot start")
    U, _, Vt = np.linalg.svd(sum(RXs)); RX = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt; x = np.mean(xs, 0)
    for k in KS:
        if k in Ys: continue                                   # a camera that mostly sees one face: PnP on the block corners placed by the others' start
        obj, img = [], []
        for i, s in SN.items():
            F = s["F"]
            for f, uv in s["obs"].get(k, {}).items(): obj.append((CB[f] @ RX.T + x) @ F[:3, :3].T + F[:3, 3]); img.append(uv)
        if len(obj) < 2: sys.exit(f"camera {k}: block seen in {len(obj)} faces only")
        obj, img = np.concatenate(obj), np.concatenate(img); ok, r, t = cv2.solvePnP(obj, img, CAMS[k].K, None, flags=cv2.SOLVEPNP_SQPNP)
        r, t = cv2.solvePnPRefineLM(obj, img, CAMS[k].K, None, r, t); Ys[k] = (Rv(r), t.ravel()); print(f"init {k}: from {len(obj) // 4} faces placed by the other camera")
    return Ys, RX, x


def unpack(p):
    cams = {k: (Rv(p[6 * j: 6 * j + 3]), p[6 * j + 3: 6 * j + 6]) for j, k in enumerate(KS)}; n = 6 * len(KS); return cams, Rv(p[n: n + 3]), p[n + 3: n + 6]


def residuals(p, snaps):
    cams, RX, tX = unpack(p); r = []
    for i in snaps:
        F = SN[i]["F"]
        for k in KS:
            R, t = cams[k]
            for f, uv in SN[i]["obs"].get(k, {}).items(): r.append((C.proj((CB[f] @ RX.T + tX) @ F[:3, :3].T + F[:3, 3], CAMS[k].K, R, t) - uv).ravel())
    return np.concatenate(r)


def fit(p0, snaps):
    return least_squares(residuals, p0, args=(snaps,), loss="soft_l1", f_scale=1.0, x_scale="jac")


def locate(k, o, R, t, Rb0, pb0, fix_z=False):
    """block pose in the base frame from camera k alone (fixed camera pose), start at (Rb0, pb0); fix_z: height held at pb0's (as the
    deployment estimator holds it at the level height), x, y and orientation free"""
    def res(q):
        p = np.r_[q[3:5], pb0[2]] if fix_z else q[3:]; Rb = Rv(q[:3]) @ Rb0; return np.concatenate([(C.proj(CB[f] @ Rb.T + p, CAMS[k].K, R, t) - uv).ravel() for f, uv in o.items()])
    s = least_squares(res, np.r_[0, 0, 0, pb0[:2] if fix_z else pb0], loss="soft_l1", f_scale=1.0)
    return (np.r_[s.x[3:5], pb0[2]] if fix_z else s.x[3:]), float(np.sqrt(np.mean(s.fun ** 2)))


Ys, RX0, x0 = initial()
p0 = np.concatenate([np.r_[rv(Ys[k][0]), Ys[k][1]] for k in KS] + [rv(RX0), x0]); snaps = sorted(SN)
sol = fit(p0, snaps); cams, RX, tX = unpack(sol.x)
n_res = len(sol.fun); sig = float(np.sqrt(np.sum(sol.fun ** 2) / max(1, n_res - len(sol.x))))
J = sol.jac; cov = sig ** 2 * np.linalg.pinv(J.T @ J)


def derived(p):
    cams, RX, tX = unpack(p); return np.concatenate([-R.T @ t for R, t in cams.values()] + [tX])


Jd = np.array([(derived(sol.x + e) - derived(sol.x - e)) / 2e-6 for e in np.eye(len(sol.x)) * 1e-6]).T; covd = Jd @ cov @ Jd.T; sd = np.sqrt(np.diag(covd)) * 1000
tool_sd = float(np.sqrt(np.array([0, 0, 1.0]) @ covd[-3:, -3:] @ np.array([0, 0, 1.0])) * 1000)
print(f"\nfit: {n_res // 2} corner observations, rms {np.sqrt(np.mean(sol.fun ** 2)):.3f} px (sigma {sig:.3f})")
for j, k in enumerate(KS):
    R, t = cams[k]; c = -R.T @ t; print(f"  {k}: centre in base {np.round(1000 * c, 1).tolist()} mm (sd {np.round(sd[3 * j: 3 * j + 3], 1).tolist()}), optical axis {np.round(R[2], 3).tolist()}")
print(f"  block centre in flange frame {np.round(1000 * tX, 1).tolist()} mm (sd {np.round(sd[-3:], 1).tolist()}); along the tool axis sd {tool_sd:.1f} mm")
w, V = np.linalg.eigh(J.T @ J); print(f"  J^T J condition {w[-1] / max(w[0], 1e-30):.3g}; weakest direction (params: cams rv,t ..., X rv,t): {np.round(V[:, 0], 2).tolist()}")

rows = []
for i in snaps:
    s = SN[i]; F = s["F"]; row = dict(i=i, faces={k: len(s["obs"].get(k, {})) for k in KS}, res_px={}, loo_mm={}, block_bottom_mm=None)
    r = residuals(sol.x, [i])
    off = 0
    for k in KS:
        n = 8 * len(s["obs"].get(k, {})); row["res_px"][k] = round(float(np.sqrt(np.mean(r[off: off + n] ** 2))), 2) if n else None; off += n
    Xb = (C.BOXC @ RX.T + tX) @ F[:3, :3].T + F[:3, 3]; row["block_bottom_mm"] = round(1000 * float(Xb[:, 2].min()), 1); rows.append(row)
if not a.no_loo:
    for row in rows:
        i = row["i"]; others = [j for j in snaps if j != i]; s2 = fit(sol.x, others); cams2, RX2, tX2 = unpack(s2.x); F = SN[i]["F"]; Rb0 = F[:3, :3] @ RX2; pb0 = F[:3, :3] @ tX2 + F[:3, 3]
        for k in KS:
            o = SN[i]["obs"].get(k, {})
            if o:
                pe, rms = locate(k, o, *cams2[k], Rb0, pb0); row["loo_mm"][k] = [round(1000 * float(v), 1) for v in pe - pb0]
                pe, rms = locate(k, o, *cams2[k], Rb0, pb0, fix_z=True); row.setdefault("loo_xy_known_z_mm", {})[k] = [round(1000 * float(v), 1) for v in (pe - pb0)[:2]]
print("\n| snap | faces f / t | residual px f / t | block bottom z mm | leave-one-out x-y error at known height, front mm | top mm |\n|---|---|---|---|---|---|")
for row in rows:
    lo = row["loo_mm"]; xy = row.get("loo_xy_known_z_mm", {}); worst = max([float(np.hypot(*v)) for v in xy.values()] or [0.0])
    print(f"| {row['i']:03d} | {row['faces'].get('front', 0)} / {row['faces'].get('top', 0)} | {row['res_px'].get('front')} / {row['res_px'].get('top')} | {row['block_bottom_mm']} | "
          f"{xy.get('front', '-')} | {xy.get('top', '-')} |" + ("  <-- over 5 mm: block slipped or arm not still? retake" if worst > 5 else ""))
for k in KS:
    e = [np.linalg.norm(r["loo_mm"][k]) for r in rows if k in r["loo_mm"]]; e2 = [np.linalg.norm(r["loo_xy_known_z_mm"][k]) for r in rows if k in r.get("loo_xy_known_z_mm", {})]
    if e: print(f"leave-one-out |error| {k}: free 3-D median {np.median(e):.1f} mm, max {max(e):.1f}; x-y at the known height median {np.median(e2):.1f} mm, max {max(e2):.1f} ({len(e)} snapshots)")
if touch: tz = [r["block_bottom_mm"] for r in rows if r["i"] in touch]; print(f"table height from touching snapshots {touch}: {tz} mm (mean {np.mean(tz):.1f}); valid only if the tool-axis offset is pinned (sd above)")
res = dict(snap=a.snap, used=snaps, rms_px=float(np.sqrt(np.mean(sol.fun ** 2))), cameras={k: dict(R_base_to_cam=cams[k][0].tolist(), t_base_to_cam=cams[k][1].tolist(), centre_base_m=(-cams[k][0].T @ cams[k][1]).tolist(),
           centre_sd_mm=sd[3 * j: 3 * j + 3].tolist()) for j, k in enumerate(KS)}, block_in_flange=dict(R=RX.tolist(), t=tX.tolist(), t_sd_mm=sd[-3:].tolist(), tool_axis_sd_mm=tool_sd), rows=rows, touch=touch)
if a.truth:
    T = json.load(open(a.truth)); out = {}
    for k in KS:
        Rt, tt = np.array(T["cams"][k]["R"]), np.array(T["cams"][k]["t"]); R, t = cams[k]
        out[k] = dict(centre_err_mm=np.round(1000 * ((-R.T @ t) - (-Rt.T @ tt)), 2).tolist(), rot_err_deg=round(float(np.degrees(np.linalg.norm(rv(R @ Rt.T)))), 3))
    out["X_t_err_mm"] = np.round(1000 * (tX - np.array(T["X_t"])), 2).tolist(); out["X_rot_err_deg"] = round(float(np.degrees(np.linalg.norm(rv(RX @ np.array(T["X_R"]).T)))), 3)
    print("truth:", out); res["truth"] = out
json.dump(res, open(os.path.join(OUT, "calib.json"), "w"), indent=1); print(f"-> {OUT}/calib.json")
