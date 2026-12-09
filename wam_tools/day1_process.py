#!/usr/bin/env python3
"""WAM real robot, day 1: process one wam_snap.py snap folder (NNN_front.png, NNN_top.png, intrinsics.json) WITHOUT a robot calibration.

Per snapshot and camera: detect the ArUco 5x5 markers (block faces id 6b+f, table patterns id 100-105; detector settings of tag_probe2.py);
undistort the corners with the factory intrinsics; fit the table plane to the table patterns the camera sees (one plane, every pattern its own
position and yaw on it, all corners by least squares). A camera's table frame: z = plane normal towards the camera, origin = mean centre of
its patterns. With >= 2 patterns seen by both cameras, both camera poses and all pattern positions are refitted jointly in the top camera's table
frame (one plane; joint_fit); otherwise the top camera alone (or the front alone) in its own table frame.
Per block, from the measured sticker corners (sticker_map_20261207.json; --nominal = printed geometry) of every detected face:
  start   planar pose of its largest marker, both IPPE solutions -> up face and yaw
  free z  least squares over (x, y, z, yaw) -> height above the pattern plane
  level   the deployment estimator of tag_probe2.py: z fixed at z0 + S/2 + level * S, level 0..4, smallest cost wins; if it reprojects worse
          than 2.5 px (rms), all compatible up faces and four yaws are tried
  z0 = height of the surface under the blocks relative to the pattern plane (a board under the patterns makes it negative): median over
  all blocks whose free z is within 20 mm of S/2.
Metrics per snapshot: patterns seen per camera, plane rms, fusion residual; faces detected vs faces that face the camera (> 15 deg, inside
the image, not touching another block; occlusion NOT modelled, so pyramids and the arm undercount); wrong ids; nearest pair at one level
(touching pair: |d - 50 mm|); stacks; front-only vs top-only xy difference; free-z minus level height.
Writes OUT/summary.json and OUT/NNN_<cam>.jpg (detections green, blocks blue with B<id> L<level>).
usage: python day1_process.py SNAP_DIR [--out DIR] [--map JSON | --nominal] [--truth truth.json]   (rs15 env or any python with cv2 + scipy)"""
import argparse, glob, json, os, sys
import numpy as np, cv2
from scipy.optimize import least_squares
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); import tagspec as TS
S = TS.S; NLEV = 5; TABLE_IDS = TS.TABLE_IDS; NORM = [TS.FACES[f][0] for f in range(6)]; OPP = {0: 1, 1: 0, 2: 4, 4: 2, 3: 5, 5: 3}

ap = argparse.ArgumentParser(); ap.add_argument("snap"); ap.add_argument("--out"); ap.add_argument("--map", default=f"{D}/sticker_map_20261207.json")
ap.add_argument("--nominal", action="store_true"); ap.add_argument("--truth"); ap.add_argument("--nblocks", type=int, default=8)
ap.add_argument("--table-mm", type=float, default=1000 * TS.TABLE_MARKER_M, help="black square of the table patterns as printed (nominal 70.0)")
ap.add_argument("--block-scale", type=float, default=1.0, help="printed size / nominal for the block stickers (marker and its offsets)"); a = ap.parse_args()
OUT = a.out or os.path.join(a.snap.rstrip("/") + "_processed"); os.makedirs(OUT, exist_ok=True)
SMAP = {} if a.nominal else json.load(open(a.map))["stickers"]


def corners(b, f):
    k = f"B{b:02d}-F{f}"; c = np.array(SMAP[k]["corners_block_m"], float) if k in SMAP else TS.marker_corners(f)
    n = NORM[f]; return c if a.block_scale == 1.0 else (c - np.outer(c @ n, n)) * a.block_scale + np.outer(c @ n, n)


det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TS.DICT), cv2.aruco.DetectorParameters()); par = det.getDetectorParameters()
par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; par.minMarkerPerimeterRate = 0.01; par.adaptiveThreshWinSizeMax = 43; det.setDetectorParameters(par)
VALID = set(range(6 * a.nblocks)) | set(TABLE_IDS)


class Cam:
    def __init__(self, name, c):
        self.name, self.W, self.H = name, int(c["width"]), int(c["height"]); self.K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1.0]])
        self.co = np.array(c.get("coeffs", [0] * 5), float); self.model = str(c.get("model", "")).lower(); self.rot = bool(c.get("rotate_180_in_fr3_demo", False))

    def undistort(self, uv):
        """detected (distorted) pixels -> ideal pinhole pixels with the same K"""
        if np.abs(self.co).max() < 1e-12: return uv
        if "inverse_brown" in self.model:                       # librealsense: these coefficients map distorted -> undistorted (as in rs2_deproject_pixel_to_point)
            x = (uv[:, 0] - self.K[0, 2]) / self.K[0, 0]; y = (uv[:, 1] - self.K[1, 2]) / self.K[1, 1]; c = self.co; r2 = x * x + y * y; f = 1 + c[0] * r2 + c[1] * r2 ** 2 + c[4] * r2 ** 3
            ux = x * f + 2 * c[2] * x * y + c[3] * (r2 + 2 * x * x); uy = y * f + 2 * c[3] * x * y + c[2] * (r2 + 2 * y * y)
            return np.stack([ux * self.K[0, 0] + self.K[0, 2], uy * self.K[1, 1] + self.K[1, 2]], 1)
        return cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), self.K, self.co[:5], P=self.K).reshape(-1, 2)


def proj(Xw, K, R, t):
    Xc = Xw @ R.T + t; uv = Xc @ K.T; return uv[:, :2] / uv[:, 2:3]


def Rz(y):
    c, s = np.cos(y), np.sin(y); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Rxy(p, q):
    return cv2.Rodrigues(np.array([p, q, 0.0]))[0]


SQ = lambda L: np.array([[-L / 2, L / 2, 0], [L / 2, L / 2, 0], [L / 2, -L / 2, 0], [-L / 2, -L / 2, 0]], float)
TSQ = SQ(a.table_mm / 1000)


def table_fit(found, cam):
    """-> dict(R, t: table frame -> camera, X_cam = R X + t; pats: id -> (x, y, yaw) in the table frame; rms px) or None"""
    ks = [m for m in TABLE_IDS if m in found]
    if not ks: return None
    sols = {}
    for m in ks:
        _, rvs, tvs, errs = cv2.solvePnPGeneric(TSQ, found[m], cam.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        sols[m] = sorted([(float(e), cv2.Rodrigues(rv)[0], tv.ravel()) for rv, tv, e in zip(rvs, tvs, np.ravel(errs))], key=lambda s: s[0])
    big = max(ks, key=lambda m: cv2.contourArea(found[m].astype(np.float32))); n0 = sols[big][0][1][:, 2]
    pick = {m: max(sols[m], key=lambda s: s[1][:, 2] @ n0) for m in ks}
    n0 = np.mean([pick[m][1][:, 2] for m in ks], 0); n0 /= np.linalg.norm(n0); o0 = np.mean([pick[m][2] for m in ks], 0)
    ex = np.array([1.0, 0, 0]) - n0[0] * n0; ex /= np.linalg.norm(ex); M0 = np.stack([ex, np.cross(n0, ex), n0], 1)
    x0 = [0.0, 0.0, 0.0]
    for m in ks:
        d = M0.T @ (pick[m][2] - o0); xa = M0.T @ pick[m][1][:, 0]; x0 += [d[0], d[1], np.arctan2(xa[1], xa[0])]

    def build(q):
        M = M0 @ Rxy(q[0], q[1]); o = o0 + M[:, 2] * q[2]; return M, o

    def resid(q):
        M, o = build(q); r = []
        for i, m in enumerate(ks):
            x, y, yw = q[3 + 3 * i: 6 + 3 * i]; r.append((proj(TSQ @ Rz(yw).T + [x, y, 0], cam.K, M, o) - found[m]).ravel())
        return np.concatenate(r)
    sol = least_squares(resid, np.array(x0, float)); M, o = build(sol.x)
    pats = {m: tuple(sol.x[3 + 3 * i: 6 + 3 * i]) for i, m in enumerate(ks)}
    c = np.mean([[p[0], p[1]] for p in pats.values()], 0); o = o + M @ [c[0], c[1], 0]; pats = {m: (p[0] - c[0], p[1] - c[1], p[2]) for m, p in pats.items()}
    return dict(R=M, t=o, pats=pats, rms=float(np.sqrt(np.mean(sol.fun ** 2))), n=len(ks))


def rigid2(A, B):
    """R2, t2 with B ~ R2 A + t2 (2-D)"""
    ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); R2 = (U @ Vt).T
    if np.linalg.det(R2) < 0: Vt[-1] *= -1; R2 = (U @ Vt).T
    return R2, cb - R2 @ ca


def joint_fit(s):
    """both cameras and every pattern in one frame (the top camera's table frame): one plane z = 0, each pattern (x, y, yaw), each camera a
    free pose, all corners of both cameras by least squares; the most-seen common pattern is held at its start (gauge)"""
    tf, tt = s["tab"]["front"], s["tab"]["top"]; com = sorted(set(tf["pats"]) & set(tt["pats"]))
    A = np.array([tt["pats"][m][:2] for m in com]); B = np.array([tf["pats"][m][:2] for m in com]); R2, t2 = rigid2(A, B)
    R3 = np.eye(3); R3[:2, :2] = R2; T3 = np.array([t2[0], t2[1], 0.0]); dyaw = np.arctan2(R2[1, 0], R2[0, 0])
    pats = {m: np.array(p, float) for m, p in tt["pats"].items()}
    for m, p in tf["pats"].items():
        if m not in pats: q = R2.T @ (np.array(p[:2]) - t2); pats[m] = np.array([q[0], q[1], p[2] - dyaw])
    pose0 = {"top": (tt["R"], tt["t"]), "front": (tf["R"] @ R3, tf["R"] @ T3 + tf["t"])}; fixed = com[0]; free_ids = [m for m in sorted(pats) if m != fixed]
    x0 = np.concatenate([np.concatenate([cv2.Rodrigues(pose0[k][0])[0].ravel(), pose0[k][1]]) for k in ("top", "front")] + [pats[m] for m in free_ids])

    def unpack(q):
        P = {k: (cv2.Rodrigues(q[6 * i: 6 * i + 3])[0], q[6 * i + 3: 6 * i + 6]) for i, k in enumerate(("top", "front"))}
        Q = {fixed: pats[fixed]}; Q.update({m: q[12 + 3 * i: 15 + 3 * i] for i, m in enumerate(free_ids)}); return P, Q

    def resid(q, per=False):
        P, Q = unpack(q); r = {}
        for k in ("top", "front"):
            R, t = P[k]; r[k] = np.concatenate([(proj(TSQ @ Rz(Q[m][2]).T + [Q[m][0], Q[m][1], 0], CAMS[k].K, R, t) - s["found"][k][m]).ravel() for m in sorted(s["tab"][k]["pats"])])
        return r if per else np.concatenate([r["top"], r["front"]])
    sol = least_squares(resid, x0); P, Q = unpack(sol.x); r = resid(sol.x, True)
    shift = {m: round(1000 * float(np.linalg.norm(Q[m][:2] - pats[m][:2])), 2) for m in pats}
    return P, {m: tuple(v) for m, v in Q.items()}, dict(common=[m - 100 for m in com], rms_px={k: round(float(np.sqrt(np.mean(v ** 2))), 3) for k, v in r.items()},
                                                      moved_from_top_only_mm={f"T{m - 100}": v for m, v in shift.items()})


def estimate(obs, b, z0=None):
    """obs: list of (face, uv (4,2), K, R, t). z0 None -> free z; else level search. -> dict(xy, z, yaw, up, level, rms)"""
    C = [corners(b, f) for f in range(6)]

    def resid(q, u, z=None):
        x, y, zz, yaw = (q[0], q[1], q[2], q[3]) if z is None else (q[0], q[1], z, q[2]); Rb = TS.rest_R(u, yaw)
        return np.concatenate([(proj(C[f] @ Rb.T + [x, y, zz], K, R, t) - uv).ravel() for f, uv, K, R, t in obs])
    f, uv, K, R, t = max(obs, key=lambda o: cv2.contourArea(o[1].astype(np.float32))); starts = []
    _, rvs, tvs, _ = cv2.solvePnPGeneric(C[f], uv, K, None, flags=cv2.SOLVEPNP_IPPE)
    for rv, tv in zip(rvs, tvs):
        Rw = R.T @ cv2.Rodrigues(rv)[0]; pw = R.T @ (tv.ravel() - t); u = int(np.argmax([(Rw @ nf)[2] for nf in NORM])); Q = Rw @ TS.face_frame(u)
        starts.append((u, pw, np.arctan2(Q[1, 0], Q[0, 0])))

    def run(cands):
        best = None
        for u, pw, yaw in cands:
            if z0 is None:
                r = least_squares(resid, [pw[0], pw[1], pw[2], yaw], args=(u,), loss="soft_l1", f_scale=1.0); res = (r.cost, None, u, r.x[:2], r.x[2], r.x[3], r.fun)
            else:
                res = None
                for lev in range(NLEV):
                    r = least_squares(resid, [pw[0], pw[1], yaw], args=(u, z0 + S / 2 + lev * S), loss="soft_l1", f_scale=1.0)
                    if res is None or r.cost < res[0]: res = (r.cost, lev, u, r.x[:2], z0 + S / 2 + lev * S, r.x[2], r.fun)
            if best is None or res[0] < best[0]: best = res
        return best
    best = run(starts); rms = float(np.sqrt(np.mean(best[6] ** 2)))
    if rms > 2.5:
        seen = {o[0] for o in obs}; pw, yaw = starts[0][1], starts[0][2]
        alt = run([(u, pw, yaw + k * np.pi / 2) for u in range(6) if OPP[u] not in seen for k in range(4)])
        if alt[0] < best[0]: best = alt; rms = float(np.sqrt(np.mean(best[6] ** 2)))
    _, lev, u, xy, z, yaw, _ = best; return dict(xy=np.array(xy), z=float(z), yaw=float(yaw), up=int(u), level=lev, rms=rms)


def facing(est, b, others, K, R, t, W, H):
    """faces of block b that face the camera (> 15 deg), lie inside the image and do not touch another block"""
    Rb = TS.rest_R(est["up"], est["yaw"]); p = np.array([*est["xy"], est["z"]]); cam_c = -R.T @ t; out = []
    for f in range(6):
        nw = Rb @ NORM[f]; fc = p + nw * S / 2; v = cam_c - fc
        if nw @ v / np.linalg.norm(v) < np.sin(np.radians(15)): continue
        if any(np.linalg.norm(q - (p + nw * S)) < 0.6 * S for q in others): continue
        uv = proj(corners(b, f) @ Rb.T + p, K, R, t)
        if (uv[:, 0] > 2).all() and (uv[:, 0] < W - 3).all() and (uv[:, 1] > 2).all() and (uv[:, 1] < H - 3).all(): out.append(f)
    return out


EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
BOXC = np.array([[(i >> 2 & 1) - 0.5, (i >> 1 & 1) - 0.5, (i & 1) - 0.5] for i in range(8)]) * S


def draw(img, cam, raw, est, R, t, path):
    v = img.copy(); labels = []
    for m, c in raw.items():
        cv2.polylines(v, [c.astype(np.int32)], True, (0, 200, 0) if m in VALID else (0, 0, 255), 2); labels.append((f"T{m - 100}" if m >= 100 else f"{m}", c.mean(0), (0, 160, 0)))
    for b, e in est.items():
        if R is None: break
        X = BOXC @ TS.rest_R(e["up"], e["yaw"]).T + [*e["xy"], e["z"]]; uv = proj(X, cam.K, R, t)
        for i, j in EDGES: cv2.line(v, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[j]).astype(int)), (255, 80, 0), 2)
        labels.append((f"B{b:02d} L{e['level']}", uv.mean(0) + [0, -10], (255, 80, 0)))
    if cam.rot:
        v = cv2.rotate(v, cv2.ROTATE_180); labels = [(s, np.array([cam.W - 1, cam.H - 1]) - p, c) for s, p, c in labels]
    sc = 1.0 if cam.W <= 1280 else 0.5
    for s, p, c in labels: cv2.putText(v, s, tuple(np.round(p).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 / sc * 0.8, c, 2, cv2.LINE_AA)
    if sc != 1.0: v = cv2.resize(v, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, v, [cv2.IMWRITE_JPEG_QUALITY, 88])


intr = json.load(open(os.path.join(a.snap, "intrinsics.json"))); CAMS = {k: Cam(k, c) for k, c in intr.items() if k in ("front", "top")}
idx = sorted({os.path.basename(p)[:3] for k in CAMS for p in glob.glob(os.path.join(a.snap, f"[0-9][0-9][0-9]_{k}.png"))})
truth = json.load(open(a.truth)) if a.truth else None
print(f"{a.snap}: {len(idx)} snapshots, cameras " + ", ".join(f"{k} {c.W}x{c.H} model={c.model} coeffs={np.round(c.co, 4).tolist()}" for k, c in CAMS.items()))
print("sticker corners:", "nominal (printed)" if a.nominal else os.path.basename(a.map) + f" ({len(SMAP)} stickers; blocks without an entry use nominal)")

# pass 1: detections, table frames, fusion, free-z estimates
SNAPS = {}
for n in idx:
    s = dict(img={}, raw={}, found={}, tab={}, wrong={})
    for k, cam in CAMS.items():
        p = os.path.join(a.snap, f"{n}_{k}.png")
        if not os.path.exists(p): continue
        img = cv2.imread(p); s["img"][k] = img; cs, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        raw = {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(cs, ids.ravel())} if ids is not None else {}
        s["raw"][k] = raw; s["wrong"][k] = sorted(m for m in raw if m not in VALID); s["found"][k] = {m: cam.undistort(c) for m, c in raw.items() if m in VALID}
        s["tab"][k] = table_fit(s["found"][k], cam)
    s["pose"] = {}; s["fusion"] = None; s["pats"] = None
    tf, tt = s["tab"].get("front"), s["tab"].get("top")
    if tf and tt and len(set(tf["pats"]) & set(tt["pats"])) >= 2:
        s["pose"], s["pats"], s["fusion"] = joint_fit(s)
    else:
        for k in ("top", "front"):
            if s["tab"].get(k): s["pose"][k] = (s["tab"][k]["R"], s["tab"][k]["t"]); s["pats"] = s["tab"][k]["pats"]; break
    SNAPS[n] = s


def obs_of(s, b, cams):
    out = []
    for k in cams:
        if k not in s["pose"]: continue
        R, t = s["pose"][k]
        for f in range(6):
            if 6 * b + f in s["found"].get(k, {}): out.append((f, s["found"][k][6 * b + f], CAMS[k].K, R, t))
    return out


free = []
for n, s in SNAPS.items():
    s["blocks"] = sorted({m // 6 for k in s["found"] for m in s["found"][k] if m < 6 * a.nblocks})
    use = [k for k in ("front", "top") if k in s["pose"]]
    s["use"] = use; s["free"] = {}
    for b in s["blocks"]:
        o = obs_of(s, b, use)
        if o: s["free"][b] = estimate(o, b); free.append(s["free"][b]["z"] - S / 2)
z0 = float(np.median([z for z in free if abs(z) < 0.020])) if any(abs(z) < 0.020 for z in free) else 0.0
print(f"z0 (surface under the blocks relative to the pattern plane) = {1000 * z0:+.2f} mm from {sum(abs(z) < 0.020 for z in free)} blocks at level 0")

# pass 2: level estimator, per-camera estimates, metrics
summary = dict(snap=a.snap, z0_mm=1000 * z0, nominal=a.nominal, cameras={k: dict(W=c.W, H=c.H, model=c.model, coeffs=c.co.tolist()) for k, c in CAMS.items()}, snapshots={})
print("\n| snap | patterns front / top | plane rms px f / t | joint fit rms px t / f | blocks | faces det / facing: front, top | wrong ids | levels | nearest pair (mm) | front vs top xy (mm, max) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n, s in SNAPS.items():
    est = {}
    for b in s["blocks"]:
        o = obs_of(s, b, s["use"])
        if o: est[b] = estimate(o, b, z0); est[b]["free_dz_mm"] = 1000 * (s["free"][b]["z"] - est[b]["z"]); est[b]["n_obs"] = len(o)
    single = {}
    for k in s["pose"]:
        single[k] = {b: estimate(o, b, z0) for b in s["blocks"] for o in [obs_of(s, b, [k])] if o}
    fvt = [1000 * np.linalg.norm(single["top"][b]["xy"] - single["front"][b]["xy"]) for b in set(single.get("top", {})) & set(single.get("front", {}))] if len(single) == 2 else []
    centres = {b: np.array([*e["xy"], e["z"]]) for b, e in est.items()}; det_vs = {}
    for k in ("front", "top"):
        if k not in s["pose"]: continue
        R, t = s["pose"][k]; nf = nd = 0
        for b, e in est.items():
            fc = facing(e, b, [c for bb, c in centres.items() if bb != b], CAMS[k].K, R, t, CAMS[k].W, CAMS[k].H); nf += len(fc); nd += sum(6 * b + f in s["found"][k] for f in fc)
        det_vs[k] = (nd, nf)
    pairs = []
    bl = sorted(est)
    for i in range(len(bl)):
        for j in range(i + 1, len(bl)):
            if est[bl[i]]["level"] == est[bl[j]]["level"]: pairs.append((1000 * np.linalg.norm(est[bl[i]]["xy"] - est[bl[j]]["xy"]), bl[i], bl[j]))
    pairs.sort(); stacks = []
    for b in sorted(est, key=lambda b: est[b]["level"]):
        for st in stacks:
            if np.linalg.norm(est[st[-1]]["xy"] - est[b]["xy"]) < 0.025 and est[b]["level"] == est[st[-1]]["level"] + 1: st.append(b); break
        else: stacks.append([b])
    tall = [st for st in stacks if len(st) > 1]
    pat = lambda k: "".join(str(m - 100) for m in sorted(s["tab"][k]["pats"])) if s["tab"].get(k) else "-"
    levs = "".join(str(est[b]["level"]) for b in sorted(est))
    print(f"| {n} | {pat('front')} / {pat('top')} | {s['tab']['front']['rms'] if s['tab'].get('front') else float('nan'):.2f} / {s['tab']['top']['rms'] if s['tab'].get('top') else float('nan'):.2f} | "
          f"{s['fusion']['rms_px'] if s['fusion'] else 'no fusion'} | {len(est)} | " + ", ".join(f"{k} {d}/{f}" for k, (d, f) in det_vs.items()) +
          f" | {sum(len(w) for w in s['wrong'].values())} | {levs} | " + (f"{pairs[0][0]:.1f} (B{pairs[0][1]:02d}-B{pairs[0][2]:02d})" if pairs else "-") + " | " + (f"{max(fvt):.1f}" if fvt else "-") + " |")
    if tall: print("    stacks (bottom -> top): " + "; ".join(" < ".join(f"B{b:02d}" for b in st) for st in tall))
    bad = [f"B{b:02d} rms {e['rms']:.1f} px" for b, e in est.items() if e["rms"] > 2.5]
    if bad: print("    poor fits: " + ", ".join(bad))
    rec = dict(patterns={k: sorted(m - 100 for m in s["tab"][k]["pats"]) if s["tab"].get(k) else [] for k in CAMS},
               pattern_xy_mm={f"T{m - 100}": [round(1000 * v, 1) for v in p[:2]] for m, p in (s["pats"] or {}).items()},
               plane_rms_px={k: s["tab"][k]["rms"] for k in CAMS if s["tab"].get(k)},
               camera_centre_mm={k: [round(1000 * float(v), 1) for v in -R.T @ t] for k, (R, t) in s["pose"].items()}, fusion=s["fusion"], used=s["use"], wrong_ids=s["wrong"],
               marker_short_side_px={k: {str(m): round(float(min(np.linalg.norm(c - np.roll(c, 1, 0), axis=1))), 1) for m, c in s["raw"][k].items()} for k in s["raw"]},
               faces_detected_vs_facing={k: list(v) for k, v in det_vs.items()}, front_vs_top_xy_mm=[round(x, 2) for x in fvt],
               blocks={f"B{b:02d}": dict(xy_mm=[round(1000 * v, 1) for v in e["xy"]], level=e["level"], up=f"F{e['up']}", yaw_deg=round(float(np.degrees(e["yaw"])), 1), rms_px=round(e["rms"], 2),
                                         free_dz_mm=round(e["free_dz_mm"], 1), n_faces=e["n_obs"]) for b, e in est.items()},
               nearest_pairs_mm=[(round(d, 2), f"B{i:02d}", f"B{j:02d}") for d, i, j in pairs[:3]], stacks=[[f"B{b:02d}" for b in st] for st in tall])
    if truth and n in truth:
        T = {int(b): np.array(p) for b, p in truth[n]["blocks"].items()}; com = [b for b in est if b in T]
        if com:
            rec["truth"] = dict(levels_right=sum(est[b]["level"] == int(round((T[b][2] - S / 2) / S)) for b in com), n=len(com))
            if len(com) >= 2:
                R2, t2 = rigid2(np.array([est[b]["xy"] for b in com]), np.array([T[b][:2] for b in com])); err = [1000 * np.linalg.norm(R2 @ est[b]["xy"] + t2 - T[b][:2]) for b in com]
                rec["truth"]["xy_err_mm_after_2d_fit"] = dict(median=round(float(np.median(err)), 2), max=round(float(max(err)), 2))
                tp = [(1000 * np.linalg.norm(T[i][:2] - T[j][:2]), d) for d, i, j in pairs[:1] if i in T and j in T]
                if tp: rec["truth"]["nearest_pair_true_vs_est_mm"] = [round(tp[0][0], 2), round(tp[0][1], 2)]
            print(f"    truth: levels {rec['truth']['levels_right']}/{len(com)}, " + ", ".join(f"{k} {v}" for k, v in rec["truth"].items() if k not in ("levels_right", "n")))
    summary["snapshots"][n] = rec
    for k, cam in CAMS.items():
        if k in s["img"]: draw(s["img"][k], cam, s["raw"][k], est, *(s["pose"].get(k) or (None, None)), os.path.join(OUT, f"{n}_{k}.jpg"))
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"\n-> {OUT}/summary.json and annotated images")
