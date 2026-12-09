"""WAM real robot: live check for placing the six table patterns (T0-T5, ids 100-105) before they are glued down.
Runs on the robot PC inside fr3_demo (its venv: pyrealsense2, opencv-python-headless >= 4.7, numpy; ROS 2 humble sourced for RViz).
It opens the front camera at 1920x1080@8 (its only rate at this size) and the top camera (L515) at 960x540@30, the resolutions detection will use, finds every
ArUco 5x5 pattern about three times a second and shows both views in the usual RViz camera layout (front -> exterior panel, top ->
exterior 2 panel; the wrist panel stays empty):
  green  = table pattern found, with its number and its short side in pixels (below 21 px = 3 px per cell, detection becomes unreliable)
  red    = table pattern found but inside the yellow outline (= on the workspace)
  yellow = outline through the centres of the blocks it sees (put four blocks on the workspace corners as a reference), blue = blocks
The terminal prints one line per second: for T0-T5 whether the front and the top camera find it, and its size in pixels.
Enter = save full-resolution PNGs + detections to wam_day1/place_<time>/NNN_*; q + Enter = quit. It never commands the robot and never
edits config.toml. Close fr3-camera-rviz / fr3-collect / fr3-pi05-run first: a RealSense has one owner.
  source /opt/ros/humble/setup.bash; source .venv/bin/activate; python wam_place.py [--no-rviz] [--front WxH@F] [--top WxH@F]
Without ROS (or with --no-rviz) the annotated views are written to wam_day1/place_live/front.jpg and top.jpg about once a second instead.
Written 2026-12-07 on the cluster, tested there with simulated cameras only."""
import argparse, json, os, sys, threading, time
from datetime import datetime
import numpy as np
import cv2
try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10
    import tomli as tomllib

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--config", default=os.environ.get("FR3_DEMO_CONFIG", "config.toml"))
ap.add_argument("--out", default="wam_day1")
ap.add_argument("--front", default="1920x1080@8")
ap.add_argument("--top", default="960x540@30")
ap.add_argument("--no-rviz", action="store_true", help="do not publish to RViz; write front.jpg / top.jpg instead")
a = ap.parse_args()

TABLE = {100 + k: f"T{k}" for k in range(6)}
MIN_PX = 21.0                                                      # 7 cells x 3 px: below this ArUco 5x5 detection gets unreliable
cv2.setNumThreads(4)


def mode(s):
    wh, f = s.lower().split("@"); w, h = wh.split("x"); return int(w), int(h), int(f)


def make_detector():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    if hasattr(cv2.aruco, "ArucoDetector"):
        p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(d, p); return lambda g: det.detectMarkers(g)[:2]
    p = cv2.aruco.DetectorParameters_create(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)[:2]


import pyrealsense2 as rs

cfg = tomllib.load(open(a.config, "rb")); cam = cfg["cameras"]
CAMS = {"front": (cam["external_serial"], *mode(a.front)), "top": (cam["external2_serial"], *mode(a.top))}
ROT = {"front": bool(cam.get("external_rotate_180", False)), "top": bool(cam.get("external2_rotate_180", False))}
devs = {d.get_info(rs.camera_info.serial_number): d for d in rs.context().query_devices()}
for k, (s, w, h, f) in CAMS.items():
    if s not in devs: sys.exit(f"{k} camera {s} is not connected (connected: {list(devs)})")
    offered = set()
    for sensor in devs[s].query_sensors():
        if "RGB" not in sensor.get_info(rs.camera_info.name): continue
        for p in sensor.get_stream_profiles():
            if p.stream_type() == rs.stream.color and p.format() == rs.format.rgb8:
                v = p.as_video_stream_profile(); offered.add((v.width(), v.height(), p.fps()))
    if (w, h, f) not in offered:
        sys.exit(f"{k} camera does not offer {w}x{h}@{f} in RGB; offered: " + ", ".join(f"{x}x{y}@{z}" for x, y, z in sorted(offered, reverse=True)))


class Cam:
    """one RealSense colour stream; keeps only the latest frame"""
    def __init__(self, serial, w, h, fps):
        self.lock, self.latest, self.stop = threading.Lock(), None, False
        self.pipe = rs.pipeline(); c = rs.config(); c.enable_device(serial); c.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps); self.pipe.start(c)
        self.th = threading.Thread(target=self.loop, daemon=True); self.th.start()

    def loop(self):
        while not self.stop:
            try: f = self.pipe.wait_for_frames(2000).get_color_frame()
            except RuntimeError: continue
            if f:
                img = np.asanyarray(f.get_data()).copy()
                with self.lock: self.latest = img

    def frame(self):
        with self.lock: return None if self.latest is None else self.latest.copy()

    def close(self):
        self.stop = True; self.th.join(timeout=3); self.pipe.stop()


def analyse(img, detect):
    """detections of one raw frame: table patterns (id -> corners, short side px) and blocks (block -> centre)"""
    corners, ids = detect(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    table, blocks = {}, {}
    for c, i in zip([] if ids is None else corners, [] if ids is None else ids.ravel()):
        q = c.reshape(4, 2).astype(np.float64); i = int(i)
        side = float(min(np.linalg.norm(q[j] - q[(j + 1) % 4]) for j in range(4)))
        if i in TABLE: table[i] = dict(corners=q, px=side)
        elif i < 96: blocks.setdefault(i // 6, []).append(q.mean(0))
    blocks = {b: np.mean(v, 0) for b, v in blocks.items()}
    hull = cv2.convexHull(np.array(list(blocks.values()), np.float32)).reshape(-1, 2) if len(blocks) >= 3 else None
    for t in table.values():
        t["inside"] = hull is not None and cv2.pointPolygonTest(hull.astype(np.float32), tuple(map(float, t["corners"].mean(0))), False) >= 0
    return table, blocks, hull


def view(img, table, blocks, hull, rot, width):
    """annotated display image, rotated as fr3_demo shows it, scaled to the given width"""
    h, w = img.shape[:2]; s = width / w
    def tr(p):
        p = np.asarray(p, np.float64).reshape(-1, 2).copy()
        if rot: p = np.stack([w - 1 - p[:, 0], h - 1 - p[:, 1]], 1)
        return p * s
    out = np.ascontiguousarray(np.rot90(img, 2) if rot else img); out = cv2.resize(out, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    if hull is not None: cv2.polylines(out, [np.round(tr(hull)).astype(np.int32)], True, (255, 220, 0), 2, cv2.LINE_AA)
    for b, c in blocks.items():
        p = tuple(np.round(tr(c)[0]).astype(int)); cv2.circle(out, p, 5, (60, 120, 255), -1); cv2.putText(out, f"B{b:02d}", (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 120, 255), 1, cv2.LINE_AA)
    for i, t in table.items():
        col = (255, 40, 40) if t["inside"] or t["px"] < MIN_PX else (40, 220, 40); q = np.round(tr(t["corners"])).astype(np.int32)
        cv2.polylines(out, [q], True, col, 3, cv2.LINE_AA)
        txt = f"{TABLE[i]} {t['px']:.0f}px" + (" ON WORKSPACE" if t["inside"] else "") + (" SMALL" if t["px"] < MIN_PX else "")
        org = (int(q[:, 0].min()), max(14, int(q[:, 1].min()) - 8))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    miss = [TABLE[i] for i in TABLE if i not in table]
    if miss: cv2.putText(out, "not found: " + " ".join(miss), (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 40, 40), 2, cv2.LINE_AA)
    return out


class Publisher:
    """annotated views into the RViz camera layout of fr3_demo; falls back to JPEG files without ROS"""
    def __init__(self, use_ros, live_dir):
        self.ros, self.dir, self.rviz = None, live_dir, None
        if use_ros:
            try:
                import rclpy
                from rclpy.qos import qos_profile_sensor_data
                from sensor_msgs.msg import Image
                from fr3_demo.preview import PREVIEW_TOPICS, image_message, start_rviz
                if not rclpy.ok(): rclpy.init(args=None)
                node = rclpy.create_node("wam_place_preview")
                pubs = {k: (node.create_publisher(Image, PREVIEW_TOPICS[t][0], qos_profile_sensor_data), PREVIEW_TOPICS[t][1])
                        for k, t in (("front", "exterior_image_left"), ("top", "exterior_image_2_left"))}
                self.ros = (rclpy, node, Image, pubs, image_message); self.rviz = start_rviz()
            except Exception as e:                       # noqa: BLE001 - the JPEG fallback still works
                print(f"RViz preview unavailable ({e}); writing {live_dir}/front.jpg and top.jpg instead")
        if self.ros is None: os.makedirs(live_dir, exist_ok=True)

    def show(self, views):
        if self.ros is not None:
            rclpy, node, Image, pubs, image_message = self.ros
            for k, v in views.items(): pubs[k][0].publish(image_message(Image, node, v, pubs[k][1]))
        else:
            for k, v in views.items():
                tmp = os.path.join(self.dir, f".{k}.jpg"); cv2.imwrite(tmp, cv2.cvtColor(v, cv2.COLOR_RGB2BGR)); os.replace(tmp, os.path.join(self.dir, f"{k}.jpg"))

    def close(self):
        if self.rviz is not None:
            from fr3_demo.preview import stop_rviz; stop_rviz(self.rviz)
        if self.ros is not None:
            rclpy, node = self.ros[:2]; node.destroy_node()
            if rclpy.ok(): rclpy.shutdown()


stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); snap_dir = os.path.join(a.out, f"place_{stamp}")
detect = make_detector(); cams, pub, cmds, n_snap = {}, None, [], 0
def reader():
    for line in sys.stdin: cmds.append(line.strip().lower())
    cmds.append("q")
threading.Thread(target=reader, daemon=True).start()
try:
    for k, (s, w, h, f) in CAMS.items(): print(f"opening {k} ({s}) at {w}x{h}@{f}"); cams[k] = Cam(s, w, h, f)
    t0 = time.monotonic()
    while any(c.frame() is None for c in cams.values()):
        if time.monotonic() - t0 > 10: sys.exit("no frame within 10 s from: " + ", ".join(k for k, c in cams.items() if c.frame() is None))
        time.sleep(0.05)
    pub = Publisher(not a.no_rviz, os.path.join(a.out, "place_live")); last_print = 0.0
    print("running: Enter = save a snapshot, q + Enter = quit")
    while True:
        t_loop = time.monotonic(); frames = {k: c.frame() for k, c in cams.items()}; res = {k: analyse(v, detect) for k, v in frames.items()}
        pub.show({k: view(frames[k], *res[k], ROT[k], 960) for k in frames})
        if time.monotonic() - last_print >= 1.0:
            last_print = time.monotonic(); parts = []
            for i, name in TABLE.items():
                st = []
                for k in ("front", "top"):
                    t = res[k][0].get(i); st.append("--" if t is None else f"{t['px']:.0f}" + ("!" if t["inside"] or t["px"] < MIN_PX else ""))
                parts.append(f"{name} {st[0]:>4}/{st[1]:<4}")
            ok = all(i in res[k][0] and res[k][0][i]["px"] >= MIN_PX and not res[k][0][i]["inside"] for i in TABLE for k in ("front", "top"))
            print("front/top px: " + " ".join(parts) + f" | blocks front {len(res['front'][1])} top {len(res['top'][1])} | " + ("ALL OK" if ok else "not yet"), flush=True)
        while cmds:
            c = cmds.pop(0)
            if c == "q": raise KeyboardInterrupt
            os.makedirs(snap_dir, exist_ok=True); rec = {"index": n_snap, "time": datetime.now().isoformat(timespec="milliseconds"), "rotate_180_in_fr3_demo": ROT}
            for k, img in frames.items():
                cv2.imwrite(os.path.join(snap_dir, f"{n_snap:03d}_{k}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                tab, blk, _ = res[k]; rec[k] = dict(table={TABLE[i]: dict(px=t["px"], inside=bool(t["inside"]), corners=t["corners"].tolist()) for i, t in tab.items()},
                                                   blocks={f"B{b:02d}": v.tolist() for b, v in blk.items()})
            json.dump(rec, open(os.path.join(snap_dir, f"{n_snap:03d}.json"), "w"), indent=1); print(f"  saved {snap_dir}/{n_snap:03d}_*", flush=True); n_snap += 1
        time.sleep(max(0.02, 0.2 - (time.monotonic() - t_loop)))      # at most 5 views per second: enough to place by hand
except KeyboardInterrupt:
    pass
finally:
    for c in cams.values(): c.close()
    if pub is not None: pub.close()
    print(f"{n_snap} snapshots" + (f" in {snap_dir}" if n_snap else ""))
