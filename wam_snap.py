"""WAM real-robot platform, day 1: camera check, still photos and calibration snapshots on the FR3 workstation.

Runs next to fr3_demo (same venv: pyrealsense2, Pillow, numpy, bamboo). It never commands the arm and never edits config.toml;
it only reads the camera serials, the Bamboo address, the gripper force and the gamepad device from it. Close fr3-camera-rviz / fr3-collect first: a RealSense device has one owner.

  python wam_snap.py check [--seconds 20] [--wrist]      open the front camera at 1920x1080@8 (its only rate at this size) and the top L515 at 960x540@30
                                                         (and the wrist camera at its usual 424x240@60 with --wrist) for N seconds;
                                                         report delivered frame rates and gaps, save one PNG per camera and the
                                                         factory intrinsics -> wam_day1/check_<time>/
  python wam_snap.py snap [--robot]                      keep the cameras open; every Enter saves one full-resolution PNG per camera
                                                         (and with --robot the joint angles and gripper width) ->
                                                         wam_day1/snap_<time>/NNN_*.png, NNN.json ; type q + Enter to stop
                                                         With --robot the gripper also obeys gamepad A / B (close / open, as in fr3-teleop) and
                                                         a + Enter / b + Enter, so step 5 runs by hand guiding without fr3-teleop
                                                         (fr3-teleop must NOT run: its stream keeps the arm stiff).
Options: --config PATH (default: config.toml of fr3_demo, or $FR3_DEMO_CONFIG), --out DIR (default wam_day1), --exposure-us N
(manual exposure; default: leave auto exposure on, only stop it from lowering the frame rate, as fr3_demo does),
--front WxH@F / --top WxH@F (another colour mode, e.g. --front 1280x720@15, if a camera refuses the default one).
Before opening anything it prints every RGB mode each camera offers (also saved in modes.json).
Written 2026-12-07 on the cluster; NOT yet run on the robot hardware."""
import argparse, json, os, sys, threading, time
from datetime import datetime

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10
    import tomli as tomllib

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("mode", choices=("check", "snap"))
ap.add_argument("--config", default=os.environ.get("FR3_DEMO_CONFIG", "config.toml"))
ap.add_argument("--out", default="wam_day1")
ap.add_argument("--seconds", type=float, default=20.0)
ap.add_argument("--wrist", action="store_true", help="also open the wrist camera (tests USB bandwidth with all three)")
ap.add_argument("--robot", action="store_true", help="snap: also read joint angles and gripper width from Bamboo; gamepad A / B (or a / b + Enter) close / open the gripper")
ap.add_argument("--exposure-us", type=float, default=0.0)
ap.add_argument("--front", default="1920x1080@8", help="front camera colour mode WxH@FPS (the D435I offers 1920x1080 only at 8 fps)")
ap.add_argument("--top", default="960x540@30", help="top camera colour mode WxH@FPS")
a = ap.parse_args()


def mode(s):
    wh, f = s.lower().split("@"); w, h = wh.split("x"); return int(w), int(h), int(f)

import pyrealsense2 as rs
from PIL import Image

cfg = tomllib.load(open(a.config, "rb")); cam = cfg["cameras"]
CAMS = {"front": (cam["external_serial"], *mode(a.front)), "top": (cam["external2_serial"], *mode(a.top))}   # defaults = resolutions of the design page, sec. 2
if a.wrist: CAMS["wrist"] = (cam["wrist_serial"], int(cam.get("width", 424)), int(cam.get("height", 240)), int(cam.get("fps", 60)))
ROT = {"front": cam.get("external_rotate_180", False), "top": cam.get("external2_rotate_180", False), "wrist": cam.get("wrist_rotate_180", False)}
for k, (s, *_ ) in CAMS.items():
    if not s: sys.exit(f"config has no serial for the {k} camera")
devs = {d.get_info(rs.camera_info.serial_number): d for d in rs.context().query_devices()}
present = {s: d.get_info(rs.camera_info.name) for s, d in devs.items()}
print("connected RealSense devices:", present)
for k, (s, *_ ) in CAMS.items():
    if s not in present: sys.exit(f"{k} camera {s} is not connected")


def rgb_modes(serial):
    """every (width, height, fps) the colour sensor offers in RGB8, read from the device without opening a stream"""
    out = set()
    for sensor in devs[serial].query_sensors():
        if "RGB" not in sensor.get_info(rs.camera_info.name): continue
        for p in sensor.get_stream_profiles():
            if p.stream_type() == rs.stream.color and p.format() == rs.format.rgb8:
                v = p.as_video_stream_profile(); out.add((v.width(), v.height(), p.fps()))
    return sorted(out, reverse=True)


MODES = {k: rgb_modes(s) for k, (s, *_ ) in CAMS.items()}
for k, m in MODES.items():
    print(f"  {k} ({present[CAMS[k][0]]}) RGB modes: " + ", ".join(f"{w}x{h}@{f}" for w, h, f in m))
    if tuple(CAMS[k][1:]) not in m:
        sys.exit(f"{k} camera does not offer {CAMS[k][1]}x{CAMS[k][2]}@{CAMS[k][3]} in RGB; pick one of the modes above with --{k} WxH@F"
                 if k != "wrist" else f"wrist camera does not offer its config mode {CAMS[k][1]}x{CAMS[k][2]}@{CAMS[k][3]}")


class Cam:
    """one RealSense colour stream; keeps the latest frame and the host arrival time of every frame"""
    def __init__(self, name, serial, w, h, fps):
        self.name, self.lock, self.latest, self.times, self.stop, self.expo = name, threading.Lock(), None, [], False, {}
        self.pipe = rs.pipeline(); c = rs.config(); c.enable_device(serial); c.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        prof = self.pipe.start(c)
        for sensor in prof.get_device().query_sensors():
            if "RGB" not in sensor.get_info(rs.camera_info.name): continue        # only the colour sensor ("RGB Camera")
            try:
                if sensor.supports(rs.option.auto_exposure_priority): sensor.set_option(rs.option.auto_exposure_priority, 0.0)
                if a.exposure_us > 0 and sensor.supports(rs.option.enable_auto_exposure):
                    sensor.set_option(rs.option.enable_auto_exposure, 0.0)
                    if sensor.supports(rs.option.enable_auto_white_balance): sensor.set_option(rs.option.enable_auto_white_balance, 0.0)
                    sensor.set_option(rs.option.exposure, a.exposure_us)     # units: see the printed description below
                if sensor.supports(rs.option.exposure):
                    r = sensor.get_option_range(rs.option.exposure)
                    self.expo = dict(value=sensor.get_option(rs.option.exposure), min=r.min, max=r.max, description=sensor.get_option_description(rs.option.exposure),
                                     auto=sensor.get_option(rs.option.enable_auto_exposure) if sensor.supports(rs.option.enable_auto_exposure) else None)
                    print(f"  {name}: exposure now {self.expo['value']} (range {r.min}-{r.max}; {self.expo['description']})")
            except RuntimeError as e:
                print(f"  {name}: could not set an exposure option: {e}")
        vp = prof.get_stream(rs.stream.color).as_video_stream_profile(); i = vp.get_intrinsics()
        self.intr = dict(serial=serial, device=present[serial], width=i.width, height=i.height, fx=i.fx, fy=i.fy, ppx=i.ppx, ppy=i.ppy, model=str(i.model), coeffs=list(i.coeffs),
                         fps=fps, rotate_180_in_fr3_demo=bool(ROT[name]), exposure_at_start=self.expo, note="factory intrinsics of the colour stream in this mode, image NOT rotated")
        self.th = threading.Thread(target=self.loop, daemon=True); self.th.start()

    def loop(self):
        while not self.stop:
            try: fs = self.pipe.wait_for_frames(2000)
            except RuntimeError: continue
            f = fs.get_color_frame()
            if not f: continue
            t = time.monotonic(); img = np.asanyarray(f.get_data()).copy()
            with self.lock: self.latest = img; self.times.append(t)

    def frame(self):
        with self.lock: return None if self.latest is None else self.latest.copy()

    def close(self):
        self.stop = True; self.th.join(timeout=3); self.pipe.stop()


stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); out = os.path.join(a.out, f"{a.mode}_{stamp}"); os.makedirs(out, exist_ok=True)
json.dump({k: dict(device=present[CAMS[k][0]], serial=CAMS[k][0], rgb_modes=[f"{w}x{h}@{f}" for w, h, f in m]) for k, m in MODES.items()}, open(os.path.join(out, "modes.json"), "w"), indent=1)
cams = {}
try:
    for k, (s, w, h, fps) in CAMS.items(): print(f"opening {k} ({present[s]}, {s}) at {w}x{h}@{fps}"); cams[k] = Cam(k, s, w, h, fps)
    json.dump({k: c.intr for k, c in cams.items()}, open(os.path.join(out, "intrinsics.json"), "w"), indent=1)
    t0 = time.monotonic()
    while any(c.frame() is None for c in cams.values()):
        if time.monotonic() - t0 > 10: sys.exit("no frame within 10 s from: " + ", ".join(k for k, c in cams.items() if c.frame() is None))
        time.sleep(0.05)
    if a.mode == "check":
        for c in cams.values():
            with c.lock: c.times.clear()
        time.sleep(a.seconds); rep = {}
        for k, c in cams.items():
            with c.lock: t = np.array(c.times)
            dt = np.diff(t) if len(t) > 1 else np.array([np.nan]); want = CAMS[k][3]
            rep[k] = dict(mode=f"{CAMS[k][1]}x{CAMS[k][2]}@{want}", frames=int(len(t)), fps=round(len(t) / a.seconds, 2), largest_gap_ms=round(1000 * float(np.nanmax(dt)), 1),
                          gaps_over_2_periods=int((dt > 2.0 / want).sum()), passed=bool(len(t) / a.seconds >= 0.95 * want and (dt > 2.0 / want).sum() == 0))
            Image.fromarray(c.frame()).save(os.path.join(out, f"{k}.png"))
        json.dump(rep, open(os.path.join(out, "check.json"), "w"), indent=1)
        for k, r in rep.items(): print(f"{k}: {r['mode']} delivered {r['fps']} fps, largest gap {r['largest_gap_ms']} ms, gaps > 2 frames {r['gaps_over_2_periods']} -> {'PASS' if r['passed'] else 'FAIL'}")
        print("PASS" if all(r["passed"] for r in rep.values()) else "FAIL", "->", out)
    else:
        robot = None
        if a.robot:
            from bamboo import BambooFrankaClient
            g = cfg.get("gripper", {}); robot = BambooFrankaClient(server_ip=cfg["robot"]["server_ip"], control_port=cfg["robot"]["control_port"], gripper_port=g.get("port", 5559),
                                                                  gripper_type=g.get("type", "robotiq"), enable_gripper=bool(g.get("enabled", True)))
        n = 0; last_q = None; moved = ""; rlock = threading.Lock(); pad = None                      # rlock: the Bamboo client's sockets are shared by the gamepad thread

        def grip(close):
            """close (gamepad A, as fr3-teleop: speed 0.05, force [gripper] close_force) or open (B: speed 0.05, force 0.1) the gripper, blocking"""
            try:
                with rlock:
                    r = robot.close_gripper(speed=0.05, force=float(cfg.get("gripper", {}).get("close_force", 0.8)), blocking=True) if close else robot.open_gripper(speed=0.05, force=0.1, blocking=True)
                print(f"  gripper {'closed' if close else 'opened'}" if r.get("success", False) else f"  gripper command FAILED: {r}")
            except Exception as e:
                print(f"  gripper command FAILED: {e}")

        if robot is not None:
            try:
                from fr3_demo.joystick import LinuxJoystick
                pad = LinuxJoystick(cfg.get("joystick", {}).get("device", "/dev/input/js0")).open()

                def pad_loop():
                    last = pad.snapshot().press_counts
                    while pad is not None:
                        now = pad.snapshot().press_counts
                        if len(now) > 2 and len(last) > 2:
                            if now[2] > last[2]: grip(True)                # A (fr3_demo.teleop.Mapping.close_button)
                            elif now[1] > last[1]: grip(False)             # B (open_button)
                        last = now; time.sleep(0.05)
                threading.Thread(target=pad_loop, daemon=True).start(); print("gamepad: A = close gripper, B = open gripper")
            except Exception as e:
                pad = None; print(f"no gamepad ({e}); a + Enter / b + Enter close / open the gripper")
        print(f"saving to {out}; Enter = save one snapshot, q + Enter = stop" + (", a / b + Enter = close / open the gripper" if robot is not None else ""))
        while True:
            cmd = input().strip().lower()
            if cmd == "q": break
            if cmd in ("a", "b"):
                if robot is None: print("  the gripper needs --robot")
                else: grip(cmd == "a")
                continue
            rec = {"index": n, "time": datetime.now().isoformat(timespec="milliseconds")}
            if robot is not None:                                        # only a snapshot with fresh, still joint angles is saved, so the numbering stays 000-017
                try:                                                     # three reads 0.15 s apart: the first only flushes an old state, the last two must be fresh and equal
                    with rlock:
                        robot.get_joint_states(); time.sleep(0.15); s1 = robot.get_joint_states(); time.sleep(0.15); s2 = robot.get_joint_states(); gs = robot.get_gripper_state()
                except Exception as e:
                    print(f"  NOT saved: could not read the joint angles ({e}). Desk in Execution with FCI on? If it repeats, restart Bamboo, then press Enter again."); continue
                q1, q2 = np.array(s1["qpos"], float), np.array(s2["qpos"], float); t1, t2 = float(s1.get("time_sec", 0.0)), float(s2.get("time_sec", 0.0))
                if t2 <= t1:
                    print(f"  NOT saved: the robot clock did not advance in 0.15 s ({t1:.3f} -> {t2:.3f} s), so Bamboo returns an old state, not the arm's. Restart Bamboo (Desk in Execution, FCI on)."); continue
                if np.abs(q2 - q1).max() > 0.002:
                    print(f"  NOT saved: the joint angles changed by {np.degrees(np.abs(q2 - q1).max()):.2f} deg within 0.15 s (arm still moving, or an old state was just replaced). Press Enter again when the arm is still."); continue
                if last_q is not None and np.abs(q2 - last_q).max() < 0.01:
                    print(f"  NOT saved: the joint angles equal the previous snapshot's (largest change {np.degrees(np.abs(q2 - last_q).max()):.2f} deg): the arm has not moved, or the angles are old. Check Desk is in Execution, then press Enter again."); continue
                moved = "" if last_q is None else f"  (largest joint change since the previous snapshot {np.degrees(np.abs(q2 - last_q).max()):.1f} deg)"
                last_q = q2; rec["qpos"] = q2.tolist(); rec["controller_time"] = t2
                if gs.get("success", False): rec["gripper_width_m"] = float(gs["state"]["width"])
            for k, c in cams.items(): Image.fromarray(c.frame()).save(os.path.join(out, f"{n:03d}_{k}.png"))
            json.dump(rec, open(os.path.join(out, f"{n:03d}.json"), "w"), indent=1)
            print(f"  saved {n:03d}" + (f"  qpos {np.round(rec['qpos'], 3).tolist()}{moved}" if "qpos" in rec else "")); n += 1
        if pad is not None: p, pad = pad, None; p.close()
        if robot is not None and hasattr(robot, "close"): robot.close()
        print(f"{n} snapshots in {out}")
finally:
    for c in cams.values(): c.close()
