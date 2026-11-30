"""peel-v3 robot PC (2026-11-30): is the peeler held as in the 11-21 collection? trial.sh runs this before every
raised trial, after the re-grip. Exit 0 = pass; anything else = re-grip (or fix what it says) and run trial.sh again.

    python3 fr3_train/peel3/gripcheck.py                 measure now (arm at home, nothing touching the knife)
    python3 fr3_train/peel3/gripcheck.py --image X.jpg   judge a saved GelSight picture (no robot, not logged)

It reads the GelSight only (median of 5 frames) and the arm's joints; it never moves the robot or the gripper.
The resting marker grid is compared with grip_reference.jpg (11-21, episode_000054 frame 0: the first frame of a
training replay, at home, right after a re-grip) as a twist (deg) and a shift of the grid centre (px). It passes
inside the range of all 74 start frames of 11-21 (README): twist -3.0..+0.3 deg, x -6.9..+8.9 px, y -4.6..+1.0 px.

Take it at home (Menu in fr3-teleop, then Back so the GelSight is free): the reference is at home, and the gel
picture also depends on how gravity pulls the peeler, so a picture away from home is not judged.

The fit is deterministic: a random-sampling fit (RANSAC) flipped between two answers 1.4 deg apart from one frame
to the next. Here matching is redone around the fitted grid each round, so a turned grid still matches its edge
markers; frame-to-frame noise is ~0.02 deg and ~0.03 px. Every measurement is appended to
trials/peel_v3/gripcheck.csv, its picture to trials/peel_v3/logs/gripcheck_<time>.jpg.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REFERENCE = HERE / "grip_reference.jpg"
LOG = REPO / "trials" / "peel_v3" / "gripcheck.csv"
PICTURES = REPO / "trials" / "peel_v3" / "logs"
RANGE = {"twist": (-3.0, 0.3), "x": (-6.9, 8.9), "y": (-4.6, 1.0)}  # README: all 74 start frames of 11-21
HOME_TOLERANCE_RAD = 0.05
MIN_MARKERS = 30  # of 70; fewer and the grid cannot be measured (good grips keep 58-68 on one fitted grid)


def markers(gray: np.ndarray) -> np.ndarray:
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    _, _, stats, centres = cv2.connectedComponentsWithStats(bw)
    return np.array([c for c, a in zip(centres[1:], stats[1:, cv2.CC_STAT_AREA]) if 15 < a < 200])


def grid_change(reference: np.ndarray, image: np.ndarray) -> tuple[float, float, float, int]:
    """Shift x, shift y (px, of the grid centre) and twist (deg) taking the reference grid onto the image's grid,
    and how many markers follow that one grid."""

    ref, cur = markers(reference), markers(image)
    if len(ref) < 3 or len(cur) < 3:
        return math.nan, math.nan, math.nan, 0
    w_all, z_all = ref[:, 0] + 1j * ref[:, 1], cur[:, 0] + 1j * cur[:, 1]
    a, b = 1.0 + 0j, 0j  # image = a * reference + b: a carries the twist (and scale), b the shift
    keep = np.zeros(0, bool)
    for limit in (12.0, 6.0, 4.0, 3.0):  # the grid moves less than half its 23 px spacing between grips
        distance = np.abs((a * w_all + b)[:, None] - z_all[None])
        nearest = distance.argmin(1)
        matched = distance[np.arange(len(w_all)), nearest] < limit
        w, z = w_all[matched], z_all[nearest[matched]]
        keep = np.ones(len(w), bool)
        for _ in range(2):  # least squares, then drop markers that do not follow the grid
            if keep.sum() < 3:
                return math.nan, math.nan, math.nan, int(keep.sum())
            wm, zm = w[keep].mean(), z[keep].mean()
            a = np.sum(np.conj(w[keep] - wm) * (z[keep] - zm)) / np.sum(np.abs(w[keep] - wm) ** 2)
            b = zm - a * wm
            residual = np.abs(a * w + b - z)
            keep = residual < max(1.5, 3.0 * float(np.median(residual)))
    centre = w_all.mean()
    shift = a * centre + b - centre
    return float(shift.real), float(shift.imag), math.degrees(float(np.angle(a))), int(keep.sum())


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"读不到图片 {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def capture(frames: int = 5) -> list[np.ndarray]:
    """RGB GelSight frames, as GelSightCamera hands them out (the recorder saved the reference from the same)."""

    from fr3_demo.settings import default_config_path, load_config
    from fr3_demo.tactile import GelSightCamera

    tactile = load_config(default_config_path()).get("tactile", {})
    camera = GelSightCamera(
        device=tactile.get("device") or None,
        width=int(tactile.get("width", 320)),
        height=int(tactile.get("height", 240)),
        rotate_180=bool(tactile.get("rotate_180", False)),
    )
    try:
        camera.start()
    except RuntimeError as error:
        raise SystemExit(f"打不开 GelSight（{error}）。先退出 fr3-teleop（按 Back）。") from error
    try:
        time.sleep(1.0)
        images, last = [], -1
        deadline = time.monotonic() + 5.0
        while len(images) < frames and time.monotonic() < deadline:
            frame = camera.latest(1.0)
            if frame is not None and frame.frame_number != last:
                last = frame.frame_number
                images.append(frame.image.copy())
            time.sleep(0.1)
    finally:
        camera.close()
    if not images:
        raise SystemExit("没有收到 GelSight 画面。")
    return images


def home_deviation() -> float:
    """Largest joint distance from the home pose (rad), read from Bamboo."""

    from fr3_demo.settings import default_config_path, load_config
    from fr3_demo.teleop import HOME_JOINTS, BambooRobot

    config = load_config(default_config_path())
    gripper = config.get("gripper", {})
    robot = BambooRobot(
        config["robot"]["server_ip"],
        int(config["robot"]["control_port"]),
        int(gripper.get("port", 5559)),
        str(gripper.get("type", "robotiq")),
        False,
    )
    try:
        q = np.asarray(robot.state()["qpos"], dtype=float)
    finally:
        robot.close()
    return float(np.abs(q - HOME_JOINTS).max())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, help="judge this saved GelSight picture instead (no robot, not logged)")
    args = parser.parse_args()

    reference = read_gray(REFERENCE)
    deviation = math.nan
    if args.image is not None:
        rgb = [cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)]
    else:
        try:
            deviation = home_deviation()
        except Exception as error:  # noqa: BLE001 - reported, and the check fails closed
            print(f"夹持检查：读不到机械臂关节（{error}），不判。", file=sys.stderr)
            return 3
        if deviation > HOME_TOLERANCE_RAD:
            print(
                f"夹持检查：机械臂不在零位（差 {deviation:.2f} rad）。在 fr3-teleop 里按 Menu 回零位、再按 Back，"
                "然后重新运行 trial.sh。参考帧是在零位拍的，不在零位不判。",
                file=sys.stderr,
            )
            return 3
        rgb = capture()

    rows = np.array([grid_change(reference, cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)) for image in rgb])
    x, y, twist, count = (float(v) for v in np.nanmedian(rows, axis=0))
    count = int(count)
    problems = []
    if not count >= MIN_MARKERS:
        problems.append(f"只有 {count} 个标记点能对上，量不准（刀碰到东西了？凝胶坏了？）")
    else:
        for name, value, unit, label in (
            ("twist", twist, "°", "扭转"),
            ("x", x, " px", "平移 x"),
            ("y", y, " px", "平移 y"),
        ):
            low, high = RANGE[name]
            if not low <= value <= high:
                problems.append(f"{label} {value:+.1f}{unit} 超出 11-21 范围（{low:+.1f}..{high:+.1f}{unit}）")
    verdict = "fail" if problems else "pass"
    print(
        f"夹持检查：扭转 {twist:+.2f}°，平移 x {x:+.1f} px，y {y:+.1f} px（{count}/70 个标记点）"
        f" → {'通过' if verdict == 'pass' else '不通过：' + '；'.join(problems)}"
    )

    if args.image is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        PICTURES.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(PICTURES / f"gripcheck_{stamp}.jpg"), cv2.cvtColor(rgb[len(rgb) // 2], cv2.COLOR_RGB2BGR))
        new = not LOG.exists()
        with LOG.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["time", "verdict", "twist_deg", "shift_x_px", "shift_y_px", "markers", "home_dev_rad"])
            writer.writerow([stamp, verdict, f"{twist:.2f}", f"{x:.2f}", f"{y:.2f}", count, f"{deviation:.3f}"])
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
