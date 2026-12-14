#!/usr/bin/env python3
"""Keyboard stand-in for the controller in the re-grip step (2026-12-14: no controller at the robot).

    python3 fr3_train/peel3/kb_regrip.py        keys, each followed by Enter:
        o   open the gripper     (controller B)      hold the peeler by its handle first: it drops
        c   close the gripper    (controller A)
        h   home the arm         (controller Start)  hands off the arm; Ctrl+C stops the motion
        q   quit

It makes the calls the controller buttons make: BambooRobot.open_gripper / close_gripper with the closing force
fr3-teleop uses (0.8), and the homing fr3-pi05-run performs before every run (stream_home to HOME_JOINTS at up to
0.20 rad/s, watchdog 250 ms, under the [contact] limits of config.toml). The arm moves on 'h' only.
There is no key for lifting the knife (controller LB): when a run ends with the knife on or in the lemon, hold the
peeler, open the gripper, take the peeler out by hand, and home the empty arm.
Not run on the robot before 2026-12-14: first use with a hand on the E-stop and nothing near the knife.
--mock prints the calls and connects to nothing (dry run away from the robot).
"""
import argparse
import signal
import sys
import threading

SERVER_IP, CONTROL_PORT, GRIPPER_PORT, GRIPPER_TYPE, GRIPPER_FORCE = "172.16.0.20", 5555, 5559, "robotiq", 0.8  # fr3-teleop / fr3-pi05-run defaults
WATCHDOG_MS, MAX_JOINT_SPEED, MAX_JOINT_ACCELERATION, HOME_SPEED, HOME_TIMEOUT, STREAM_HZ = 250, 0.20, 1.0, 0.20, 15.0, 30.0  # fr3-pi05-run defaults


class MockRobot:
    def open_gripper(self): print("   [mock] open_gripper")
    def close_gripper(self): print("   [mock] close_gripper")
    def gripper_position(self): return 0.79
    def close(self): pass


def home(robot, mock: bool) -> bool:
    """The homing fr3-pi05-run performs before a run. Returns False when it was stopped."""
    if mock:
        print("   [mock] start_stream, stream_home(HOME_JOINTS, 0.20 rad/s), stop_stream"); return True
    from fr3_demo.settings import contact_limits, default_config_path, load_config
    from fr3_demo.teleop import HOME_JOINTS, stream_home
    limits = contact_limits(load_config(default_config_path()))
    stopped = threading.Event(); previous = signal.signal(signal.SIGINT, lambda *_: stopped.set())
    applied = robot.apply_contact_limits(limits) if limits is not None else None
    ok = False
    try:
        robot.start_stream(WATCHDOG_MS, MAX_JOINT_SPEED, MAX_JOINT_ACCELERATION)
        try:
            stream_home(robot, HOME_JOINTS, min(HOME_SPEED, MAX_JOINT_SPEED), HOME_TIMEOUT, STREAM_HZ, stop_requested=stopped.is_set)
            ok = not stopped.is_set()
        except InterruptedError:
            ok = False
        finally:
            robot.stop_stream()
    finally:
        if applied is not None:
            robot.clear_contact_limits()
        signal.signal(signal.SIGINT, previous)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true"); args = parser.parse_args()
    if args.mock:
        robot = MockRobot()
    else:
        from fr3_demo.teleop import BambooRobot
        robot = BambooRobot(SERVER_IP, CONTROL_PORT, GRIPPER_PORT, GRIPPER_TYPE, True, GRIPPER_FORCE)
    print("键盘重夹（今天没有控制器）。每个键后面按回车：")
    print("   o = 打开夹爪（先握住削皮器手柄，它会掉下来）   c = 合上夹爪   h = 回零位（手离开机械臂，Ctrl+C 可中止）   q = 结束")
    print("   刀已经离开柠檬：h → 握住削皮器 → o → 按 placement_ref.png 最右列摆好 → c → q")
    print("   刀还在柠檬上或柠檬里：握住削皮器 → o → 用手把削皮器取出来 → h → 摆好 → c → q")
    closed_at_home = False; homed = False
    try:
        while True:
            key = input("o / c / h / q: ").strip().lower()
            if key == "o":
                if input("   握住削皮器手柄了吗？握住了输入 y: ").strip().lower() != "y":
                    print("   没有打开。"); continue
                robot.open_gripper(); closed_at_home = False; print("   夹爪已打开。")
            elif key == "c":
                robot.close_gripper(); closed_at_home = homed; print("   夹爪已合上。松手，轻轻晃一下削皮器，不应该动。")
            elif key == "h":
                if input("   手离开机械臂、刀周围没有东西了吗？是的话输入 y: ").strip().lower() != "y":
                    print("   没有回零。"); continue
                print("   正在回零位 ..."); homed = home(robot, args.mock); closed_at_home = False
                print("   已回到零位。" if homed else "   回零被中止，机械臂停在当前位置；处理好以后再按 h。")
            elif key == "q":
                if not closed_at_home:
                    print("   还不能结束：要先回零位（h），再在零位合上夹爪（c），夹持检查才有效。确实要退出按 Ctrl+C。"); continue
                return 0
            else:
                print("   只认 o、c、h、q。")
    finally:
        robot.close()


if __name__ == "__main__":
    sys.exit(main())
