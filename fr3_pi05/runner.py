"""Run pi0.5 DROID inference and guarded execution on Bamboo/FR3."""

from __future__ import annotations

import argparse
import logging
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from fr3_demo.cameras import RealSensePair
from fr3_demo.contact import describe_contact_limits
from fr3_demo.joystick import LinuxJoystick
from fr3_demo.kinematics import WorkspaceBounds, forward_kinematics
from fr3_demo.settings import default_config_path, load_config, pi05_defaults
from fr3_demo.teleop import HOME_JOINTS, BambooRobot, Mapping, stream_home
from fr3_pi05.faults import PourDetector
from fr3_pi05.policy import (
    DROID_CONTROL_HZ,
    WINE_HISTORY_OFFSETS,
    InferenceResult,
    InferenceWorker,
    ProprioHistory,
    SafetyViolation,
    build_droid_observation,
    predict_joint_path,
    safe_joint_velocity,
)
from fr3_pi05.autoscore import AutoStop
from fr3_pi05.raw_force import RawForceSampler
from fr3_pi05.touch_override import MODES as TOUCH_OVERRIDE_MODES, TouchOverride, TouchSnippet
from fr3_pi05.trials import RolloutLogger

LOG = logging.getLogger("fr3_pi05")
WINE_ACTION_HORIZON = 16
# Checkpoints trained on fr3_demo recordings at 15 Hz with the 0/45/75 proprio history, 16-step chunks executed
# open loop, and the arm held still while the gripper moves (both the wine and the blue-cup demonstrations do).
HISTORY_CHECKPOINTS = ("wine_hybrid", "bc2f_force", "peel_force")
# Profiles whose server rebuilds the force window from the raw ~1 kHz arm stream.
RAW_FORCE_CHECKPOINTS = ("bc2f_force", "peel_force")
# Profiles that read the GelSight marker summary (fr3_demo.gel.GelMonitor) as observation/tactile.
TACTILE_CHECKPOINTS = ("peel_force",)


class WineHistorySampler:
    """Sample Bamboo proprioception at the demonstration collector's rate."""

    def __init__(self, control_hz: float) -> None:
        self.history = ProprioHistory()
        self.period = 1.0 / control_hz
        self.next_sample = time.monotonic()

    def sample_due(self, robot: BambooRobot, gripper: GripperWorker) -> bool:
        now = time.monotonic()
        if now < self.next_sample:
            return False
        _, q = _state(robot)
        self.history.append(q, gripper.position)
        self.next_sample += self.period
        if self.next_sample < now - self.period:
            self.next_sample = now + self.period
        return True

    def append_control_sample(self, q: np.ndarray, gripper_position: float, now: float) -> None:
        self.history.append(q, gripper_position)
        self.next_sample += self.period
        if self.next_sample < now - self.period:
            self.next_sample = now + self.period

    def fill(self, robot: BambooRobot, gripper: GripperWorker, stopped: threading.Event) -> None:
        duration = max(WINE_HISTORY_OFFSETS) * self.period
        print(
            f"Collecting wine proprio history at {1.0 / self.period:.1f} Hz "
            f"for {duration:.1f} s ({self.history.required_samples} samples)..."
        )
        while not self.history.ready:
            if stopped.is_set():
                raise RuntimeError("Stopped while collecting initial wine proprio history")
            if self.sample_due(robot, gripper):
                continue
            stopped.wait(min(0.02, max(0.0, self.next_sample - time.monotonic())))
        print("Wine proprio history ready: joints=21, gripper=3, offsets=[0, 45, 75].")


class GripperWorker:
    """Own the blocking Bamboo gripper calls without starving arm streaming."""

    def __init__(self, robot: BambooRobot, enabled: bool, threshold: float = 0.9) -> None:
        self._robot = robot
        self._enabled = enabled
        self._threshold = threshold
        self._position = 0.0
        self._desired: float | None = None
        self._moving = False
        self._error: Exception | None = None
        self._lock = threading.Lock()
        self._commands: queue.Queue[float | None] = queue.Queue(maxsize=1)
        self._ready = threading.Event()
        # Called around each blocking gripper command (the GelSight guard
        # suspends itself during one and re-zeroes after it).
        self.before_command: Callable[[], None] | None = None
        self.after_command: Callable[[], None] | None = None
        self._thread: threading.Thread | None = None
        if enabled:
            self._thread = threading.Thread(target=self._loop, name="bamboo-gripper", daemon=True)
            self._thread.start()
        else:
            self._ready.set()

    def _loop(self) -> None:
        try:
            with self._lock:
                self._position = self._robot.gripper_position()
                self._desired = 1.0 if self._position > 0.5 else 0.0
        except Exception as error:  # noqa: BLE001 - preserve Bamboo client errors for the control thread
            self._error = error
        finally:
            self._ready.set()
        while self._error is None:
            command = self._commands.get()
            if command is None:
                return
            try:
                if self.before_command is not None:
                    self.before_command()
                if command > 0.5:
                    self._robot.open_gripper()
                    observed = self._robot.gripper_position()
                else:
                    self._robot.close_gripper()
                    observed = self._robot.gripper_position()
                if self.after_command is not None:
                    self.after_command()
                with self._lock:
                    self._position = observed
                    self._moving = False
            except Exception as error:  # noqa: BLE001 - preserve Bamboo client errors for the control thread
                self._error = error
                with self._lock:
                    self._moving = False
                return

    def wait_ready(self, timeout: float = 10.0) -> None:
        if not self._ready.wait(timeout):
            raise RuntimeError("Timed out reading the Bamboo gripper state")
        self.check()

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Bamboo gripper failed: {self._error}") from self._error

    @property
    def position(self) -> float:
        self.check()
        with self._lock:
            return self._position

    @property
    def moving(self) -> bool:
        self.check()
        with self._lock:
            return self._moving

    def command(self, desired: float) -> bool:
        if not self._enabled:
            return False
        binary = 1.0 if desired > self._threshold else 0.0
        with self._lock:
            if binary == self._desired:
                return False
            self._desired = binary
            self._moving = True
        try:
            self._commands.put_nowait(binary)
        except queue.Full:
            try:
                self._commands.get_nowait()
            except queue.Empty:
                pass
            self._commands.put_nowait(binary)
        return True

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self._commands.put_nowait(None)
        except queue.Full:
            try:
                self._commands.get_nowait()
            except queue.Empty:
                pass
            self._commands.put_nowait(None)
        self._thread.join(timeout=2.0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Physical Intelligence pi0.5 DROID inference with two RealSense cameras and Bamboo FR3."
    )
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--prompt", help="language instruction; prompted interactively when omitted")
    parser.add_argument("--transport", choices=("zmq", "websocket"), default="zmq")
    parser.add_argument(
        "--checkpoint",
        choices=("pi05_droid", "custom_droid", "wine_hybrid", "bc2f_force", "peel_force"),
        default="pi05_droid",
    )
    parser.add_argument("--policy-host", default="10.38.32.253")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument(
        "--zmq-mode",
        choices=("connect", "bind"),
        default="connect",
        help="connect to the GPU, or bind locally and let the GPU connect through a reverse route",
    )
    parser.add_argument("--zmq-bind-host", default="0.0.0.0")
    parser.add_argument("--server-ip", default="172.16.0.20", help="Bamboo controller host")
    parser.add_argument("--control-port", type=int, default=5555)
    parser.add_argument("--gripper-port", type=int, default=5559)
    parser.add_argument("--gripper-type", choices=("robotiq", "franka"), default="robotiq")
    parser.add_argument("--gripper-force", type=float, default=0.8, help="normalized closing force from 0.0 to 1.0")
    parser.add_argument("--no-gripper", action="store_true")
    parser.add_argument("--external-camera-serial")
    parser.add_argument("--wrist-camera-serial")
    parser.add_argument("--external2-camera-serial", help="optional second exterior RealSense")
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--external2-camera-fps", type=int, default=30)
    parser.add_argument("--external2-camera-width", type=int, default=960)
    parser.add_argument("--external2-camera-height", type=int, default=540)
    parser.add_argument(
        "--external-rotate-180",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="rotate exterior_image_left before RViz and policy inference",
    )
    parser.add_argument(
        "--wrist-rotate-180",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="rotate wrist_image before RViz and policy inference",
    )
    parser.add_argument(
        "--external2-rotate-180",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="rotate exterior_image_2_left before RViz and policy inference",
    )
    parser.add_argument("--joystick", default="/dev/input/js0", help="Back button is the software abort")
    parser.add_argument(
        "--require-joystick",
        action="store_true",
        help="refuse execution when the optional Back-button abort joystick is unavailable",
    )
    parser.add_argument("--control-hz", type=float, default=15.0)
    parser.add_argument("--stream-hz", type=float, default=30.0)
    parser.add_argument("--open-loop-horizon", type=int, default=15)
    parser.add_argument("--prefetch-actions", type=int, default=4)
    parser.add_argument(
        "--gripper-threshold",
        type=float,
        default=0.9,
        help="model gripper value must exceed this threshold to open; otherwise close",
    )
    parser.add_argument("--max-joint-speed", type=float, default=0.20)
    parser.add_argument("--max-joint-acceleration", type=float, default=1.0)
    parser.add_argument("--home-speed", type=float, default=0.20)
    parser.add_argument("--home-timeout", type=float, default=15.0)
    parser.add_argument(
        "--home",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="home before a rollout; use --no-home only when the robot is already deliberately positioned",
    )
    parser.add_argument("--joint-margin", type=float, default=0.10)
    parser.add_argument("--watchdog-ms", type=int, default=250)
    parser.add_argument("--max-camera-age", type=float, default=0.25)
    parser.add_argument("--max-inference-age", type=float, default=3.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=600,
        help="maximum policy steps before stopping; 0 runs until explicitly stopped",
    )
    parser.add_argument("--workspace-min", type=float, nargs=3, default=(0.10, -0.60, 0.05))
    parser.add_argument("--workspace-max", type=float, nargs=3, default=(0.80, 0.60, 1.00))
    parser.add_argument("--no-rviz", action="store_true", help="do not publish ROS topics or launch RViz")
    parser.add_argument("--rviz-publish-only", action="store_true", help="publish ROS topics without launching RViz")
    parser.add_argument("--check", action="store_true", help="perform one inference and safety preview; never move")
    parser.add_argument("--server-only", action="store_true", help="check policy transport/metadata without robot or cameras")
    parser.add_argument("--offline", action="store_true", help="validate configuration and math without hardware/network")
    parser.add_argument(
        "--debug-chunks",
        action="store_true",
        help="print every received action chunk and its thresholded gripper decisions",
    )
    parser.add_argument("--execute", action="store_true", help="allow policy actions to reach Bamboo")
    parser.add_argument(
        "--no-contact-limits",
        action="store_true",
        help="leave the config's [contact] limits off for this run",
    )
    parser.add_argument(
        "--no-gel-guard",
        action="store_true",
        help="leave the config's [gel] GelSight guard off for this run",
    )
    # [contact], [payload], [gel] and [tactile] in the config fill these in.
    parser.set_defaults(
        contact_limits=None,
        payload_mass_kg=None,
        payload_com_m=None,
        gel=None,
        tactile_device=None,
        tactile_width=320,
        tactile_height=240,
        tactile_rotate_180=False,
    )
    parser.add_argument(
        "--trial-log",
        type=Path,
        help="write a per-rollout JSON (fr3_pi05.trials.RolloutLogger: end reason, pour detection, inferences) "
        "and, next to it, the per-step joints/gripper and raw arm stream that fr3_pi05.autoscore scores",
    )
    parser.add_argument(
        "--auto-stop",
        action="store_true",
        help="end the rollout without the operator: 'completed' once the gripper has been open --release-s after a "
        "pour, 'stall' when the arm has not moved for --stall-s, 'timeout' after --max-duration-s",
    )
    parser.add_argument(
        "--touch-override",
        choices=TOUCH_OVERRIDE_MODES,
        help="switch experiments (peel_force only, fr3_pi05/touch_override.py): 'inject' feeds a recorded contact touch "
        "from --touch-trigger-z-mm on; 'withhold' keeps feeding free-air touch once the measured gel registers contact. "
        "The gel guard and the contact limits keep reading the real signals",
    )
    parser.add_argument("--touch-snippet", type=Path, help="--touch-override inject: file of recorded touch (make_sw_touch.py)")
    parser.add_argument("--touch-snippet-name", help="--touch-override inject: which recording of --touch-snippet")
    parser.add_argument("--touch-trigger-z-mm", type=float, default=150.0,
                        help="--touch-override inject: knife-point height at or below which injection starts")
    parser.add_argument("--touch-latch-px", type=float, default=0.2,
                        help="--touch-override withhold: measured gel shift that counts as contact (free air stays below 0.1)")
    parser.add_argument("--touch-guard-s", type=float, default=0.5,
                        help="--touch-override withhold: the held touch is at least this much older than the contact")
    parser.add_argument("--release-s", type=float, default=2.0, help="--auto-stop: open time after the pour")
    parser.add_argument("--stall-s", type=float, default=30.0, help="--auto-stop: no-motion time that ends a rollout")
    parser.add_argument("--max-duration-s", type=float, default=240.0, help="--auto-stop: rollout time limit")
    return parser


def _parse(argv: list[str] | None) -> argparse.Namespace:
    raw = sys.argv[1:] if argv is None else argv
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path, default=default_config_path())
    bootstrap_args, _ = bootstrap.parse_known_args(raw)
    parser = _parser()
    try:
        config = load_config(bootstrap_args.config)
        defaults = pi05_defaults(config)
    except (FileNotFoundError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    environment = {
        "policy_host": os.environ.get("FR3_PI05_HOST"),
        "external_camera_serial": os.environ.get("FR3_EXTERNAL_CAMERA_SERIAL"),
        "wrist_camera_serial": os.environ.get("FR3_WRIST_CAMERA_SERIAL"),
        "external2_camera_serial": os.environ.get("FR3_EXTERNAL2_CAMERA_SERIAL"),
    }
    defaults.update({key: value for key, value in environment.items() if value})
    parser.set_defaults(config=bootstrap_args.config, **defaults)
    args = parser.parse_args(raw)
    if not any(token == "--policy-port" or token.startswith("--policy-port=") for token in raw):
        server_ports = config.get("pi05", {}).get("server_ports", {})
        if isinstance(server_ports, dict) and args.checkpoint in server_ports:
            args.policy_port = int(server_ports[args.checkpoint])
    if not args.external_camera_serial or not args.wrist_camera_serial:
        parser.error("both camera serial numbers are required in config.toml or on the command line")
    if args.checkpoint in HISTORY_CHECKPOINTS:
        # These are checkpoint contract values, not rollout tuning parameters.
        args.open_loop_horizon = WINE_ACTION_HORIZON
        args.prefetch_actions = 0
    if args.checkpoint in TACTILE_CHECKPOINTS:
        # The peeler is clamped in the gripper for the whole run: never open it at start or command it (the policy's
        # gripper output is always "closed"; the server pins the gripper input to its training constant).
        if not args.no_gripper:
            print(f"{args.checkpoint}: the clamped tool stays as it is (--no-gripper implied)")
        args.no_gripper = True
        if args.gel is None and args.tactile_device is None and not args.offline:
            parser.error(f"{args.checkpoint} reads the GelSight: configure [gel] / [tactile] in config.toml")
    if args.touch_override is not None:
        if args.checkpoint not in TACTILE_CHECKPOINTS:
            parser.error("--touch-override is only defined for the peel_force checkpoint")
        if args.touch_override == "inject" and (args.touch_snippet is None or not args.touch_snippet_name):
            parser.error("--touch-override inject needs --touch-snippet and --touch-snippet-name")
        if args.touch_override == "withhold" and args.touch_snippet is not None:
            parser.error("--touch-snippet is only used by --touch-override inject")
    if args.execute and args.check:
        parser.error("--check never executes; remove either --check or --execute")
    if args.offline and not args.check:
        parser.error("--offline is only supported with --check")
    if args.control_hz <= 0 or args.stream_hz < args.control_hz:
        parser.error("stream-hz must be at least control-hz, and both must be positive")
    if args.checkpoint in HISTORY_CHECKPOINTS and not np.isclose(args.control_hz, DROID_CONTROL_HZ):
        parser.error(
            f"{args.checkpoint} requires --control-hz {DROID_CONTROL_HZ:g} to match its demonstration history"
        )
    if args.open_loop_horizon < 1 or not 0 <= args.prefetch_actions < args.open_loop_horizon:
        parser.error("prefetch-actions must be in [0, open-loop-horizon)")
    if args.release_s <= 0 or args.stall_s <= 0 or args.max_duration_s <= 0:
        parser.error("--release-s, --stall-s and --max-duration-s must be positive")
    if args.max_steps < 0:
        parser.error("max-steps must be non-negative (0 disables the limit)")
    if args.camera_width < 1 or args.camera_height < 1 or args.camera_fps < 1:
        parser.error("camera width, height, and fps must be positive")
    if args.external2_camera_width < 1 or args.external2_camera_height < 1 or args.external2_camera_fps < 1:
        parser.error("optional camera width, height, and fps must be positive")
    if args.home_speed <= 0 or args.home_timeout <= 0:
        parser.error("home speed and timeout must be positive")
    if not 0.0 <= args.gripper_force <= 1.0:
        parser.error("--gripper-force must be in [0.0, 1.0]")
    if not 0.0 <= args.gripper_threshold <= 1.0:
        parser.error("--gripper-threshold must be in [0.0, 1.0]")
    if args.transport != "zmq" and args.zmq_mode != "connect":
        parser.error("--zmq-mode bind is only valid with --transport zmq")
    return args


def _policy_endpoint(args: argparse.Namespace) -> tuple[str, str]:
    if args.transport == "zmq" and args.zmq_mode == "bind":
        return args.zmq_bind_host, f"local tcp://{args.zmq_bind_host}:{args.policy_port} (GPU connects outward)"
    return args.policy_host, f"{args.policy_host}:{args.policy_port}"


def _state(robot: BambooRobot) -> tuple[dict[str, Any], np.ndarray]:
    state = robot.state()
    q = np.asarray(state.get("qpos"), dtype=float)
    dq = np.asarray(state.get("dq"), dtype=float)
    if q.shape != (7,) or dq.shape != (7,) or not np.all(np.isfinite(q)) or not np.all(np.isfinite(dq)):
        raise RuntimeError("Bamboo returned an invalid FR3 joint state")
    return state, q


def _check_port(host: str, port: int, timeout: float = 5.0) -> None:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return
    except OSError as error:
        raise RuntimeError(f"Cannot reach pi0.5 server at {host}:{port}: {error}") from error


def _build_camera_observation(
    frames: dict[str, Any],
    joint_position: np.ndarray,
    gripper_position: float | np.ndarray,
    prompt: str,
    raw_force: tuple[np.ndarray, float] | None = None,
    tactile: np.ndarray | None = None,
    force_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """``raw_force`` = (raw arm samples [N, 15], time_sec of the state sent as the current joints), bc2f_force and
    peel_force; ``tactile`` = the GelSight marker summary (4 values), peel_force only; ``force_override`` = the force
    inputs a switch experiment feeds instead of the measured ones (touch_override.py)."""

    exterior2 = frames.get("exterior_image_2_left")
    return build_droid_observation(
        frames["exterior_image_left"].image,
        frames["wrist_image"].image,
        joint_position,
        gripper_position,
        prompt,
        exterior2_image=None if exterior2 is None else exterior2.image,
        raw_force=None if raw_force is None else raw_force[0],
        robot_timestamp=None if raw_force is None else raw_force[1],
        tactile=tactile,
        force_override=force_override,
    )


def _tactile_reader(gel_monitor: Any) -> Callable[[], np.ndarray]:
    """The observation's tactile values from the live gel monitor.

    Training saw the marker tracker valid in every frame (fr3_peel_mix: tracked fraction 1.0), so an invalid or stale
    reading is not sent as zeros (that would read as "no contact"): it ends the rollout instead."""

    def read() -> np.ndarray:
        reading = gel_monitor.latest()
        if not reading.valid:
            raise SafetyViolation(f"GelSight reading unusable for the policy: {reading.reason or 'invalid'}")
        return np.array([*reading.shift_px, reading.twist_rad, reading.spread], dtype=np.float32)

    return read


def _gel_shift_reader(gel_monitor: Any) -> Callable[[], tuple[float, float] | None]:
    """The measured gel marker shift for the switch experiments' contact bookkeeping; None while it is invalid."""

    def read() -> tuple[float, float] | None:
        reading = gel_monitor.latest()
        return tuple(reading.shift_px) if reading.valid else None

    return read


def _touch_inputs(
    tactile_reader: Callable[[], np.ndarray] | None,
    touch_override: TouchOverride | None,
    q: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(tactile, force override) of an observation taken at joints `q`: the measured GelSight summary and no override,
    unless a switch experiment feeds another touch. The measured reading must be valid either way."""

    if tactile_reader is None:
        return None, None
    measured = tactile_reader()
    if touch_override is None:
        return measured, None
    return touch_override.feed(time.monotonic(), q, measured)


def _submit(policy: InferenceWorker, observation: dict[str, Any], touch_override: TouchOverride | None) -> None:
    if not policy.submit(observation) and touch_override is not None:
        touch_override.cancel()


def _build_touch_override(args: argparse.Namespace, metadata: dict[str, Any],
                          event: Callable[..., None] | None) -> TouchOverride | None:
    if getattr(args, "touch_override", None) is None:
        return None
    if metadata.get("force_override") is not True:
        raise RuntimeError(
            "This policy server cannot replace the force inputs (no force_override in its metadata): on the GPU "
            "machine, git pull this branch and restart the servers with fr3_train/peel3/serve_sw.sh"
        )
    if metadata.get("absent_segments"):
        raise RuntimeError(f"Touch override on a bundle that declares {metadata['absent_segments']} absent tests nothing")
    snippet = None
    if args.touch_override == "inject":
        snippet = TouchSnippet.load(args.touch_snippet, args.touch_snippet_name)
    return TouchOverride(args.touch_override, snippet=snippet, trigger_z_mm=args.touch_trigger_z_mm,
                         latch_px=args.touch_latch_px, guard_s=args.touch_guard_s, event=event)


def _raw_force_at(sampler: RawForceSampler | None, state: dict[str, Any]) -> tuple[np.ndarray, float] | None:
    """The raw arm window for an observation whose current joints come from `state`."""

    if sampler is None:
        return None
    stamp = float(state["time_sec"])
    return sampler.window(stamp), stamp


def _make_observation(
    cameras: RealSensePair,
    robot: BambooRobot,
    gripper: GripperWorker,
    prompt: str,
    max_camera_age: float,
    history: ProprioHistory | None = None,
    raw_force_sampler: RawForceSampler | None = None,
    tactile_reader: Callable[[], np.ndarray] | None = None,
    touch_override: TouchOverride | None = None,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any]]:
    frames = cameras.snapshot(max_camera_age)
    state, q = _state(robot)
    observation_joints: np.ndarray = q
    observation_gripper: float | np.ndarray = gripper.position
    if history is not None:
        if raw_force_sampler is not None:
            # The current history entry must be this state, whose time_sec stamps the force window.
            history.append(q, gripper.position)
        observation_joints, observation_gripper = history.observation()
    observation = _build_camera_observation(
        frames,
        observation_joints,
        observation_gripper,
        prompt,
        _raw_force_at(raw_force_sampler, state),
        *_touch_inputs(tactile_reader, touch_override, q),
    )
    return observation, frames, q, state


def _validate_bc2f_contract(metadata: dict[str, Any]) -> None:
    expected = {
        "model": "pi05_bc2f",
        "loader": "bc2f",
        "action_horizon": WINE_ACTION_HORIZON,
        "state_history_lags": [45, 75],
        "num_state_frames": 3,
        "joint_observation_shape": [3, 7],
        "gripper_observation_shape": [3],
        "image_observation_shape": [180, 320, 3],
        "proprio_history_offsets": list(WINE_HISTORY_OFFSETS),
        "uses_exterior2": True,
        "requires_raw_force": True,
    }
    mismatches = [
        f"{key}={metadata.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "bc2f_force server does not advertise the required contract: "
            + "; ".join(mismatches)
            + ". Start it with start_checkpoint.sh bc2f_force <bundle> from this fr3_demo revision."
        )
    tasks = metadata.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeError("bc2f_force server returned an invalid task allowlist")
    print(f"bc2f_force server: model {metadata.get('bundle_model')} step {metadata.get('bundle_step')}")


def _validate_peel_contract(metadata: dict[str, Any]) -> None:
    expected = {
        "model": "pi05_peel",
        "loader": "peel",
        "action_horizon": WINE_ACTION_HORIZON,
        "state_history_lags": [45, 75],
        "num_state_frames": 3,
        "joint_observation_shape": [3, 7],
        "gripper_observation_shape": [3],
        "image_observation_shape": [180, 320, 3],
        "proprio_history_offsets": list(WINE_HISTORY_OFFSETS),
        "uses_exterior2": True,
        "requires_raw_force": True,
        "requires_tactile": True,
        "tactile_dims": 4,
    }
    mismatches = [
        f"{key}={metadata.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "peel_force server does not advertise the required contract: "
            + "; ".join(mismatches)
            + ". Start it with start_checkpoint.sh peel_force <bundle> from this fr3_demo revision."
        )
    tasks = metadata.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RuntimeError("peel_force server returned an invalid task allowlist")
    print(
        f"peel_force server: model {metadata.get('bundle_model')} step {metadata.get('bundle_step')}, "
        f"gripper input pinned to {metadata.get('gripper_input_pinned_to')}"
    )


def _validate_policy_contract(checkpoint: str, metadata: dict[str, Any]) -> None:
    if checkpoint == "bc2f_force":
        _validate_bc2f_contract(metadata)
        return
    if checkpoint == "peel_force":
        _validate_peel_contract(metadata)
        return
    if checkpoint != "wine_hybrid":
        return
    expected = {
        "model": "pi05_wine_hybrid",
        "loader": "wine",
        "action_horizon": WINE_ACTION_HORIZON,
        "state_history_lags": [45, 75],
        "num_state_frames": 3,
        "joint_observation_dim": 21,
        "gripper_observation_dim": 3,
        "joint_observation_shape": [3, 7],
        "gripper_observation_shape": [3],
        "image_observation_shape": [180, 320, 3],
        "proprio_history_offsets": list(WINE_HISTORY_OFFSETS),
    }
    mismatches = [
        f"{key}={metadata.get(key)!r} (expected {value!r})"
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "wine_hybrid server does not advertise the required history contract: "
            + "; ".join(mismatches)
            + ". Pull the latest fr3_demo on the GPU machine and restart the wine server."
        )
    action_expert_variant = metadata.get("action_expert_variant")
    if action_expert_variant not in {"gemma_300m_lora", "gemma_300m"}:
        raise RuntimeError(
            "wine_hybrid server returned an invalid action expert variant: "
            f"{action_expert_variant!r}"
        )
    tasks = metadata.get("tasks")
    if not isinstance(tasks, list) or not all(isinstance(task, str) and task.strip() for task in tasks):
        raise RuntimeError("wine_hybrid server returned an invalid task allowlist")
    asset_id = metadata.get("asset_id")
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise RuntimeError("wine_hybrid server did not advertise its normalization asset ID")


def _validate_prompt(prompt: str, metadata: dict[str, Any]) -> None:
    tasks = metadata.get("tasks") or []
    if tasks and prompt not in tasks:
        choices = " or ".join(repr(task) for task in tasks)
        raise RuntimeError(f"Prompt must exactly match {choices}; got {prompt!r}")


def _validate_exterior2_contract(metadata: dict[str, Any], observation: dict[str, Any]) -> None:
    """Require the optional camera only when the loaded checkpoint consumes it."""

    if metadata.get("uses_exterior2") is True and "observation/exterior_image_2_left" not in observation:
        raise RuntimeError(
            "The policy was launched with USE_EXTERNAL2=1, but exterior_image_2_left is unavailable. "
            "Connect/configure the L515 or restart the GPU server without USE_EXTERNAL2=1."
        )


def _offline_check(args: argparse.Namespace) -> int:
    workspace = WorkspaceBounds(tuple(args.workspace_min), tuple(args.workspace_max))
    q = np.array([-0.047, -0.735, -0.028, -2.278, -0.007, 1.578, 0.031])
    zero = safe_joint_velocity(
        q,
        np.zeros(7),
        duration=1.0 / args.control_hz,
        maximum=args.max_joint_speed,
        joint_margin=args.joint_margin,
        workspace=workspace,
    )
    assert not np.any(zero)
    xyz = forward_kinematics(q)[:3, 3]
    print("Offline configuration check passed.")
    print(f"Policy server: {args.policy_host}:{args.policy_port}")
    print(f"Home-pose FK xyz: {np.array2string(xyz, precision=4)}")
    print("No camera, network, Bamboo, or robot command was used.")
    return 0


def _wait_result(
    worker: InferenceWorker,
    timeout: float = 60.0,
    *,
    history_sampler: WineHistorySampler | None = None,
    robot: BambooRobot | None = None,
    gripper: GripperWorker | None = None,
) -> InferenceResult:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        if history_sampler is not None:
            if robot is None or gripper is None:
                raise ValueError("Wine history sampling requires Bamboo and gripper handles")
            history_sampler.sample_due(robot, gripper)
        sleep_seconds = 0.02
        if history_sampler is not None:
            sleep_seconds = min(sleep_seconds, max(0.0, history_sampler.next_sample - time.monotonic()))
        time.sleep(sleep_seconds)
    raise RuntimeError(f"Timed out after {timeout:.0f}s waiting for pi0.5 inference")


def _log_inference(trial_log: RolloutLogger, result: InferenceResult) -> None:
    """Record one inference: latency and, for bc2f_force, the force window the model saw (mean over its bins)."""

    timing = result.info.get("server_timing") or {}
    trial_log.inference(float(timing.get("infer_ms", (result.completed_at - result.requested_at) * 1000.0)))
    force = result.info.get("force")
    if isinstance(force, dict) and "window" in force:
        window = np.asarray(force["window"], dtype=float)
        trial_log.event(
            "force",
            wrench_mean=np.round(window.mean(axis=0), 3).tolist(),
            valid_fraction=float(force.get("valid_fraction", float("nan"))),
            staleness_ms=round(float(force.get("staleness_ms", float("nan"))), 2),
            # Switch experiments: `wrench_mean` is what the model was fed; this is what the arm measured.
            **({"measured_wrench_mean": np.round(np.asarray(force["measured_window"], dtype=float).mean(axis=0), 3).tolist()}
               if force.get("overridden") and "measured_window" in force else {}),
        )
    tactile = result.info.get("tactile")
    if isinstance(tactile, dict) and "tactile" in tactile:
        trial_log.event("tactile", values=np.round(np.asarray(tactile["tactile"], dtype=float), 4).tolist())


def _announce_execution(args: argparse.Namespace) -> None:
    if not args.execute:
        return
    print("\nPOLICY EXECUTION WILL MOVE THE FR3.")
    print("Clear the workspace and keep a hand on the physical E-stop. Use Back when a joystick is connected.")


def _open_abort_joystick(path: str, required: bool) -> tuple[LinuxJoystick | None, int]:
    """Open the optional Back-button abort device and return its initial press count."""

    joystick: LinuxJoystick | None = None
    try:
        joystick = LinuxJoystick(path).open()
        snapshot = joystick.snapshot()
        if len(snapshot.buttons) <= Mapping().quit_button:
            raise RuntimeError("Joystick does not expose the configured Back abort button")
        return joystick, snapshot.press_counts[Mapping().quit_button]
    except RuntimeError as error:
        if joystick is not None:
            joystick.close()
        if required:
            raise
        LOG.warning("Joystick unavailable; Back abort disabled: %s", error)
        return None, 0


def _print_action_chunk(actions: np.ndarray, sequence: int, source: str, gripper_threshold: float) -> None:
    """Print one validated policy chunk with explicit gripper interpretation."""

    chunk = np.asarray(actions, dtype=float)
    gripper = chunk[:, 7]
    decisions = ["OPEN" if value > gripper_threshold else "CLOSE" for value in gripper]
    print(f"\nDEBUG ACTION CHUNK #{sequence} ({source}), shape={chunk.shape}")
    print("columns: dq0 dq1 dq2 dq3 dq4 dq5 dq6 gripper")
    print(np.array2string(chunk, precision=4, suppress_small=False, max_line_width=180))
    print(
        f"gripper decisions (>{gripper_threshold:g} OPEN, <={gripper_threshold:g} CLOSE): "
        + " ".join(f"{index}:{value:.4f}->{decision}" for index, (value, decision) in enumerate(zip(gripper, decisions)))
    )


def _home_robot(robot: BambooRobot, args: argparse.Namespace, stopped: threading.Event) -> np.ndarray:
    speed = min(args.home_speed, args.max_joint_speed)
    print("\nAUTOMATIC HOMING WILL MOVE THE FR3.")
    print(f"Homing to q={np.array2string(HOME_JOINTS, precision=3)} at up to {speed:.2f} rad/s...")
    robot.start_stream(args.watchdog_ms, args.max_joint_speed, args.max_joint_acceleration)
    try:
        result = stream_home(
            robot,
            HOME_JOINTS,
            speed,
            args.home_timeout,
            args.stream_hz,
            stop_requested=stopped.is_set,
        )
    finally:
        robot.stop_stream()
    print(f"Homing complete: q={np.array2string(result, precision=3)}")
    return result


def _open_gripper(robot: BambooRobot) -> None:
    print("\nOpening gripper for rollout startup...")
    robot.open_gripper()
    print("Gripper open.")


def run(args: argparse.Namespace) -> int:
    if args.offline:
        return _offline_check(args)
    if args.server_only:
        policy_host, endpoint_label = _policy_endpoint(args)
        if args.transport != "zmq" or args.zmq_mode == "connect":
            _check_port(args.policy_host, args.policy_port)
        if args.transport == "zmq":
            from fr3_pi05.protocol import OpenPiZmqClient

            client = OpenPiZmqClient(
                policy_host,
                args.policy_port,
                connection_mode=args.zmq_mode,
            )
        else:
            from fr3_pi05.protocol import OpenPiWebsocketClient

            client = OpenPiWebsocketClient(args.policy_host, args.policy_port)
        try:
            _validate_policy_contract(args.checkpoint, client.metadata)
            metadata = ", ".join(f"{key}={value}" for key, value in sorted(client.metadata.items())) or "none"
            print(
                f"pi0.5 {args.transport} server ready at {endpoint_label}; "
                f"metadata: {metadata}"
            )
        finally:
            client.close()
        print("No Bamboo or camera connection was opened; the robot did not move.")
        return 0
    prompt = args.prompt or input("Language instruction: ").strip()
    if not prompt:
        raise RuntimeError("Language instruction cannot be empty")
    workspace = WorkspaceBounds(tuple(args.workspace_min), tuple(args.workspace_max))
    policy_host, endpoint_label = _policy_endpoint(args)
    if args.transport != "zmq" or args.zmq_mode == "connect":
        _check_port(args.policy_host, args.policy_port)

    robot: BambooRobot | None = None
    cameras: RealSensePair | None = None
    gripper: GripperWorker | None = None
    policy: InferenceWorker | None = None
    rviz: Any | None = None
    joystick: LinuxJoystick | None = None
    history_sampler: WineHistorySampler | None = None
    raw_force_sampler: RawForceSampler | None = None
    trial_log: RolloutLogger | None = None
    pour_detector: PourDetector | None = None
    auto_stop: AutoStop | None = None
    end_reason = "error"
    end_error: str | None = None
    stream_started = False
    contact_limits_set = False
    gel_camera: Any | None = None
    gel_guard: Any | None = None
    tactile_reader: Callable[[], np.ndarray] | None = None
    gel_shift: Callable[[], tuple[float, float] | None] | None = None
    touch_override: TouchOverride | None = None
    stopped = threading.Event()

    def request_stop(*_: object) -> None:
        stopped.set()

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    try:
        robot = BambooRobot(
            args.server_ip,
            args.control_port,
            args.gripper_port,
            args.gripper_type,
            not args.no_gripper,
            args.gripper_force,
        )
        state, q = _state(robot)
        print(f"Bamboo: q={np.array2string(q, precision=3)}; dq_norm={np.linalg.norm(state['dq']):.4f}")
        if not args.check:
            if args.payload_mass_kg is not None:
                robot.set_load(args.payload_mass_kg, args.payload_com_m)
                print(f"Payload set: {args.payload_mass_kg:.3f} kg at {list(args.payload_com_m)} m (flange frame).")
            applied = robot.apply_contact_limits(None if args.no_contact_limits else args.contact_limits)
            if applied is not None:
                contact_limits_set = True
                print(describe_contact_limits(applied))
        if not robot.supports_streaming() and (args.execute or (args.home and not args.check)):
            raise RuntimeError("The Bamboo controller does not support streaming execution")

        if args.home and not args.check:
            _home_robot(robot, args, stopped)
        if not args.check and not args.no_gripper:
            _open_gripper(robot)

        gripper = GripperWorker(robot, not args.no_gripper, args.gripper_threshold)
        gripper.wait_ready()
        guard_gel = args.gel is not None and not args.no_gel_guard and args.execute
        read_gel = args.checkpoint in TACTILE_CHECKPOINTS
        if guard_gel or read_gel:
            from fr3_demo.gel import GelLimits, GelMonitor, GelStreamGuard, describe_gel_guard, gel_guard_settings
            from fr3_demo.tactile import GelSightCamera

            gel_limits, gel_directions = gel_guard_settings(args.gel) if args.gel is not None else (GelLimits(), None)
            gel_camera = GelSightCamera(
                device=args.tactile_device or None,
                width=args.tactile_width,
                height=args.tactile_height,
                rotate_180=args.tactile_rotate_180,
            )
            gel_camera.start()
            gel_monitor = GelMonitor(gel_limits, gel_directions)
            gel_camera.add_frame_observer(gel_monitor.on_frame)
            print("Zeroing the GelSight: keep the tool still and out of contact...")
            gel_monitor.wait_zeroed(10.0)
            if guard_gel:
                gel_guard = GelStreamGuard(gel_monitor)
                gripper.before_command = lambda: gel_monitor.suspend("the gripper is moving")
                gripper.after_command = gel_monitor.rezero
                print(describe_gel_guard(gel_limits, gel_directions) + " A policy run stops at level 1.")
            if read_gel:
                # The reference just taken (unloaded, tool still) is what training's tactile_deformation is relative
                # to: the episode's first gel frame.
                tactile_reader = _tactile_reader(gel_monitor)
                gel_shift = _gel_shift_reader(gel_monitor)
                print("GelSight marker summary feeds the policy (observation/tactile).")
        cameras = RealSensePair(
            args.external_camera_serial,
            args.wrist_camera_serial,
            args.external2_camera_serial,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            exterior2_width=args.external2_camera_width,
            exterior2_height=args.external2_camera_height,
            exterior2_fps=args.external2_camera_fps,
            external_rotate_180=args.external_rotate_180,
            wrist_rotate_180=args.wrist_rotate_180,
            external2_rotate_180=args.external2_rotate_180,
        ).start()
        print(
            f"Cameras ready: {cameras.serials}; modes={cameras.modes}; "
            f"transforms={cameras.camera_transforms}"
        )
        if cameras.optional_camera_error:
            print(f"Optional exterior camera unavailable; continuing without it: {cameras.optional_camera_error}")
        policy = InferenceWorker(
            policy_host,
            args.policy_port,
            args.open_loop_horizon,
            args.transport,
            args.zmq_mode,
        )
        print(
            f"pi0.5 {args.transport} server connected at {endpoint_label} "
            f"(requested checkpoint: {args.checkpoint})"
        )
        if policy.metadata:
            print(f"Server metadata keys: {', '.join(sorted(policy.metadata))}")
        _validate_policy_contract(args.checkpoint, policy.metadata)
        _validate_prompt(prompt, policy.metadata)
        # Switch experiments: what the policy is fed as touch (the guards above keep the measured signals).
        touch_override = _build_touch_override(
            args,
            policy.metadata,
            lambda name, **detail: trial_log.event(name, **detail) if trial_log is not None else None,
        )
        if touch_override is not None:
            print(f"TOUCH OVERRIDE ON: {touch_override.describe()}. The gel guard still reads the real gel.")
        if args.trial_log is not None:
            trial_log = RolloutLogger(
                args.trial_log,
                meta={
                    "checkpoint_profile": args.checkpoint,
                    "server_model": policy.metadata.get("bundle_model"),
                    "bundle_step": policy.metadata.get("bundle_step"),
                    "prompt": prompt,
                    "execute": bool(args.execute),
                    "max_joint_speed": args.max_joint_speed,
                    "touch_override": None if touch_override is None else touch_override.describe(),
                    "auto_stop": {"release_s": args.release_s, "stall_s": args.stall_s,
                                  "max_duration_s": args.max_duration_s} if args.auto_stop else None,
                },
            )
        if args.trial_log is not None or args.auto_stop:
            pour_detector = PourDetector(control_hz=args.control_hz)
        if args.auto_stop:
            auto_stop = AutoStop(args.release_s, args.stall_s, max_duration_s=args.max_duration_s)
        if not args.no_rviz:
            from fr3_pi05.visualization import RvizBridge

            rviz = RvizBridge(launch_rviz=not args.rviz_publish_only)

        if args.checkpoint in RAW_FORCE_CHECKPOINTS:
            from bamboo import BambooFrankaClient

            raw_force_sampler = RawForceSampler(
                lambda: BambooFrankaClient(server_ip=args.server_ip, control_port=args.control_port, enable_gripper=False),
                archive=args.trial_log is not None,
            ).start()
            raw_force_sampler.wait_ready()
            stats = raw_force_sampler.stats()
            print(f"Raw force stream ready: {stats['rate_hz']:.0f} Hz, max gap {stats['max_gap_ms']:.1f} ms")
        if args.checkpoint in HISTORY_CHECKPOINTS:
            history_sampler = WineHistorySampler(args.control_hz)
            history_sampler.fill(robot, gripper, stopped)
        observation, frames, q, _ = _make_observation(
            cameras,
            robot,
            gripper,
            prompt,
            args.max_camera_age,
            history_sampler.history if history_sampler is not None else None,
            raw_force_sampler,
            tactile_reader,
            touch_override,
        )
        _validate_exterior2_contract(policy.metadata, observation)
        _submit(policy, observation, touch_override)
        first = _wait_result(
            policy,
            history_sampler=history_sampler,
            robot=robot,
            gripper=gripper,
        )
        if touch_override is not None:
            touch_override.confirm(first.info)
        age = first.completed_at - first.requested_at
        if age > args.max_inference_age:
            raise RuntimeError(f"Initial inference was stale ({age:.2f}s > {args.max_inference_age:.2f}s)")
        if trial_log is not None:
            _log_inference(trial_log, first)
        chunk_sequence = 1
        if args.debug_chunks:
            _print_action_chunk(first.actions, chunk_sequence, "initial", args.gripper_threshold)
        predicted = predict_joint_path(
            q,
            first.actions,
            horizon=args.open_loop_horizon,
            control_hz=args.control_hz,
            maximum=args.max_joint_speed,
            joint_margin=args.joint_margin,
            workspace=workspace,
        )
        if rviz is not None:
            rviz.publish(
                frames["exterior_image_left"].image,
                frames["wrist_image"].image,
                q,
                predicted,
                None
                if "exterior_image_2_left" not in frames
                else frames["exterior_image_2_left"].image,
            )
        print(
            f"Inference check: actions={first.actions.shape}, latency={age:.3f}s, "
            f"preview EEF={np.array2string(forward_kinematics(predicted[-1])[:3, 3], precision=4)}"
        )
        if args.check:
            if rviz is not None and not args.rviz_publish_only:
                preview_deadline = time.monotonic() + 3.0
                while time.monotonic() < preview_deadline:
                    rviz.publish(
                        frames["exterior_image_left"].image,
                        frames["wrist_image"].image,
                        q,
                        predicted,
                        None
                        if "exterior_image_2_left" not in frames
                        else frames["exterior_image_2_left"].image,
                    )
                    time.sleep(0.1)
            print("CHECK PASSED. Bamboo streaming was not started; the robot did not move.")
            end_reason = "check"
            return 0

        _announce_execution(args)
        if args.execute:
            joystick, initial_back_count = _open_abort_joystick(args.joystick, args.require_joystick)
            robot.start_stream(args.watchdog_ms, args.max_joint_speed, args.max_joint_acceleration)
            stream_started = True
            abort_controls = "Back, Ctrl+C, or the physical E-stop" if joystick is not None else "Ctrl+C or the physical E-stop"
            print(f"Bamboo policy streaming ARMED. Use {abort_controls} to stop.")
        else:
            initial_back_count = 0
            print("Inference-only rollout. Add --execute to allow robot motion.")

        action_chunk: np.ndarray | None = first.actions
        next_chunk: np.ndarray | None = None
        action_index = 0
        desired_velocity = np.zeros(7)
        waiting_for_wine_gripper = False
        policy_steps = 0
        stream_period = 1.0 / args.stream_hz
        control_period = 1.0 / args.control_hz
        next_stream = time.monotonic()
        next_control = history_sampler.next_sample if history_sampler is not None else next_stream
        rollout_start = time.monotonic()

        unlimited_steps = args.max_steps == 0
        step_limit_label = "unlimited" if unlimited_steps else str(args.max_steps)
        while (unlimited_steps or policy_steps < args.max_steps) and not stopped.is_set():
            now = time.monotonic()
            if joystick is not None:
                snapshot = joystick.snapshot()
                if not snapshot.connected:
                    if args.require_joystick:
                        raise RuntimeError("Joystick disconnected; stopping policy execution")
                    LOG.warning("Joystick disconnected; Back abort disabled. Use Ctrl+C or the physical E-stop.")
                    joystick.close()
                    joystick = None
                    snapshot = None
                if snapshot is not None and snapshot.press_counts[Mapping().quit_button] != initial_back_count:
                    print("Back pressed; stopping.")
                    end_reason = "operator_stop"
                    break

            result = policy.poll()
            if result is not None:
                inference_age = result.completed_at - result.requested_at
                if inference_age > args.max_inference_age:
                    raise RuntimeError(
                        f"Discarding stale inference ({inference_age:.2f}s > {args.max_inference_age:.2f}s)"
                    )
                chunk_sequence += 1
                if touch_override is not None:
                    touch_override.confirm(result.info)
                if trial_log is not None:
                    _log_inference(trial_log, result)
                if args.debug_chunks:
                    _print_action_chunk(result.actions, chunk_sequence, "replan", args.gripper_threshold)
                if action_chunk is None:
                    action_chunk = result.actions
                    action_index = 0
                elif next_chunk is None:
                    next_chunk = result.actions
                else:
                    raise RuntimeError("Received an unexpected extra policy chunk")

            if now >= next_control:
                if raw_force_sampler is not None:
                    raw_force_sampler.check()
                state, q = _state(robot)
                gripper_position = gripper.position
                if touch_override is not None and gel_shift is not None:
                    touch_override.gel_sample(now, gel_shift(), q)
                if pour_detector is not None:
                    pour_detector.update(q, gripper_position)
                if trial_log is not None and pour_detector is not None:
                    trial_log.step(pour_detector.state(), False, gripper_position, q=q, time_sec=state.get("time_sec"))
                if auto_stop is not None and pour_detector is not None:
                    reason = auto_stop.update(now - rollout_start, q, gripper_position, pour_detector.pour_started)
                    if reason is not None:
                        print(f"Auto-stop: {reason} after {now - rollout_start:.1f} s.")
                        end_reason = reason
                        break
                if history_sampler is not None:
                    history_sampler.append_control_sample(q, gripper_position, now)
                    observation_joints, observation_gripper = history_sampler.history.observation()
                else:
                    observation_joints, observation_gripper = q, gripper_position
                frames = cameras.snapshot(args.max_camera_age)
                if waiting_for_wine_gripper and not gripper.moving:
                    waiting_for_wine_gripper = False
                    print("Wine gripper motion complete; replanning from the measured state.")
                if waiting_for_wine_gripper:
                    desired_velocity = np.zeros(7)
                    predicted = None
                elif action_chunk is not None:
                    action = action_chunk[action_index]
                    gripper_value = float(action[7])
                    gripper_decision = "OPEN" if gripper_value > args.gripper_threshold else "CLOSE"
                    gripper_started = False
                    if args.execute:
                        gripper_started = gripper.command(gripper_value)
                    if args.debug_chunks:
                        command_status = (
                            "transition started"
                            if gripper_started
                            else "target unchanged"
                            if args.execute
                            else "not executed"
                        )
                        print(
                            f"DEBUG GRIPPER step={policy_steps} chunk_index={action_index} "
                            f"model={gripper_value:.4f} -> {gripper_decision}; "
                            f"observed={gripper_position:.4f}; {command_status}"
                        )
                    if args.checkpoint in HISTORY_CHECKPOINTS and gripper_started:
                        # Demonstrations pause the arm during blocking gripper motion. Keep the
                        # Bamboo stream alive with zeros, discard this stale chunk, then replan.
                        desired_velocity = np.zeros(7)
                        predicted = None
                        waiting_for_wine_gripper = True
                        action_chunk = None
                        next_chunk = None
                        action_index = 0
                        policy_steps += 1
                        print("Wine gripper transition: pausing arm motion until Bamboo completes it.")
                    else:
                        desired_velocity = safe_joint_velocity(
                            q,
                            action[:7],
                            duration=control_period,
                            maximum=args.max_joint_speed,
                            joint_margin=args.joint_margin,
                            workspace=workspace,
                        )
                        action_index += 1
                        policy_steps += 1
                        remaining = args.open_loop_horizon - action_index
                        predicted = predict_joint_path(
                            q,
                            action_chunk[action_index : args.open_loop_horizon],
                            horizon=max(0, remaining),
                            control_hz=args.control_hz,
                            maximum=args.max_joint_speed,
                            joint_margin=args.joint_margin,
                            workspace=workspace,
                        )
                        if (
                            0 < remaining <= args.prefetch_actions
                            and next_chunk is None
                            and not policy.busy
                        ):
                            observation = _build_camera_observation(
                                frames,
                                observation_joints,
                                observation_gripper,
                                prompt,
                                _raw_force_at(raw_force_sampler, state),
                                *_touch_inputs(tactile_reader, touch_override, q),
                            )
                            _validate_exterior2_contract(policy.metadata, observation)
                            _submit(policy, observation, touch_override)
                        if action_index >= args.open_loop_horizon:
                            action_chunk = next_chunk
                            next_chunk = None
                            action_index = 0
                else:
                    desired_velocity = np.zeros(7)
                    predicted = None
                    if not policy.busy:
                        observation = _build_camera_observation(
                            frames,
                            observation_joints,
                            observation_gripper,
                            prompt,
                            _raw_force_at(raw_force_sampler, state),
                            *_touch_inputs(tactile_reader, touch_override, q),
                        )
                        _validate_exterior2_contract(policy.metadata, observation)
                        _submit(policy, observation, touch_override)

                if rviz is not None:
                    rviz.publish(
                        frames["exterior_image_left"].image,
                        frames["wrist_image"].image,
                        q,
                        predicted,
                        None
                        if "exterior_image_2_left" not in frames
                        else frames["exterior_image_2_left"].image,
                    )
                if policy_steps and policy_steps % int(max(1, args.control_hz * 2)) == 0:
                    mode = "EXECUTING" if args.execute else "INFERENCE ONLY"
                    print(
                        f"{mode}: step {policy_steps}/{step_limit_label}, "
                        f"|dq_cmd|={np.linalg.norm(desired_velocity):.3f}"
                    )
                next_control += control_period
                if next_control < now - control_period:
                    next_control = now + control_period

            if args.execute and now >= next_stream:
                gripper.check()
                reason = None if gel_guard is None else gel_guard.check()
                if reason is not None:
                    try:
                        robot.yield_stream(f"Gel guard: {reason}")
                        stream_started = False  # Bamboo ends the yielded stream itself
                    except Exception as error:  # noqa: BLE001 - the stop below must not depend on it
                        LOG.error("Could not make Bamboo yield: %s", error)
                    raise SafetyViolation(f"Gel guard: {reason}")
                robot.stream_velocity(desired_velocity)
                next_stream += stream_period
                if next_stream < now - stream_period:
                    next_stream = now + stream_period

            sleep_until = min(next_stream if args.execute else next_control, next_control)
            remaining_sleep = sleep_until - time.monotonic()
            if remaining_sleep > 0:
                time.sleep(min(remaining_sleep, 0.01))

        if end_reason == "error":
            end_reason = "interrupted" if stopped.is_set() else "timeout"
        return 0
    except SafetyViolation as error:
        LOG.exception("Policy safety stop")
        end_reason, end_error = "safety", str(error)
        return 2
    except BaseException as error:
        end_reason, end_error = "error", f"{type(error).__name__}: {error}"
        raise
    finally:
        # Stop the arm first: writing the trial log (the whole raw arm stream, ~10-20 MB) takes a second or two.
        if stream_started and robot is not None:
            try:
                robot.stream_velocity(np.zeros(7))
                time.sleep(min(0.1, 2.0 / args.stream_hz))
                robot.stop_stream()
            except Exception as error:  # noqa: BLE001 - cleanup must continue even if Bamboo transport fails
                LOG.error("Could not cleanly stop Bamboo streaming: %s", error)
        if raw_force_sampler is not None:
            raw_force_sampler.close()
        if trial_log is not None:
            raw_archive = None
            if raw_force_sampler is not None:
                try:
                    raw_archive = raw_force_sampler.archived()
                except Exception as error:  # noqa: BLE001 - the log must still be written
                    LOG.error("Could not collect the raw arm stream for the trial log: %s", error)
            trial_log.finish(end_reason, error=end_error, arrays={"raw_force": raw_archive})
        if joystick is not None:
            joystick.close()
        if policy is not None:
            policy.close()
        if rviz is not None:
            rviz.close()
        if cameras is not None:
            cameras.close()
        if gel_camera is not None:
            gel_camera.close()
        if gripper is not None:
            gripper.close()
        if robot is not None and contact_limits_set:
            try:
                robot.clear_contact_limits()
            except Exception as error:  # noqa: BLE001 - closing the client must still happen
                LOG.error("Could not clear Bamboo contact limits: %s", error)
        if robot is not None:
            robot.close()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return run(_parse(argv))
    except (OSError, RuntimeError, ValueError) as error:
        LOG.error("%s", error)
        return 1


def check_main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    return main([*raw, "--check"])


if __name__ == "__main__":
    raise SystemExit(main())
