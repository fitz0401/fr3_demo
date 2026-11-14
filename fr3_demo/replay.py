"""Replay a hand-guided demonstration on the arm, so Franka measures the task's force.

While a hand guides the arm, Franka's force estimate mixes the hand with the
contact. Replayed by the robot alone, the same motion gives the force of the
task by itself, and the replay is recorded as an ordinary episode whose
actions are the velocities the robot was commanded.

The replay follows the demonstration's measured joint path: the demo's own
velocity plus a pull back onto the path. Where the blade meets resistance the
arm is pushed off the path, the pull makes the command lead it, and the
controller presses until the blade is where the demonstration had it, up to
the push cap that Bamboo's contact limits enforce.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fr3_demo.kinematics import forward_kinematics, geometric_jacobian

# The replay records the velocities it commanded, as teleop does.
REPLAY_ACTION_SOURCE = "replay_joint_velocity_command"
# Pull back onto the demonstrated path, in 1/s of joint error.
PATH_GAIN = 3.0
# The recorded path is resampled onto this clock, and its velocity smoothed over this window.
PATH_RATE_HZ = 200.0
VELOCITY_WINDOW_S = 0.05
# After the demonstration's end, how close and how long the arm gets to settle on its last pose.
SETTLE_TOLERANCE_RAD = 0.005
SETTLE_TIMEOUT_S = 2.0
# A demo whose gripper opened or closed by more than this (of its full travel) cannot be replayed.
GRIPPER_MOTION = 0.05
# A depth offset eases in over the replay's first seconds and out over its last.
DEPTH_RAMP_S = 1.0
# How often along the path the offset's joint change is worked out; it is interpolated in between.
DEPTH_SAMPLE_S = 0.05
# A depth profile never asks for more than this beyond the demonstration.
MAX_DEPTH_M = 0.003
# The tool is down at its work within this of the lowest tenth of the contact point's heights along the path.
WORK_BAND_M = 0.03
WORK_BAND_PERCENTILE = 10.0
# Working stretches closer together than this are one stretch; shorter ones are not perturbed.
WORK_MERGE_S = 0.5
WORK_MIN_S = 1.0
# Judged from height alone, the tool has landed once it is within this of the lowest it gets on that visit.
WORK_ONSET_M = 0.01
# The demonstration's gel says "touching" above this marker shift, in px (the rule the datasets' labels use).
CONTACT_SHIFT_PX = 0.2
# A depth error takes this long to build. A landing error is complete this long before the tool lands, and one put
# in while the tool is down is held this long before it is let go: longer than the policy's joint history (0.33 s),
# so the motion that built the error is out of sight when the correction starts and only the gel shows the error.
PERTURB_RISE_S = 0.5
PERTURB_LEAD_S = 1.0
PERTURB_HOLD_S = 0.6
# No error is let go this close to the end of a stretch: there would be no time to put it right.
PERTURB_TAIL_S = 1.0
# The profile is smoothed over this window, so clipping it leaves no jump in velocity.
PROFILE_SMOOTH_S = 0.1
# A frame counts as perturbed while the depth is this far from the episode's nominal depth.
PERTURBED_M = 0.0002


def contact_point_offset_joints(q: np.ndarray, offset_m: np.ndarray, contact_point_m: np.ndarray) -> np.ndarray:
    """The joint change that moves the contact point by ``offset_m`` (base frame) without turning the tool.

    ``contact_point_m`` is in the flange frame, as in [contact]. Damped least
    squares, so it stays bounded near a singularity.
    """

    pose = forward_kinematics(q)
    jacobian = geometric_jacobian(q)
    r = pose[:3, :3] @ np.asarray(contact_point_m, dtype=float)
    skew = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
    point = np.vstack((jacobian[:3] - skew @ jacobian[3:], jacobian[3:]))
    target = np.concatenate((np.asarray(offset_m, dtype=float), np.zeros(3)))
    return point.T @ np.linalg.solve(point @ point.T + 1e-4 * np.eye(6), target)


@dataclass(frozen=True)
class ReplayPath:
    """A demonstration's joint path on a uniform clock that starts at 0 s."""

    source: Path
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def start(self) -> np.ndarray:
        return self.positions[0].copy()

    def at(self, elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        """The demonstrated position and velocity ``elapsed`` s in; still at either end."""

        if elapsed <= 0.0:
            return self.positions[0].copy(), np.zeros(7)
        if elapsed >= self.duration:
            return self.positions[-1].copy(), np.zeros(7)
        position = np.array([np.interp(elapsed, self.times, self.positions[:, joint]) for joint in range(7)])
        velocity = np.array([np.interp(elapsed, self.times, self.velocities[:, joint]) for joint in range(7)])
        return position, velocity

    def deepened(
        self, offset_m: np.ndarray, contact_point_m: np.ndarray, ramp_s: float = DEPTH_RAMP_S
    ) -> ReplayPath:
        """The same demonstration with the contact point moved by ``offset_m`` (base frame).

        The offset eases in from the start pose and out to the end pose, both
        of which stay where the demonstration had them, and the tool keeps its
        demonstrated orientation throughout.
        """

        offset = np.asarray(offset_m, dtype=float)
        if not np.any(offset) or len(self.times) < 2:
            return self
        duration = self.duration
        stride = max(1, round(DEPTH_SAMPLE_S * PATH_RATE_HZ))
        coarse = np.unique(np.append(np.arange(0, len(self.times), stride), len(self.times) - 1))
        changes = np.stack(
            [contact_point_offset_joints(self.positions[index], offset, contact_point_m) for index in coarse]
        )
        change = np.column_stack([np.interp(self.times, self.times[coarse], changes[:, joint]) for joint in range(7)])
        edge = np.minimum(self.times, duration - self.times)
        share = np.clip(edge / ramp_s, 0.0, 1.0) if ramp_s > 0 else np.ones_like(edge)
        share = 0.5 - 0.5 * np.cos(np.pi * share)  # eases in and out with no jump in velocity
        return ReplayPath.from_samples(self.source, self.times, self.positions + share[:, None] * change)

    def with_depth(self, profile: DepthProfile) -> ReplayPath:
        """The same demonstration with the contact point ``profile.depth_m`` deeper at each moment.

        As in ``deepened``, the tool keeps its demonstrated orientation and
        the joint change is worked out along the path and interpolated.
        """

        if len(self.times) < 2 or not np.any(profile.depth_m):
            return self
        if len(profile.depth_m) != len(self.times):
            raise ValueError("the depth profile was planned for another path")
        stride = max(1, round(DEPTH_SAMPLE_S * PATH_RATE_HZ))
        coarse = np.unique(np.append(np.arange(0, len(self.times), stride), len(self.times) - 1))
        per_metre = np.stack(
            [unit_offset_joints(self.positions[index], profile.direction, profile.contact_point_m) for index in coarse]
        )
        change = np.column_stack(
            [np.interp(self.times, self.times[coarse], per_metre[:, joint]) for joint in range(7)]
        )
        return ReplayPath.from_samples(self.source, self.times, self.positions + profile.depth_m[:, None] * change)

    @classmethod
    def from_episode(cls, episode: Path) -> ReplayPath:
        """Read a finished episode's joint path, preferring the full-rate arm samples."""

        with np.load(episode / "trajectory.npz") as trajectory:
            if "raw_force_joint_position" in trajectory.files and len(trajectory["raw_force_robot_timestamp"]) >= 2:
                stamps = np.asarray(trajectory["raw_force_robot_timestamp"], dtype=np.float64)
                positions = np.asarray(trajectory["raw_force_joint_position"], dtype=np.float64)
            else:
                stamps = np.asarray(trajectory["robot_timestamp"], dtype=np.float64)
                positions = np.asarray(trajectory["joint_position"], dtype=np.float64)
            # What the gripper did, not what it was told: closing on a tool it already holds moves nothing.
            gripper = (
                np.asarray(trajectory["gripper_position"], dtype=np.float64).ravel()
                if "gripper_position" in trajectory.files
                else np.zeros(1)
            )
        if gripper.size and float(np.ptp(gripper)) > GRIPPER_MOTION:
            raise ValueError(f"{episode.name} opens or closes the gripper; only arm motion can be replayed")
        if positions.ndim != 2 or positions.shape[1] != 7 or len(positions) != len(stamps):
            raise ValueError(f"{episode.name} has no usable joint path")
        if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(stamps))):
            raise ValueError(f"{episode.name} has non-finite joint samples")
        # Keep strictly increasing controller times (a repeated sample adds nothing).
        keep = np.concatenate(([True], np.diff(stamps) > 0.0))
        stamps, positions = stamps[keep], positions[keep]
        if len(stamps) < 2:
            raise ValueError(f"{episode.name} is too short to replay")
        return cls.from_samples(episode, stamps - stamps[0], positions)

    @classmethod
    def from_samples(cls, source: Path, times: np.ndarray, positions: np.ndarray) -> ReplayPath:
        step = 1.0 / PATH_RATE_HZ
        end = float(times[-1])
        # Uniform, and ending exactly at the end: the last step is between half and one and a half steps long.
        clock = np.append(np.arange(0.0, end - 0.5 * step, step), end)
        resampled = np.column_stack([np.interp(clock, times, positions[:, joint]) for joint in range(7)])
        if len(clock) < 2:
            return cls(source, clock, resampled, np.zeros_like(resampled))
        velocity = np.gradient(resampled, clock, axis=0)
        width = max(1, round(VELOCITY_WINDOW_S * PATH_RATE_HZ))
        if width > 1 and len(clock) > width:
            padded = np.pad(velocity, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
            kernel = np.ones(width) / width
            velocity = np.column_stack([np.convolve(padded[:, joint], kernel, mode="valid") for joint in range(7)])
        return cls(source, clock, resampled, velocity)


def unit_offset_joints(q: np.ndarray, direction: np.ndarray, contact_point_m: np.ndarray) -> np.ndarray:
    """The joint change per metre of contact-point travel along ``direction`` (base frame)."""

    unit = np.asarray(direction, dtype=float)
    return contact_point_offset_joints(q, unit / np.linalg.norm(unit), contact_point_m)


def contact_point_velocity(q: np.ndarray, joint_velocity: np.ndarray, contact_point_m: np.ndarray) -> np.ndarray:
    """The contact point's linear velocity (base frame) when the joints move at ``joint_velocity``."""

    pose = forward_kinematics(q)
    jacobian = geometric_jacobian(q)
    r = pose[:3, :3] @ np.asarray(contact_point_m, dtype=float)
    skew = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
    return (jacobian[:3] - skew @ jacobian[3:]) @ np.asarray(joint_velocity, dtype=float)


def contact_point_positions(positions: np.ndarray, contact_point_m: np.ndarray) -> np.ndarray:
    """Where the contact point is, in the base frame, at each joint pose."""

    point = np.asarray(contact_point_m, dtype=float)
    out = np.empty((len(positions), 3))
    for index, q in enumerate(positions):
        pose = forward_kinematics(q)
        out[index] = pose[:3, 3] + pose[:3, :3] @ point
    return out


def _stretches(times: np.ndarray, mask: np.ndarray, merge_s: float, min_s: float) -> list[tuple[float, float]]:
    """The (start, end) times of the runs of ``mask``, with brief gaps bridged and brief runs dropped."""

    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(int)))
    merged: list[tuple[float, float]] = []
    for first, after in zip(edges[::2], edges[1::2]):
        start, end = float(times[first]), float(times[after - 1])
        if merged and start - merged[-1][1] < merge_s:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [(start, end) for start, end in merged if end - start >= min_s]


def work_band(height: np.ndarray) -> np.ndarray:
    """Where the tool is down at its work: within WORK_BAND_M of the lowest tenth of its heights."""

    return height <= np.percentile(height, WORK_BAND_PERCENTILE) + WORK_BAND_M


def working_stretches(times: np.ndarray, height: np.ndarray) -> list[tuple[float, float]]:
    """When the tool is on the work, judged from its height alone, as (start, end) times.

    ``height`` is how far the contact point is from the work, against the
    direction of "deeper". Each visit to the work band counts from the moment
    the tool is within WORK_ONSET_M of the lowest it gets on that visit, which
    is about when a descending tool lands. Used when the demonstration has no
    gel signal to say when it touched.
    """

    if len(times) < 2:
        return []
    out = []
    for start, end in _stretches(times, work_band(height), WORK_MERGE_S, WORK_MIN_S):
        inside = (times >= start) & (times <= end)
        landed = inside & (height <= height[inside].min() + WORK_ONSET_M)
        onset = float(times[np.flatnonzero(landed)[0]])
        if end - onset >= WORK_MIN_S:
            out.append((onset, end))
    return out


def demo_contact_stretches(
    episode: Path, contact_point_m: np.ndarray, direction: np.ndarray
) -> list[tuple[float, float]] | None:
    """When the demonstration's gel says the tool was on the work, on the replay path's clock.

    Contact is a marker shift above CONTACT_SHIFT_PX while the tool is in its
    work band (a hand brushing the gel while the tool is up does not count).
    None when the demonstration has no usable gel signal.
    """

    from fr3_demo.convert_lerobot import tactile_deformation

    try:
        result = tactile_deformation(episode)
    except (OSError, KeyError, ValueError):
        return None
    if isinstance(result, str):
        return None
    deformation, tracked = result
    with np.load(episode / "trajectory.npz") as trajectory:
        rows = np.asarray(trajectory["robot_timestamp"], dtype=np.float64)
        joints = np.asarray(trajectory["joint_position"], dtype=np.float64)
        raw = "raw_force_joint_position" in trajectory.files and len(trajectory["raw_force_robot_timestamp"]) >= 2
        origin = float(trajectory["raw_force_robot_timestamp"][0]) if raw else float(rows[0])
    if len(rows) < 2 or len(deformation) != len(rows) or float(np.mean(tracked)) < 0.5:
        return None
    unit = np.asarray(direction, dtype=float)
    height = -(contact_point_positions(joints, contact_point_m) @ (unit / np.linalg.norm(unit)))
    touching = (np.hypot(deformation[:, 0], deformation[:, 1]) > CONTACT_SHIFT_PX) & work_band(height)
    return _stretches(rows - origin, touching, WORK_MERGE_S, WORK_MIN_S)


@dataclass(frozen=True)
class DepthProfile:
    """How far beyond the demonstration the replay's contact point is told to be, moment by moment.

    Every replay gets its own: a nominal depth, and errors around it that are
    there when the tool lands and then die away. The replay is open loop, so
    on its own the gel only ever shows the result of the motion. With these
    errors the recording also shows the tool too shallow or too deep and the
    motion that puts it right: what a policy that reads touch has to learn.
    """

    times: np.ndarray
    depth_m: np.ndarray
    nominal_m: np.ndarray
    contact: np.ndarray
    building: np.ndarray
    direction: np.ndarray
    contact_point_m: np.ndarray
    events: tuple[tuple[float, float], ...]
    seed: int | None
    settings: dict[str, Any]

    @property
    def perturbation_m(self) -> np.ndarray:
        """How far the depth is from the episode's nominal depth."""

        return self.depth_m - self.nominal_m

    @property
    def perturbed(self) -> np.ndarray:
        return np.abs(self.perturbation_m) > PERTURBED_M

    def summary(self) -> dict[str, Any]:
        return {
            "nominal_mm": round(float(self.nominal_m.max()) * 1000.0, 3),
            "min_mm": round(float(self.depth_m.min()) * 1000.0, 3),
            "max_mm": round(float(self.depth_m.max()) * 1000.0, 3),
            "direction": np.round(self.direction, 6).tolist(),
            "seed": self.seed,
            "events": [[round(time_s, 3), round(amplitude * 1000.0, 3)] for time_s, amplitude in self.events],
            "contact_s": round(float(np.sum(self.contact)) / PATH_RATE_HZ, 2),
            **self.settings,
        }

    def save(self, episode: Path) -> Path:
        """Write the profile next to the replay's recording, on the replay's own clock (0 s at its start)."""

        target = episode / "replay_profile.npz"
        np.savez(
            target,
            time_s=self.times,
            depth_m=self.depth_m,
            nominal_m=self.nominal_m,
            perturbation_m=self.perturbation_m,
            perturbed=self.perturbed,
            building=self.building,
            contact=self.contact,
            direction=self.direction,
            contact_point_m=self.contact_point_m,
            event_time_s=np.array([time_s for time_s, _ in self.events], dtype=np.float64),
            event_amplitude_m=np.array([amplitude for _, amplitude in self.events], dtype=np.float64),
        )
        return target


def plan_depth_profile(
    path: ReplayPath,
    contact_point_m: np.ndarray,
    direction: np.ndarray,
    *,
    depth_range_m: tuple[float, float],
    perturb_m: float = 0.0,
    decay_s: float = 1.0,
    every_s: float = 4.0,
    seed: int | None = None,
    stretches: list[tuple[float, float]] | None = None,
    ramp_s: float = DEPTH_RAMP_S,
    max_depth_m: float = MAX_DEPTH_M,
) -> DepthProfile:
    """Draw one replay's depth profile.

    The nominal depth is drawn from ``depth_range_m`` and eases in and out at
    the path's two ends, as a fixed offset does. Each time the tool lands
    (``stretches``, or the path's own height when None) an error of half to
    all of ``perturb_m``, either way, is already there, built up in the air, and dies
    away over ``decay_s`` from the landing on; further errors follow about
    every ``every_s`` while the tool stays down. ``building`` marks the
    moments an error is being put in or held while the tool is down: there
    the commanded motion ignores what the gel shows, so those frames are not
    ones to learn from. ``events`` lists (the moment the error is let go, its
    size). The total stays between zero and ``max_depth_m``.
    """

    rng = np.random.default_rng(seed)
    unit = np.asarray(direction, dtype=float)
    unit = unit / np.linalg.norm(unit)
    point = np.asarray(contact_point_m, dtype=float)
    times = path.times
    low, high = sorted(float(value) for value in depth_range_m)
    nominal = float(rng.uniform(low, high)) if high > low else low
    edge = np.minimum(times, path.duration - times)
    share = np.clip(edge / ramp_s, 0.0, 1.0) if ramp_s > 0 else np.ones_like(edge)
    share = 0.5 - 0.5 * np.cos(np.pi * share)

    source = "given"
    if stretches is None:
        source = "height"
        stride = max(1, round(DEPTH_SAMPLE_S * PATH_RATE_HZ))
        coarse = np.unique(np.append(np.arange(0, len(times), stride), len(times) - 1))
        height = -(contact_point_positions(path.positions[coarse], point) @ unit)
        stretches = working_stretches(times[coarse], height)
    contact = np.zeros(len(times), dtype=bool)
    for start, end in stretches:
        contact |= (times >= start) & (times <= end)

    events: list[tuple[float, float]] = []
    perturbation = np.zeros_like(times)
    building = np.zeros(len(times), dtype=bool)

    def add(amplitude: float, rise_from: float, rise_to: float, release: float) -> None:
        """An error that builds over [rise_from, rise_to], holds, and dies away from ``release``."""

        events.append((release, amplitude))
        span = max(rise_to - rise_from, 1e-6)
        rise = 0.5 - 0.5 * np.cos(np.pi * np.clip((times - rise_from) / span, 0.0, 1.0))
        shape = np.where(times <= release, rise, np.exp(-np.maximum(times - release, 0.0) / decay_s))
        nonlocal perturbation, building
        perturbation = perturbation + amplitude * shape
        building |= (times > rise_from) & (times <= release)

    def error() -> float:
        """An error of either sign and at least half of ``perturb_m``: one too small to see teaches nothing."""

        return float(rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 1.0) * perturb_m)

    if perturb_m > 0.0:
        free_from = 0.0  # the end of the stretch before: no error is built while the tool is still on the work
        for start, end in stretches:
            # The landing error: built in the air and held, so the motion just before landing does not give it away.
            rise_to = max(start - PERTURB_LEAD_S, free_from)
            rise_from = max(rise_to - PERTURB_RISE_S, free_from)
            if start - rise_from >= 0.5 * PERTURB_RISE_S:
                add(error(), rise_from, min(rise_to, start), start)
            # Errors while the tool is down: built, held (so the motion before the correction is the nominal one),
            # then released. The build and the hold are marked, see ``building``.
            release = start + every_s * float(rng.uniform(0.75, 1.25)) + PERTURB_RISE_S + PERTURB_HOLD_S
            while release <= end - PERTURB_TAIL_S:
                add(
                    error(),
                    release - PERTURB_HOLD_S - PERTURB_RISE_S,
                    release - PERTURB_HOLD_S,
                    release,
                )
                release += every_s * float(rng.uniform(0.75, 1.25)) + PERTURB_RISE_S + PERTURB_HOLD_S
            free_from = end
    depth = np.clip(share * (nominal + perturbation), 0.0, max_depth_m)
    width = max(1, round(PROFILE_SMOOTH_S * PATH_RATE_HZ))
    if width > 1 and len(depth) > width:
        padded = np.pad(depth, (width // 2, width - 1 - width // 2), mode="edge")
        depth = np.convolve(padded, np.ones(width) / width, mode="valid")
    return DepthProfile(
        times=times.copy(),
        depth_m=depth,
        nominal_m=share * nominal,
        contact=contact,
        building=building & contact,
        direction=unit,
        contact_point_m=point,
        events=tuple(events),
        seed=seed,
        settings={
            "range_mm": [round(low * 1000.0, 3), round(high * 1000.0, 3)],
            "perturb_mm": round(perturb_m * 1000.0, 3),
            "decay_s": decay_s,
            "every_s": every_s,
            "ramp_s": ramp_s,
            "limit_mm": round(max_depth_m * 1000.0, 3),
            "contact_from": source,
        },
    )


def replay_command_terms(
    path: ReplayPath, elapsed: float, q: np.ndarray, max_speed: float, gain: float = PATH_GAIN
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The command and what it is made of: (command, feedforward, feedback, scale).

    The feedforward is the path's own velocity and the feedback the pull back
    onto it; the command is their sum times ``scale``, which is below one
    only when the sum would pass ``max_speed``.
    """

    reference, velocity = path.at(elapsed)
    feedback = gain * (reference - np.asarray(q, dtype=float))
    command = velocity + feedback
    peak = float(np.max(np.abs(command)))
    scale = max_speed / peak if peak > max_speed else 1.0
    return command * scale, velocity, feedback, scale


def replay_command(
    path: ReplayPath, elapsed: float, q: np.ndarray, max_speed: float, gain: float = PATH_GAIN
) -> np.ndarray:
    """The joint velocity that follows the demonstration from measured ``q``.

    Scaled as a whole, not per joint, when it would pass ``max_speed``, so
    the arm keeps the demonstrated direction while it catches up.
    """

    return replay_command_terms(path, elapsed, q, max_speed, gain)[0]


@dataclass(frozen=True)
class ReplayOutcome:
    completed: bool
    reason: str | None
    duration_s: float
    max_path_error_rad: float
    by_operator: bool = False
    # What was commanded at each tick, split into its two terms; see save_command_terms.
    terms: dict[str, np.ndarray] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "completed": self.completed,
            "stopped_because": self.reason,
            "stopped_by_operator": self.by_operator,
            "duration_s": round(self.duration_s, 3),
            "max_path_error_rad": round(self.max_path_error_rad, 4),
        }


def run_replay(
    robot: Any,
    path: ReplayPath,
    *,
    rate_hz: float,
    max_speed: float,
    max_path_error: float,
    gain: float = PATH_GAIN,
    gel_guard: Any | None = None,
    stop_reason: Callable[[], str | None] | None = None,
    on_command: Callable[[np.ndarray], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ReplayOutcome:
    """Stream the demonstration from its start pose, which the arm must already be at.

    It ends at the demonstration's end once the arm has settled. It stops
    early when the operator asks (``stop_reason``), when the gel guard
    objects, when the arm is pushed further than ``max_path_error`` off the
    path (something is in the way), or when Bamboo ends the stream itself (its
    contact guard). A guard stop yields the stream, so the arm goes soft and
    the load falls, rather than freezing it in place.
    """

    period = 1.0 / rate_hz
    started = clock()
    worst = 0.0
    zero = np.zeros(7)
    ticks: list[tuple[float, float, np.ndarray, np.ndarray, float]] = []

    def record(command: np.ndarray) -> None:
        if on_command is not None:
            on_command(command)

    def terms() -> dict[str, np.ndarray]:
        return {
            "host_time_s": np.array([tick[0] for tick in ticks], dtype=np.float64),
            "elapsed_s": np.array([tick[1] for tick in ticks], dtype=np.float64),
            "feedforward": np.array([tick[2] for tick in ticks], dtype=np.float64).reshape(-1, 7),
            "feedback": np.array([tick[3] for tick in ticks], dtype=np.float64).reshape(-1, 7),
            "scale": np.array([tick[4] for tick in ticks], dtype=np.float64),
        }

    def stopped(reason: str, *, yielding: bool, by_operator: bool = False) -> ReplayOutcome:
        record(zero)
        try:
            if yielding:
                robot.yield_stream(reason)
            else:
                robot.stream_velocity(zero)
        except RuntimeError:
            pass  # the stream has already ended; the reason we have is the one that matters
        return ReplayOutcome(False, reason, clock() - started, worst, by_operator, terms())

    while True:
        tick = clock()
        elapsed = tick - started
        if stop_reason is not None:
            reason = stop_reason()
            if reason is not None:
                return stopped(reason, yielding=False, by_operator=True)
        if gel_guard is not None:
            reason = gel_guard.check()
            if reason is not None:
                return stopped(reason, yielding=True)
        q = np.asarray(robot.state()["qpos"], dtype=float)
        reference, _ = path.at(elapsed)
        error = float(np.max(np.abs(reference - q)))
        worst = max(worst, error)
        if error > max_path_error:
            return stopped(
                f"the arm was pushed {error:.3f} rad off the demonstration's path (limit {max_path_error:.3f}): "
                "something is in the way",
                yielding=True,
            )
        if elapsed >= path.duration and (error <= SETTLE_TOLERANCE_RAD or elapsed >= path.duration + SETTLE_TIMEOUT_S):
            record(zero)
            robot.stream_velocity(zero)
            return ReplayOutcome(True, None, elapsed, worst, terms=terms())
        command, feedforward, feedback, scale = replay_command_terms(path, elapsed, q, max_speed, gain)
        ticks.append((tick, elapsed, feedforward, feedback, scale))
        record(command)
        try:
            robot.stream_velocity(command)
        except RuntimeError as error:
            # Bamboo ended the stream: its contact guard tripped, or the arm faulted.
            record(zero)
            return ReplayOutcome(False, str(error), clock() - started, worst, terms=terms())
        remaining = period - (clock() - tick)
        if remaining > 0:
            sleep(remaining)


def save_command_terms(replay: Path, outcome: ReplayOutcome) -> Path | None:
    """Write what the replay commanded, term by term, next to its recording.

    The recorded action is the sum. Kept apart, the feedforward is the motion
    the replay was asked to make (the demonstration plus its depth profile)
    and the feedback is how hard it had to pull to make it, which under
    contact is the push on the work. ``host_time_s`` is on the clock of the
    recording's ``action_joint_host_timestamp``.
    """

    if outcome.terms is None or not len(outcome.terms["elapsed_s"]):
        return None
    target = replay / "replay_command.npz"
    np.savez(target, **outcome.terms)
    return target


def link_replay(demo: Path, replay: Path, outcome: ReplayOutcome, settings: dict[str, Any]) -> None:
    """Note in both episodes' metadata which replay belongs to which demonstration, and how it went."""

    import json

    from fr3_demo.recording import update_episode_metadata

    update_episode_metadata(replay, replay={**outcome.summary(), **settings})
    earlier = json.loads((demo / "metadata.json").read_text(encoding="utf-8")).get("replays", [])
    update_episode_metadata(demo, replays=[*earlier, {"episode": replay.name, "completed": outcome.completed}])
