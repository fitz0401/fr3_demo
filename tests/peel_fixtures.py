"""Synthetic peeling sessions for the peel-check tests: a demonstration that scrapes, and its deepened replay.

The physics is the least that makes the checks meaningful: the fruit's top is
at a height the joints do not know (band + shim + the lemon's own size), the
demonstration lands on it and drags along it, the replay follows the same
path deeper by its depth profile, and the gel's shift grows with how far the
blade is below the surface. The surface is wherever the demonstration scraped.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fr3_demo.replay import (
    ReplayPath,
    contact_point_positions,
    plan_depth_profile,
    unit_offset_joints,
)

START = np.array([-0.047, -0.735, -0.028, -2.278, -0.007, 1.578, 0.031])
POINT = np.array([0.0, 0.0, 0.2])
DOWN = np.array([0.0, 0.0, -1.0])
FORWARD = np.array([1.0, 0.0, 0.0])
ROW_HZ = 15.0
CAMERAS = ("exterior_image_left", "exterior_image_2_left", "wrist_image")


def scrape_path(surface_drop_m: float, strokes: int, rng: np.random.Generator, source: Path) -> ReplayPath:
    """Down to a surface ``surface_drop_m`` below the start, ``strokes`` drags along it, and back up."""

    knots_t, knots_z, knots_x = [0.0, 1.5], [0.0, 0.0], [0.0, 0.0]
    clock = 1.5
    for _ in range(strokes):
        land = clock + rng.uniform(2.5, 3.5)
        drag = land + rng.uniform(5.0, 8.0)
        lift = drag + 1.5
        knots_t += [land, drag, lift]
        knots_z += [surface_drop_m, surface_drop_m + rng.uniform(-0.002, 0.002), surface_drop_m - 0.05]
        knots_x += [knots_x[-1], knots_x[-1] + 0.05, knots_x[-1] + 0.05]
        clock = lift
    knots_t += [clock + 2.0]
    knots_z += [0.0]
    knots_x += [knots_x[-1]]
    times = np.arange(0.0, knots_t[-1], 0.005)
    drop = np.interp(times, knots_t, knots_z)
    along = np.interp(times, knots_t, knots_x)
    # A hand does not move in straight lines: a slow wobble the joints' history cannot extrapolate exactly.
    drop = drop + 0.0006 * np.sin(2 * np.pi * times / rng.uniform(1.5, 3.0) + rng.uniform(0, 6.28))
    joints = (
        START
        + np.outer(drop, unit_offset_joints(START, DOWN, POINT))
        + np.outer(along, unit_offset_joints(START, FORWARD, POINT))
    )
    return ReplayPath.from_samples(source, times, joints)


def write_pair(
    session: Path,
    index: int,
    plan: dict,
    *,
    seed: int,
    perturb_mm: float = 1.5,
    depth_range_mm: tuple[float, float] = (2.0, 3.0),
    gel_px_per_mm: float = 0.6,
    gel_noise_px: float = 0.05,
    gel_follows_depth: bool = True,
    peeled: bool | None = True,
    completed: bool = True,
    tracked_share: float = 1.0,
    shear_deg: float = 90.0,
    start_force_n: float = 2.0,
    strokes: int = 2,
    register_plan: bool = True,
    decay_s: float = 1.0,
    every_s: float = 4.0,
) -> Path:
    """Write one demonstration and its replay into ``session``; returns the replay's folder."""

    rng = np.random.default_rng(seed)
    demo = session / f"episode_{2 * index:06d}"
    replay = session / f"episode_{2 * index + 1:06d}"
    for folder in (demo, replay):
        folder.mkdir(parents=True)
    (demo / "metadata.json").write_text(json.dumps({"episode_index": 2 * index, "peel_plan": plan}))

    # What the joints cannot know: where the fruit's top is.
    lemon_mm = {"small": -4.0, "medium": 0.0, "large": 4.0}[plan["lemon"]] + rng.normal(0.0, 1.5)
    surface_drop = 0.10 - (plan["band_mm"] + plan["shim_mm"] + lemon_mm) / 1000.0
    path = scrape_path(surface_drop, strokes, rng, demo)
    surface = float(contact_point_positions(START[None], POINT)[0, 2]) - surface_drop
    height = contact_point_positions(path.positions[::10], POINT)[:, 2]
    touching = np.repeat(height <= surface + 0.0012, 10)[: len(path.times)]
    edges = np.flatnonzero(np.diff(np.concatenate(([False], touching, [False])).astype(int)))
    stretches = [(float(path.times[a]), float(path.times[b - 1])) for a, b in zip(edges[::2], edges[1::2])]
    profile = plan_depth_profile(
        path,
        POINT,
        DOWN,
        depth_range_m=(depth_range_mm[0] / 1000.0, depth_range_mm[1] / 1000.0),
        perturb_m=perturb_mm / 1000.0,
        decay_s=decay_s,
        every_s=every_s,
        seed=seed,
        stretches=stretches,
    )
    deep = path.with_depth(profile)

    rows = np.arange(0.0, deep.duration, 1.0 / ROW_HZ)
    joints = np.column_stack([np.interp(rows, deep.times, deep.positions[:, joint]) for joint in range(7)])
    joints = joints + rng.normal(0.0, 2e-5, joints.shape)
    # The demonstration scrapes the surface, so the replay is below it by exactly its told depth (the fruit is not
    # perfectly even: a slow 0.15 mm ripple), and above it wherever the demonstration was.
    on_work = np.zeros(len(rows), dtype=bool)
    for start, end in stretches:
        on_work |= (rows >= start) & (rows <= end)
    ripple = 0.15 * np.sin(2 * np.pi * rows / rng.uniform(2.0, 4.0) + rng.uniform(0, 6.28))
    below_mm = np.where(on_work, np.interp(rows, profile.times, profile.depth_m) * 1000.0 + ripple, -5.0)
    if not gel_follows_depth:
        below_mm = np.where(on_work, float(np.mean(depth_range_mm)) + ripple, -5.0)
    shift = np.clip(below_mm, 0.0, None) * gel_px_per_mm + rng.normal(0.0, gel_noise_px, len(rows))
    shift = np.where(below_mm > 0.0, np.abs(shift) + 0.25, np.abs(rng.normal(0.0, 0.03, len(rows))))
    angle = np.radians(shear_deg) + rng.normal(0.0, 0.05, len(rows))
    deformation = np.column_stack((shift * np.cos(angle), shift * np.sin(angle), 0.002 * shift, 0.001 * shift))
    tracked = (rng.uniform(size=len(rows)) < tracked_share).astype(np.float32)

    host = 1000.0 + rows
    np.savez(
        replay / "trajectory.npz",
        robot_timestamp=50.0 + rows,
        host_monotonic_timestamp=host,
        joint_position=joints,
        raw_force_joint_torque=np.zeros((len(rows), 7)),
        external_wrench=np.tile([0.0, 0.0, -start_force_n, 0.0, 0.0, 0.0], (len(rows), 1))
        + rng.normal(0.0, 0.05, (len(rows), 6)),
    )
    np.savez(replay / "peel_check_cache.npz", deformation=deformation.astype(np.float32), tracked=tracked[:, None])
    profile.save(replay)
    ticks = np.arange(0.0, deep.duration, 1.0 / 30.0)
    np.savez(
        replay / "replay_command.npz",
        host_time_s=1000.0 + ticks,
        elapsed_s=ticks,
        feedforward=np.column_stack([np.interp(ticks, deep.times, deep.velocities[:, joint]) for joint in range(7)]),
        feedback=np.zeros((len(ticks), 7)),
        scale=np.ones(len(ticks)),
    )
    for camera in CAMERAS:
        (replay / "frames" / camera).mkdir(parents=True)
        for row in range(len(rows)):
            (replay / "frames" / camera / f"frame_{row:06d}.jpg").touch()
    (replay / "sync_report.json").write_text(json.dumps({"valid": True, "violations": []}))
    metadata = {
        "episode_index": 2 * index + 1,
        "replay_of": demo.name,
        "replay": {
            "completed": completed,
            "stopped_because": None if completed else "the gel guard",
            "depth_offset_m": (DOWN * float(profile.nominal_m.max())).tolist(),
            "contact_limits": {"contact_point": POINT.tolist()},
            "depth_profile": profile.summary(),
        },
    }
    if register_plan:
        metadata["peel_plan"] = plan
    if peeled is not None:
        metadata["peel_outcome"] = {"peeled": peeled, "peel_length_cm": 6.0 if peeled else 0.0}
    (replay / "metadata.json").write_text(json.dumps(metadata))
    return replay
