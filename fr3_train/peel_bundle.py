"""Round-2 peel bundle helpers (2026-11-13), numpy + json only so the unit tests run without openpi / jax.

Used by serve_peel.py and the zmq peel loader."""

from __future__ import annotations

import json
import pathlib

import numpy as np

DEFAULT_ASSET_ID = "fitz0401/fr3_peel_mix"
GRIPPER_DIMS = (7, 15, 23)  # gripper entries of the State and History segments
# Prompt segment names in state order, as training's DroidInputsSegmented (observation/absent_segments uses these).
SEGMENT_NAMES = ("state", "history", "force", "tactile")


def bundle_absent_segments(checkpoint_dir: str) -> tuple[str, ...]:
    """Round 3 (pi05_peel3_*, 2026-11-26): segments the bundle declares absent at run time (BUNDLE.json
    `absent_segments`, e.g. ["force", "tactile"] for the no-touch condition of the dropout-trained arm). They are left
    out of the prompt exactly as training's declared absence does; the robot keeps sending raw force and tactile.
    Empty when the bundle names none (rounds 1 and 2: every segment present)."""
    path = pathlib.Path(checkpoint_dir) / "BUNDLE.json"
    names = json.loads(path.read_text()).get("absent_segments", []) if path.is_file() else []
    unknown = [n for n in names if n not in SEGMENT_NAMES]
    if unknown:
        raise ValueError(f"{path}: unknown absent_segments {unknown}; known {list(SEGMENT_NAMES)}")
    return tuple(n for n in SEGMENT_NAMES if n in names)


# Client camera keys in slot order (serve_peel.CAMERA_SLOTS).
CAMERA_KEYS = ("exterior_image_1_left", "wrist_image_left", "exterior_image_2_left")


def bundle_absent_cameras(checkpoint_dir: str) -> tuple[str, ...]:
    """Round 3 (2026-11-26): cameras the bundle declares absent at run time (BUNDLE.json `absent_cameras`, client
    camera keys, e.g. ["wrist_image_left"]). Their picture is replaced by zeros and their image mask switched off,
    exactly as training's GroupDropout / DroidInputs represent an absent camera; the robot keeps sending the frames."""
    path = pathlib.Path(checkpoint_dir) / "BUNDLE.json"
    names = json.loads(path.read_text()).get("absent_cameras", []) if path.is_file() else []
    unknown = [n for n in names if n not in CAMERA_KEYS]
    if unknown:
        raise ValueError(f"{path}: unknown absent_cameras {unknown}; known {list(CAMERA_KEYS)}")
    return tuple(n for n in CAMERA_KEYS if n in names)


def bundle_asset_id(checkpoint_dir: str) -> str:
    """The norm-stats asset the bundle ships (assets/<org>/<name>/norm_stats.json): round 1 fitz0401/fr3_peel_mix,
    round 2 fitz0401/fr3_peel2_mix. Falls back to DEFAULT_ASSET_ID when there is not exactly one."""
    found = sorted(p.parent.relative_to(pathlib.Path(checkpoint_dir) / "assets").as_posix()
                   for p in (pathlib.Path(checkpoint_dir) / "assets").glob("*/*/norm_stats.json"))
    return found[0] if len(found) == 1 else DEFAULT_ASSET_ID


def pinned_gripper(checkpoint_dir: str, q01: np.ndarray, q99: np.ndarray) -> float:
    """The gripper value fed to the model whatever reading arrives (the peeler stays clamped).

    Round 1 (fr3_peel_mix): every training frame read 0.12334802, so the norm stats hold one constant and that is fed.
    Round 2 (fr3_peel2_mix, new mount): the reading is constant within an episode but one of three quantisation steps
    (0.2863 / 0.2907 / 0.2952) from grasp to grasp, so the bundle names the value (BUNDLE.json `held_gripper`, the most
    frequent training value) and it must lie inside the training range."""
    held = q01[list(GRIPPER_DIMS)]
    if np.all(held == q99[list(GRIPPER_DIMS)]) and np.all(held == held[0]):
        return float(held[0])
    path = pathlib.Path(checkpoint_dir) / "BUNDLE.json"
    value = json.loads(path.read_text()).get("held_gripper") if path.is_file() else None
    if value is None:
        raise ValueError(f"gripper norm stats are not one constant ({q01[list(GRIPPER_DIMS)]} / {q99[list(GRIPPER_DIMS)]}) "
                         f"and {path} names no held_gripper: the server cannot choose the pinned value")
    value = float(value)
    if not np.all((q01[list(GRIPPER_DIMS)] <= value) & (value <= q99[list(GRIPPER_DIMS)])):
        raise ValueError(f"held_gripper {value} lies outside the training range {q01[list(GRIPPER_DIMS)]} .. "
                         f"{q99[list(GRIPPER_DIMS)]}")
    return value


# Switch experiments (peel-v3sw, 2026-12-25): an observation may carry the 24 force inputs the model is to be FED in
# place of the ones computed from the raw arm stream (touch injection / touch withholding, fr3_pi05/touch_override.py).
# The raw stream is still required and checked as always; the server echoes both what it measured and what it fed.
FORCE_OVERRIDE_KEY = "observation/force_override"


def select_force(measured: np.ndarray, override) -> tuple[np.ndarray, bool]:
    """The force inputs fed to the model: `override` when the observation carries one, else `measured`.

    `override` must be the same number of finite values as `measured` (4 bins x fx fy fz mx my mz, oldest bin first,
    the layout of force_features.window_features()["force"] and of training's observation/force)."""
    measured = np.asarray(measured, dtype=np.float32).reshape(-1)
    if override is None:
        return measured, False
    fed = np.asarray(override, dtype=np.float32).reshape(-1)
    if fed.shape != measured.shape or not np.all(np.isfinite(fed)):
        raise ValueError(f"{FORCE_OVERRIDE_KEY} must be {measured.shape[0]} finite values, got shape {np.shape(override)}")
    return fed, True
