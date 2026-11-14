"""Is the replay just recorded usable, and is the set so far worth training on?

Run on the collection machine after every replay (the collector does it by
itself with --plan). It answers two questions, in this order:

1. This episode: usable, or record the configuration again, and why.
   E1 the recording is complete; E2 the gel kept its markers; E3 the replay
   did peel; E4 the depth the replay was told shows in the gel; E5 the
   recording shows a depth error and the motion that puts it right; E6 the
   height matches the collection sheet; E7 the tool and the gel sit as they
   did in the first episodes.
2. The set so far: S1 does touch say something about the action, around the
   moments the tool lands, that the joints, their history, the height band
   and the place do not; S2 does the
   height at which the blade lands vary within a band; S3 what is collected
   and what is left; S4 how many episodes were usable, and what failed.

Every result is appended to peel3_ledger.csv next to the sheet, and the set's
state is written to peel3_status.json. Needs numpy; the gel signal needs
OpenCV, as recording it does. No GPU, no network.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fr3_demo.replay import (
    CONTACT_SHIFT_PX,
    contact_point_positions,
    contact_point_velocity,
    work_band,
)

LEDGER_NAME = "peel3_ledger.csv"
STATUS_NAME = "peel3_status.json"
CACHE_NAME = "peel_check_cache.npz"
CAMERAS = ("exterior_image_left", "exterior_image_2_left", "wrist_image")

# --- pass lines; fixed before the first pilot episode -------------------------------------------------------------
TRACKED_MIN = 0.90  # E2: share of rows whose gel markers were followed
RESIDUAL_FACTOR = 2.0  # E2: gel shift left after the tool lifts, against the reference episodes
CONTACT_SHARE_MIN = 0.80  # E3: share of the planned contact in which the gel shows contact
DEPTH_VARIATION_MM = 0.25  # E4/E5 need the told depth to vary at least this much while the tool is down
DEPTH_CORR_MIN = 0.5  # E4: gel shift against told depth, the slow trend of each stretch removed
CORRECTION_CORR_MAX = -0.3  # E5: gel deviation against the told depth velocity after an error is let go
BAND_TOLERANCE_MM = 12.0  # E6: landing height against the other episodes of the same band
WRENCH_TOLERANCE_N = 1.5  # E7: force at the start pose against the reference episodes
SHEAR_TOLERANCE_DEG = 30.0  # E7: direction of the gel's shear in contact against the reference episodes
REFERENCE_EPISODES = 3  # E2/E7 compare with the first usable episodes
SET_MIN_EPISODES = 6  # the set's own checks start here
INFO_GAIN_MIN = 0.05  # S1: R^2 that touch adds (set 2, where touch was not needed, gave 0.015)
HEIGHT_SD_MIN_MM = 1.0  # S2: spread of the landing height within a band
USABLE_SHARE_MIN = 0.70  # S4
# S1's regression, as in the analysis of set 2: ridge on standardised features, one episode left out at a time.
RIDGE = 10.0
HISTORY_ROWS = (3, 5)
HORIZON_ROWS = 8
BOOTSTRAP = 500
# S1 is judged on the rows within this many of a landing (two thirds of a second either side at 15 Hz). That is
# where touch has something to say that the joints do not: the height of the fruit's top is not known, so only
# the gel tells that the tool has arrived. While the tool stays down, a correction already under way is carried
# by the joints' own history, with or without touch (simulated with an ideal gel: touch adds 0.00 there, 0.08
# around the landings).
LANDING_ROWS = 10


@dataclass
class Check:
    name: str
    question: str
    ok: bool | None  # None: could not be judged on this episode (not a failure)
    detail: str
    advice: str = ""
    stop: bool = False  # a failure that means "stop collecting", not "record this one again"

    def __post_init__(self) -> None:
        # Comparisons of numpy numbers give numpy booleans, and "is False" must hold for those too.
        self.ok = None if self.ok is None else bool(self.ok)


@dataclass
class EpisodeResult:
    replay: Path
    plan: dict[str, Any]
    checks: list[Check]
    numbers: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def verdict(self) -> str:
        failed = [check for check in self.checks if check.ok is False]
        if any(check.stop for check in failed):
            return "stop"
        return "redo" if failed else "usable"

    @property
    def reasons(self) -> list[str]:
        return [f"{check.name} {check.detail}" for check in self.checks if check.ok is False]


# ----------------------------------------------------------------------------------------------------------------
# Reading one replay
# ----------------------------------------------------------------------------------------------------------------


def _nearest(times: np.ndarray, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    index = np.clip(np.searchsorted(grid, times), 1, len(grid) - 1)
    index = np.where(np.abs(times - grid[index - 1]) <= np.abs(grid[index] - times), index - 1, index)
    return values[index]


def gel_signal(episode: Path) -> tuple[np.ndarray, np.ndarray] | str:
    """The gel's marker shift per row, and whether the markers were followed; cached, it is the slow part."""

    cache = episode / CACHE_NAME
    if cache.exists():
        with np.load(cache) as stored:
            return np.asarray(stored["deformation"]), np.asarray(stored["tracked"]).ravel()
    from fr3_demo.convert_lerobot import tactile_deformation

    result = tactile_deformation(episode)
    if isinstance(result, str):
        return result
    deformation, tracked = result
    try:
        np.savez(cache, deformation=deformation, tracked=tracked)
    except OSError:
        pass
    return deformation, tracked.ravel()


def episode_rows(replay: Path) -> dict[str, Any]:
    """Everything the checks need from one replay, one value per recorded row.

    Raises ValueError with the reason when the recording cannot be read at
    all; a missing depth profile, command log or gel signal is reported in
    ``missing`` instead, so that the checks can say which.
    """

    try:
        metadata = json.loads((replay / "metadata.json").read_text(encoding="utf-8"))
        with np.load(replay / "trajectory.npz") as stored:
            trajectory = {key: np.asarray(stored[key]) for key in stored.files}
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"{replay.name} cannot be read: {error}") from error
    rows: dict[str, Any] = {"metadata": metadata, "missing": [], "keys": sorted(trajectory)}
    joints = np.asarray(trajectory["joint_position"], dtype=np.float64)
    host = np.asarray(trajectory.get("host_monotonic_timestamp", trajectory["robot_timestamp"]), dtype=np.float64)
    rows["joints"] = joints
    rows["count"] = len(joints)

    settings = metadata.get("replay") or {}
    point = np.asarray((settings.get("contact_limits") or {}).get("contact_point", [0.0, 0.0, 0.2]), dtype=float)
    direction = np.asarray(settings.get("depth_offset_m", [0.0, 0.0, -1.0]), dtype=float)
    direction = direction / np.linalg.norm(direction) if np.any(direction) else np.array([0.0, 0.0, -1.0])

    elapsed = np.asarray(trajectory["robot_timestamp"], dtype=np.float64) - float(trajectory["robot_timestamp"][0])
    feedforward = None
    if (replay / "replay_command.npz").exists():
        with np.load(replay / "replay_command.npz") as stored:
            if len(stored["host_time_s"]) >= 2:
                elapsed = np.interp(host, stored["host_time_s"], stored["elapsed_s"])
                feedforward = np.column_stack(
                    [np.interp(elapsed, stored["elapsed_s"], stored["feedforward"][:, joint]) for joint in range(7)]
                )
    else:
        rows["missing"].append("replay_command.npz")
    rows["elapsed"] = elapsed

    if (replay / "replay_profile.npz").exists():
        with np.load(replay / "replay_profile.npz") as stored:
            grid = np.asarray(stored["time_s"])
            direction = np.asarray(stored["direction"], dtype=float)
            point = np.asarray(stored["contact_point_m"], dtype=float)
            rows["depth"] = np.interp(elapsed, grid, stored["depth_m"])
            rows["nominal"] = np.interp(elapsed, grid, stored["nominal_m"])
            rows["depth_rate"] = np.interp(elapsed, grid, np.gradient(stored["depth_m"], grid))
            rows["planned_contact"] = _nearest(elapsed, grid, np.asarray(stored["contact"], dtype=bool))
            rows["building"] = _nearest(elapsed, grid, np.asarray(stored["building"], dtype=bool))
            rows["events"] = np.column_stack((stored["event_time_s"], stored["event_amplitude_m"])).reshape(-1, 2)
    else:
        rows["missing"].append("replay_profile.npz")
    rows["direction"], rows["point"] = direction, point

    position = contact_point_positions(joints, point)
    rows["along"] = position @ direction  # grows as the tool goes deeper
    rows["band"] = work_band(-rows["along"])
    if feedforward is not None:
        rows["told_rate"] = np.array(
            [contact_point_velocity(q, velocity, point) @ direction for q, velocity in zip(joints, feedforward)]
        )
    if "external_wrench" in trajectory:
        rows["wrench"] = np.asarray(trajectory["external_wrench"], dtype=np.float64)

    gel = gel_signal(replay)
    if isinstance(gel, str):
        rows["missing"].append(f"gel signal ({gel})")
    else:
        deformation, tracked = gel
        if len(deformation) == len(joints):
            rows["gel"] = np.asarray(deformation, dtype=np.float64)
            rows["tracked"] = np.asarray(tracked, dtype=bool)
            shift = np.hypot(deformation[:, 0], deformation[:, 1])
            rows["shift"] = shift
            rows["contact"] = (shift > CONTACT_SHIFT_PX) & rows["band"] & rows["tracked"]
        else:
            rows["missing"].append("gel signal (its length does not match the rows)")
    return rows


# ----------------------------------------------------------------------------------------------------------------
# One episode's numbers and checks
# ----------------------------------------------------------------------------------------------------------------


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _detrended(values: np.ndarray, elapsed: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """Values with each contact stretch's own level and linear drift removed."""

    out = np.zeros_like(values, dtype=float)
    for label in np.unique(stretch):
        chosen = stretch == label
        if np.sum(chosen) < 3:
            out[chosen] = values[chosen] - values[chosen].mean()
            continue
        design = np.column_stack((np.ones(np.sum(chosen)), elapsed[chosen] - elapsed[chosen].mean()))
        out[chosen] = values[chosen] - design @ np.linalg.lstsq(design, values[chosen], rcond=None)[0]
    return out


def episode_numbers(rows: dict[str, Any]) -> dict[str, float]:
    """The measurements the checks and the ledger use; NaN where one cannot be taken."""

    nan = float("nan")
    numbers: dict[str, float] = dict.fromkeys(
        (
            "tracked_share",
            "residual_px",
            "contact_share",
            "contact_s",
            "depth_sd_mm",
            "depth_corr",
            "depth_slope_px_per_mm",
            "correction_corr",
            "event_agreement",
            "landing_height_mm",
            "start_force_n",
            "shear_deg",
        ),
        nan,
    )
    period = float(np.median(np.diff(rows["elapsed"]))) if rows["count"] > 1 else 1 / 15
    if "shift" not in rows:
        return numbers
    shift, contact, tracked = rows["shift"], rows["contact"], rows["tracked"]
    numbers["tracked_share"] = float(np.mean(tracked))
    numbers["contact_s"] = float(np.sum(contact)) * period
    if np.any(contact):
        last = int(np.flatnonzero(contact)[-1])
        after = tracked & ~rows["band"] & (np.arange(rows["count"]) > last)
        if np.sum(after) >= 3:
            numbers["residual_px"] = float(np.median(shift[after]))
        first = int(np.flatnonzero(contact)[0])
        numbers["landing_height_mm"] = float(-rows["along"][first] * 1000.0)
        gel = rows["gel"]
        numbers["shear_deg"] = float(
            np.degrees(np.arctan2(np.median(gel[contact, 1]), np.median(gel[contact, 0])))
        )
    if "wrench" in rows and rows["count"] >= 8:
        numbers["start_force_n"] = float(np.linalg.norm(np.mean(rows["wrench"][:8, :3], axis=0)))
    if "planned_contact" not in rows:
        return numbers
    planned = rows["planned_contact"]
    if np.any(planned):
        numbers["contact_share"] = float(np.mean(contact[planned]))
    # The told depth against the gel, where the tool is down and touching, each stretch's drift removed.
    chosen = planned & contact
    if np.sum(chosen) >= 12:
        stretch = np.cumsum(np.diff(np.concatenate(([False], planned)).astype(int)) == 1)[chosen]
        depth_mm = rows["depth"][chosen] * 1000.0
        numbers["depth_sd_mm"] = float(np.std(depth_mm))
        gel_part = _detrended(shift[chosen], rows["elapsed"][chosen], stretch)
        depth_part = _detrended(depth_mm, rows["elapsed"][chosen], stretch)
        numbers["depth_corr"] = _corr(depth_part, gel_part)
        if np.std(depth_part) > 1e-9:
            numbers["depth_slope_px_per_mm"] = float(depth_part @ gel_part / (depth_part @ depth_part))
    events = rows.get("events", np.zeros((0, 2)))
    if len(events) and np.any(chosen):
        quiet = chosen & ~rows["building"] & (np.abs(rows["depth"] - rows["nominal"]) < 0.0002)
        level = float(np.median(shift[quiet])) if np.sum(quiet) >= 5 else float(np.median(shift[chosen]))
        window = np.zeros(rows["count"], dtype=bool)
        agree, counted = 0, 0
        for release, amplitude in events:
            inside = (rows["elapsed"] >= release) & (rows["elapsed"] <= release + 1.0) & contact
            window |= inside
            if abs(amplitude) >= 0.0005 and np.sum(inside) >= 3:
                counted += 1
                agree += np.sign(np.mean(shift[inside][:5]) - level) == np.sign(amplitude)
        if np.sum(window) >= 8:
            numbers["correction_corr"] = _corr(shift[window] - level, rows["depth_rate"][window])
        if counted:
            numbers["event_agreement"] = agree / counted
    return numbers


def _reference(ledger: list[dict[str, str]], key: str, band: str | None = None) -> list[float]:
    """Earlier usable episodes' value of one number (of one band when given), oldest first."""

    values = []
    for row in ledger:
        if row.get("verdict") != "usable" or (band is not None and row.get("band") != band):
            continue
        try:
            value = float(row.get(key, "nan"))
        except ValueError:
            continue
        if np.isfinite(value):
            values.append(value)
    return values


def check_episode(replay: Path, ledger: list[dict[str, str]] | None = None) -> EpisodeResult:
    """Judge one replay against the pass lines and the usable episodes before it."""

    started = time.monotonic()
    ledger = [row for row in (ledger or []) if row.get("replay") != replay.name or row.get("session") != replay.parent.name]
    try:
        rows = episode_rows(replay)
    except ValueError as error:
        check = Check("E1", "is the recording complete", False, str(error), "record this configuration again")
        return EpisodeResult(replay, {}, [check], seconds=time.monotonic() - started)
    metadata = rows["metadata"]
    plan = dict(metadata.get("peel_plan") or {})
    numbers = episode_numbers(rows)
    checks: list[Check] = []

    # E1 -----------------------------------------------------------------------------------------------------------
    problems = list(rows["missing"])
    settings = metadata.get("replay") or {}
    if not settings.get("completed", False):
        problems.append(f"the replay stopped early ({settings.get('stopped_because') or 'no reason recorded'})")
    for camera in CAMERAS:
        frames = len(list((replay / "frames" / camera).glob("frame_*.jpg")))
        if frames != rows["count"]:
            problems.append(f"{camera} has {frames} frames for {rows['count']} rows")
    if "raw_force_joint_torque" not in rows["keys"]:
        problems.append("no full-rate arm stream")
    report = replay / "sync_report.json"
    if report.exists() and not json.loads(report.read_text(encoding="utf-8")).get("valid", True):
        problems.append("its timing checks failed")
    demo = replay.parent / str(metadata.get("replay_of", ""))
    if not metadata.get("replay_of") or not (demo / "metadata.json").exists():
        problems.append("its demonstration is missing")
    if not plan:
        problems.append("it carries no row of the collection sheet (collect with --plan)")
    if "peel_outcome" not in metadata:
        problems.append("nobody said whether it peeled")
    checks.append(
        Check(
            "E1",
            "is the recording complete",
            not problems,
            "; ".join(problems) or f"{rows['count']} rows, every file there",
            "record this configuration again" if problems else "",
        )
    )

    # E2 -----------------------------------------------------------------------------------------------------------
    if "shift" not in rows:
        checks.append(Check("E2", "did the gel keep its markers", False, "no gel signal", "check the GelSight"))
    else:
        share = numbers["tracked_share"]
        residual, earlier = numbers["residual_px"], _reference(ledger, "residual_px")[:REFERENCE_EPISODES]
        detail = f"markers followed in {share:.0%} of rows"
        ok = share >= TRACKED_MIN
        if ok and np.isfinite(residual) and len(earlier) >= REFERENCE_EPISODES:
            limit = RESIDUAL_FACTOR * max(float(np.median(earlier)), 0.3)
            detail += f"; {residual:.2f} px left after lifting (limit {limit:.2f})"
            ok = residual <= limit
        checks.append(
            Check("E2", "did the gel keep its markers", ok, detail, "" if ok else "re-grip the tool, then record again")
        )

    # E3 -----------------------------------------------------------------------------------------------------------
    outcome = metadata.get("peel_outcome") or {}
    share = numbers["contact_share"]
    if "peeled" not in outcome and not np.isfinite(share):
        checks.append(Check("E3", "did the replay peel", None, "not registered, and no planned contact to compare"))
    else:
        parts, ok = [], True
        if "peeled" in outcome:
            ok = bool(outcome["peeled"])
            length = outcome.get("peel_length_cm")
            parts.append(("peel came off" + (f" ({length:g} cm)" if length is not None else "")) if ok else "no peel came off")
        if np.isfinite(share):
            parts.append(f"gel in contact for {share:.0%} of the planned contact")
            ok = ok and share >= CONTACT_SHARE_MIN
        checks.append(
            Check(
                "E3",
                "did the replay peel",
                ok,
                "; ".join(parts),
                "" if ok else "the blade did not bite: check the blade and the fruit; if it keeps failing, raise the depth range",
            )
        )

    # E4 -----------------------------------------------------------------------------------------------------------
    corr, spread = numbers["depth_corr"], numbers["depth_sd_mm"]
    if not np.isfinite(corr) or not spread >= DEPTH_VARIATION_MM:
        checks.append(Check("E4", "does the told depth show in the gel", None, "the told depth hardly varied in contact"))
    else:
        ok = corr >= DEPTH_CORR_MIN and numbers["depth_slope_px_per_mm"] > 0.0
        checks.append(
            Check(
                "E4",
                "does the told depth show in the gel",
                ok,
                f"correlation {corr:+.2f} (pass {DEPTH_CORR_MIN:+.1f}), {numbers['depth_slope_px_per_mm']:+.2f} px per mm",
                "" if ok else "the gel did not follow the depth: record again; if it repeats, stop and report",
            )
        )

    # E5 -----------------------------------------------------------------------------------------------------------
    corr = numbers["correction_corr"]
    if not np.isfinite(corr) or not spread >= DEPTH_VARIATION_MM:
        checks.append(Check("E5", "does it show an error being put right", None, "no depth error of any size in contact"))
    else:
        ok = corr <= CORRECTION_CORR_MAX
        agreement = numbers["event_agreement"]
        extra = f"; {agreement:.0%} of errors show with the right sign" if np.isfinite(agreement) else ""
        checks.append(
            Check(
                "E5",
                "does it show an error being put right",
                ok,
                f"gel deviation against correction {corr:+.2f} (pass {CORRECTION_CORR_MAX:+.1f} or below){extra}",
                "" if ok else "record again; if it repeats, the errors are too small for this gel: report",
            )
        )

    # E6 -----------------------------------------------------------------------------------------------------------
    height, band = numbers["landing_height_mm"], plan.get("band")
    if not np.isfinite(height) or band is None:
        checks.append(Check("E6", "does the height match the sheet", None, "no landing height or no sheet row"))
    else:
        own = _reference(ledger, "landing_height_mm", band)
        others = {
            other: _reference(ledger, "landing_height_mm", other)
            for other in {row.get("band") for row in ledger} - {band, None, ""}
        }
        expected, source = None, ""
        if len(own) >= 2:
            expected, source = float(np.median(own)), f"the {band} band so far"
        else:
            for other, values in others.items():
                step = _band_step(ledger, other, plan)
                if len(values) >= 2 and step is not None:
                    expected, source = float(np.median(values)) + step, f"the {other} band and the spacers"
                    break
        if expected is None:
            checks.append(Check("E6", "does the height match the sheet", None, f"landed at {height:.0f} mm; nothing to compare yet"))
        else:
            ok = abs(height - expected) <= BAND_TOLERANCE_MM
            checks.append(
                Check(
                    "E6",
                    "does the height match the sheet",
                    ok,
                    f"landed at {height:.0f} mm, expected {expected:.0f} from {source} (within {BAND_TOLERANCE_MM:g})",
                    "" if ok else "check the spacer and the shim against the sheet, then record again",
                )
            )

    # E7 -----------------------------------------------------------------------------------------------------------
    parts, ok, judged = [], True, False
    earlier = _reference(ledger, "start_force_n")[:REFERENCE_EPISODES]
    if np.isfinite(numbers["start_force_n"]) and len(earlier) >= REFERENCE_EPISODES:
        judged = True
        change = abs(numbers["start_force_n"] - float(np.median(earlier)))
        parts.append(f"force at the start pose off by {change:.1f} N (limit {WRENCH_TOLERANCE_N:g})")
        ok = ok and change <= WRENCH_TOLERANCE_N
    earlier = _reference(ledger, "shear_deg")[:REFERENCE_EPISODES]
    if np.isfinite(numbers["shear_deg"]) and len(earlier) >= REFERENCE_EPISODES:
        judged = True
        reference = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(earlier)))))
        change = abs((numbers["shear_deg"] - reference + 180.0) % 360.0 - 180.0)
        parts.append(f"gel shear direction off by {change:.0f} deg (limit {SHEAR_TOLERANCE_DEG:g})")
        ok = ok and change <= SHEAR_TOLERANCE_DEG
    checks.append(
        Check(
            "E7",
            "do the tool and the gel sit as before",
            ok if judged else None,
            "; ".join(parts) or "the first episodes set the reference",
            "" if ok else "STOP collecting: the tool or the gel has moved in the grip. Episodes recorded after this "
            "cannot be mixed with the ones before; report before going on",
            stop=True,
        )
    )
    return EpisodeResult(replay, plan, checks, numbers, time.monotonic() - started)


def _band_step(ledger: list[dict[str, str]], other: str, plan: dict[str, Any]) -> float | None:
    """How much higher this row's band is than ``other``, from the sheet's spacers, in mm."""

    for row in ledger:
        if row.get("band") == other:
            try:
                return float(plan["band_mm"]) - float(row["band_mm"])
            except (KeyError, ValueError):
                return None
    return None


# ----------------------------------------------------------------------------------------------------------------
# The set so far
# ----------------------------------------------------------------------------------------------------------------


def landings(contact: np.ndarray) -> np.ndarray:
    """The rows at which the tool lands: the gel starts to show contact after at least a third of a second without."""

    starts = np.flatnonzero(np.diff(np.concatenate(([False], contact)).astype(int)) == 1)
    return np.array(
        [
            start
            for start in starts
            if not np.any(contact[max(0, start - 5) : start]) and np.sum(contact[start : start + 5]) >= 3
        ],
        dtype=int,
    )


def touch_features(rows: dict[str, Any], plan: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """One episode's rows for S1: what the joints, the context and the gel say, and what the replay was told to do.

    Rows in the work band, where no depth error is being built or held. The
    target is the told velocity of the contact point along "deeper", now and
    averaged over the next HORIZON_ROWS rows. ``landing`` marks the rows
    within LANDING_ROWS of a landing and ``contact`` the rows that touch.
    """

    if not all(key in rows for key in ("gel", "told_rate", "building", "contact")):
        return None
    lag = max(HISTORY_ROWS)
    joints, gel, told = rows["joints"], rows["gel"], rows["told_rate"]
    index = np.arange(rows["count"])
    near = np.zeros(rows["count"], dtype=bool)
    for landing in landings(rows["contact"]):
        near |= np.abs(index - landing) <= LANDING_ROWS
    chosen = (rows["band"] | near) & rows["tracked"] & ~rows["building"]
    keep = np.array([row for row in np.flatnonzero(chosen) if row >= lag and row + HORIZON_ROWS < rows["count"]], dtype=int)
    if len(keep) < 5:
        return None
    band = [float(plan.get("band") == name) for name in ("low", "mid", "high")]
    context = np.array([*band, float(plan.get("x_cm", 0.0)), float(plan.get("y_cm", 0.0))])
    return {
        "pose": joints[keep],
        "history": np.column_stack([joints[keep] - joints[keep - step] for step in HISTORY_ROWS]),
        "context": np.tile(context, (len(keep), 1)),
        "gel": np.column_stack((gel[keep], gel[keep] - gel[keep - HISTORY_ROWS[0]])),
        "now": told[keep],
        "ahead": np.array([told[row : row + HORIZON_ROWS].mean() for row in keep]),
        "landing": near[keep],
        "contact": rows["contact"][keep],
    }


def _left_out_errors(features: np.ndarray, target: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Squared error of a ridge fit that never saw the row's own episode."""

    error = np.zeros(len(target))
    for group in np.unique(groups):
        train, test = groups != group, groups == group
        mean, scale = features[train].mean(0), features[train].std(0) + 1e-8
        centre = target[train].mean()
        a, b = (features[train] - mean) / scale, (features[test] - mean) / scale
        weights = np.linalg.solve(a.T @ a + RIDGE * np.eye(a.shape[1]), a.T @ (target[train] - centre))
        error[test] = (target[test] - (b @ weights + centre)) ** 2
    return error


def information_gain(
    per_episode: list[dict[str, np.ndarray]],
    *,
    rows: str = "landing",
    target: str = "ahead",
    history: bool = True,
    seed: int = 0,
) -> dict[str, float] | None:
    """The R^2 that the gel adds to the joints, their history, the height band and the place.

    Over the rows near a landing (``rows="landing"``) or the rows in contact
    (``"contact"``); left-one-episode-out, with an interval from resampling
    episodes. None when fewer than SET_MIN_EPISODES episodes have such rows.
    """

    chosen = [{key: value[episode[rows]] for key, value in episode.items()} for episode in per_episode]
    chosen = [episode for episode in chosen if len(episode[target]) >= 3]
    if len(chosen) < SET_MIN_EPISODES:
        return None
    groups = np.concatenate([np.full(len(episode[target]), index) for index, episode in enumerate(chosen)])
    stack = {key: np.concatenate([episode[key] for episode in chosen]) for key in chosen[0]}
    y = stack[target]
    base = np.column_stack((stack["pose"], stack["history"], stack["context"]) if history else (stack["pose"], stack["context"]))
    without = _left_out_errors(base, y, groups)
    with_gel = _left_out_errors(np.column_stack((base, stack["gel"])), y, groups)
    alone = _left_out_errors(stack["gel"], y, groups)
    total = (y - y.mean()) ** 2

    def gain(picked: np.ndarray) -> float:
        return float((without[picked].sum() - with_gel[picked].sum()) / total[picked].sum())

    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == index) for index in range(len(chosen))]
    draws = [
        gain(np.concatenate([members[index] for index in rng.integers(0, len(members), len(members))]))
        for _ in range(BOOTSTRAP)
    ]
    return {
        "rows": float(len(y)),
        "episodes": float(len(chosen)),
        "r2_without_gel": float(1.0 - without.sum() / total.sum()),
        "r2_with_gel": float(1.0 - with_gel.sum() / total.sum()),
        "r2_gel_alone": float(1.0 - alone.sum() / total.sum()),
        "gain": gain(np.ones(len(y), dtype=bool)),
        "gain_low": float(np.percentile(draws, 2.5)),
        "gain_high": float(np.percentile(draws, 97.5)),
    }


def set_status(ledger: list[dict[str, str]], plan_rows: list[Any] | None, root: Path) -> dict[str, Any]:
    """S1 to S4 over every episode in the ledger; ``root`` is where the session folders are."""

    usable = [row for row in ledger if row.get("verdict") == "usable"]
    status: dict[str, Any] = {"episodes": len(ledger), "usable": len(usable)}

    # S4
    reasons: dict[str, int] = {}
    for row in ledger:
        if row.get("verdict") != "usable":
            for reason in filter(None, row.get("reasons", "").split(" | ")):
                reasons[reason.split(" ")[0]] = reasons.get(reason.split(" ")[0], 0) + 1
    share = len(usable) / len(ledger) if ledger else float("nan")
    status["S4"] = {"usable_share": share, "failed_checks": reasons, "ok": None if not ledger else share >= USABLE_SHARE_MIN}

    # S3
    if plan_rows is not None:
        from fr3_demo.peel_plan import next_row, tally

        done = {int(row["config"]) for row in usable if row.get("config", "").isdigit()}
        coming = next_row(plan_rows, done)
        status["S3"] = {
            "tally": tally(plan_rows, done),
            "next": None if coming is None else coming.describe(),
            "to_redo": sorted(
                {int(row["config"]) for row in ledger if row.get("verdict") != "usable" and row.get("config", "").isdigit()}
                - done
            ),
        }

    if len(usable) < SET_MIN_EPISODES:
        waiting = f"needs {SET_MIN_EPISODES} usable episodes, has {len(usable)}"
        status["S1"] = {"ok": None, "detail": waiting}
        status["S2"] = {"ok": None, "detail": waiting}
        return status

    # S2
    spread = {}
    for band in sorted({row.get("band", "") for row in usable} - {""}):
        heights = _reference(usable, "landing_height_mm", band)
        if len(heights) >= 3:
            spread[band] = {"episodes": len(heights), "median_mm": float(np.median(heights)), "sd_mm": float(np.std(heights, ddof=1))}
    status["S2"] = {
        "bands": spread,
        "ok": None if not spread else all(cell["sd_mm"] >= HEIGHT_SD_MIN_MM for cell in spread.values()),
    }

    # S1
    per_episode = []
    for row in usable:
        replay = root / row["session"] / row["replay"]
        try:
            features = touch_features(episode_rows(replay), row)
        except ValueError:
            features = None
        if features is not None:
            per_episode.append(features)
    gain = information_gain(per_episode) if len(per_episode) >= SET_MIN_EPISODES else None
    if gain is None:
        status["S1"] = {"ok": None, "detail": f"only {len(per_episode)} episodes have the rows it needs"}
    else:
        gain["ok"] = bool(gain["gain"] >= INFO_GAIN_MIN and gain["gain_low"] > 0.0)
        # For the record, not judged: the same over every row in contact, and against joints without their history.
        for name, options in (("in_contact", {"rows": "contact"}), ("without_history", {"history": False})):
            other = information_gain(per_episode, **options)
            gain[f"gain_{name}"] = float("nan") if other is None else other["gain"]
        status["S1"] = gain
    return status


# ----------------------------------------------------------------------------------------------------------------
# Ledger and printing
# ----------------------------------------------------------------------------------------------------------------

LEDGER_FIELDS = (
    "checked_at",
    "session",
    "demo",
    "replay",
    "config",
    "stage",
    "split",
    "band",
    "band_mm",
    "shim_mm",
    "lemon",
    "cell",
    "x_cm",
    "y_cm",
    "verdict",
    "reasons",
    "peeled",
    "peel_length_cm",
    "nominal_mm",
    "tracked_share",
    "residual_px",
    "contact_share",
    "contact_s",
    "depth_sd_mm",
    "depth_corr",
    "depth_slope_px_per_mm",
    "correction_corr",
    "event_agreement",
    "landing_height_mm",
    "start_force_n",
    "shear_deg",
    "seconds",
)


def read_ledger(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ledger_row(result: EpisodeResult) -> dict[str, str]:
    try:
        metadata = json.loads((result.replay / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metadata = {}
    outcome = metadata.get("peel_outcome") or {}
    profile = (metadata.get("replay") or {}).get("depth_profile") or {}
    row: dict[str, Any] = {
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "session": result.replay.parent.name,
        "demo": metadata.get("replay_of", ""),
        "replay": result.replay.name,
        "verdict": result.verdict,
        "reasons": " | ".join(result.reasons),
        "peeled": outcome.get("peeled", ""),
        "peel_length_cm": outcome.get("peel_length_cm", ""),
        "nominal_mm": profile.get("nominal_mm", ""),
        "seconds": round(result.seconds, 1),
        **{key: result.plan.get(key, "") for key in ("config", "stage", "split", "band", "band_mm", "shim_mm", "lemon", "cell", "x_cm", "y_cm")},
        **{key: ("" if not np.isfinite(value) else round(value, 4)) for key, value in result.numbers.items()},
    }
    return {key: str(row.get(key, "")) for key in LEDGER_FIELDS}


def write_ledger(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def record(result: EpisodeResult, ledger_path: Path) -> list[dict[str, str]]:
    """Put the result in the ledger, in place of an earlier check of the same replay."""

    row = ledger_row(result)
    rows = [
        earlier
        for earlier in read_ledger(ledger_path)
        if (earlier.get("session"), earlier.get("replay")) != (row["session"], row["replay"])
    ]
    rows.append(row)
    write_ledger(ledger_path, rows)
    return rows


def format_episode(result: EpisodeResult) -> str:
    mark = {True: "ok ", False: "NO ", None: " - "}
    lines = [f"  {mark[check.ok]} {check.name} {check.question}: {check.detail}" for check in result.checks]
    verdict = result.verdict
    if verdict == "usable":
        head = f"✅ USABLE: {result.replay.name}"
    elif verdict == "stop":
        head = f"🛑 STOP COLLECTING: {result.replay.name}"
    else:
        head = f"⛔ RECORD AGAIN: {result.replay.name}"
    if result.plan:
        head += f" (configuration {result.plan.get('config')})"
    advice = [f"  -> {check.advice}" for check in result.checks if check.ok is False and check.advice]
    return "\n".join([head, *lines, *advice, f"  checked in {result.seconds:.0f} s"])


def format_status(status: dict[str, Any]) -> str:
    def mark(ok: bool | None) -> str:
        return {True: "ok ", False: "NO ", None: " - "}[ok]

    lines = [f"The set so far: {status['usable']} usable of {status['episodes']} recorded"]
    s1 = status.get("S1", {})
    if "gain" in s1:
        lines.append(
            f"  {mark(s1['ok'])} S1 does touch say something about the action at landing: it adds R^2 {s1['gain']:+.3f} "
            f"[{s1['gain_low']:+.3f}, {s1['gain_high']:+.3f}] to {s1['r2_without_gel']:.2f} without it "
            f"(pass {INFO_GAIN_MIN:+.2f} with the interval above 0; {int(s1['episodes'])} episodes, {int(s1['rows'])} rows)"
        )
        lines.append(
            f"        for the record: over all rows in contact {s1['gain_in_contact']:+.3f}; "
            f"at landing against joints without their history {s1['gain_without_history']:+.3f}"
        )
    else:
        lines.append(f"  {mark(None)} S1 does touch say something about the action at landing: {s1.get('detail', 'not judged')}")
    s2 = status.get("S2", {})
    if s2.get("bands"):
        bands = ", ".join(f"{band} {cell['median_mm']:.0f} mm, spread {cell['sd_mm']:.1f}" for band, cell in s2["bands"].items())
        lines.append(f"  {mark(s2['ok'])} S2 does the landing height vary within a band: {bands} (pass {HEIGHT_SD_MIN_MM:g} mm)")
    else:
        lines.append(f"  {mark(None)} S2 does the landing height vary within a band: {s2.get('detail', 'not judged')}")
    s3 = status.get("S3")
    if s3 is not None:
        cells = ", ".join(f"{key} {cell['usable']}/{cell['planned']}" for key, cell in sorted(s3["tally"].items()))
        lines.append(f"   -  S3 collected: {cells}")
        if s3["to_redo"]:
            lines.append(f"        to record again: configuration(s) {', '.join(map(str, s3['to_redo']))}")
        if s3["next"]:
            lines.append(f"        next: {s3['next']}")
    s4 = status["S4"]
    if s4["ok"] is not None:
        failed = ", ".join(f"{name} x{count}" for name, count in sorted(s4["failed_checks"].items())) or "none"
        lines.append(f"  {mark(s4['ok'])} S4 usable share {s4['usable_share']:.0%} (pass {USABLE_SHARE_MIN:.0%}); failed checks: {failed}")
        if s4["ok"] is False:
            lines.append("        -> most episodes are failing: fix that cause before recording more")
    return "\n".join(lines)


def check_and_record(replay: Path, plan_path: Path | None, root: Path | None = None) -> tuple[EpisodeResult, dict[str, Any]]:
    """Check one replay, put it in the ledger next to the sheet, and refresh the set's status."""

    folder = (plan_path.parent if plan_path is not None else replay.parent.parent).resolve()
    ledger_path = folder / LEDGER_NAME
    result = check_episode(replay, read_ledger(ledger_path))
    ledger = record(result, ledger_path)
    plan_rows = None
    if plan_path is not None and plan_path.exists():
        from fr3_demo.peel_plan import read_plan

        plan_rows = read_plan(plan_path)
    status = set_status(ledger, plan_rows, (root or replay.parent.parent).resolve())
    (folder / STATUS_NAME).write_text(json.dumps(status, indent=2, default=float) + "\n", encoding="utf-8")
    return result, status


def replays_under(path: Path) -> list[Path]:
    """The replay episodes in an episode folder, a session folder, or a folder of sessions, oldest first."""

    found = []
    for metadata in sorted(path.resolve().glob("**/metadata.json")) if not (path / "metadata.json").exists() else [path.resolve() / "metadata.json"]:
        if metadata.parent.name.endswith(".inprogress"):
            continue
        try:
            if json.loads(metadata.read_text(encoding="utf-8")).get("replay_of"):
                found.append(metadata.parent)
        except (OSError, ValueError):
            continue
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check peeling replays: is each usable, and is the set so far worth training on."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="replay episodes, session folders, or a folder of sessions")
    parser.add_argument("--plan", type=Path, default=None, help="the collection sheet; the ledger is kept next to it")
    parser.add_argument("--status-only", action="store_true", help="do not re-check the episodes, only show the set")
    args = parser.parse_args()
    replays = [replay for path in args.paths for replay in replays_under(path)]
    if not replays:
        parser.error("no replay episodes there")
    status: dict[str, Any] = {}
    worst = 0
    for replay in replays if not args.status_only else replays[-1:]:
        result, status = check_and_record(replay, args.plan, replay.parent.parent)
        if not args.status_only:
            print(format_episode(result), end="\n\n")
        worst = max(worst, {"usable": 0, "redo": 1, "stop": 2}[result.verdict])
    print(format_status(status))
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
