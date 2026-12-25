"""Touch override for the switch experiments (peel-v3sw, 2026-12-25): what the peel policy is TOLD it feels.

The peel policy reads touch (GelSight marker summary, 4 values, and the 24 force inputs) only when an observation is
built, once per action chunk (every ~1.27 s). For each observation this module decides whether the policy is fed the
measured touch or another one:

  inject    From the first observation taken with the knife point at or below `trigger_z_mm`, feed a recorded contact
            touch: a demonstration's tactile and force rows, starting `start_rel` frames after its contact and
            advancing at the recording's rate from that observation's instant; after the last row, that row is kept.
            The blade is in the air and only touch says "contact".
  withhold  Once the MEASURED gel has registered contact (marker shift above `latch_px`), keep feeding the touch that
            was fed at the last observation taken at least `guard_s` before that moment. The blade is on the lemon and
            touch keeps saying "free air".

Nothing here touches safety. The gel guard, the contact limits and the raw arm stream keep reading the real signals;
the measured tactile reading must still be valid for every observation; the raw arm stream is still sent and checked.
The force inputs are replaced on the server (fr3_train/serve_peel.py, observation/force_override), which echoes what it
fed and what it measured; `confirm` stops the run if the echo is not what was sent.

Trial-log events (written through `event`, fr3_pi05.trials.RolloutLogger.event):
  touch_fed      every observation: knife_z_mm, measured (4), fed (4), source = measured | snippet | held, and for a
                 snippet its row, for a held touch the age of the reading that is held
  touch_trigger  inject: the observation at which injection began
  touch_latch    withhold: the control step at which the measured gel passed latch_px
  gel_contact    both: the control step at which the measured gel first passed 0.5 px (the contact rule of cf_tools)
In an override run the usual `tactile` / `force` events hold what the model was FED (the server's echo); the measured
values are in `touch_fed` and, for force, in the `force` event's measured_wrench_mean.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fr3_demo.kinematics import forward_kinematics
from fr3_pi05.policy import SafetyViolation

MODES = ("inject", "withhold")
KNIFE_OFFSET_M = 0.2  # knife point = flange + 0.2 m along the flange z axis (fr3_train/peel3/cf_tools.py)
CONTACT_PX = 0.5  # gel marker shift that counts as contact (cf_tools.first_contact)
TACTILE_DIMS = 4
FORCE_DIMS = 24
ECHO_TOLERANCE = 1e-4


def knife_point_mm(q: np.ndarray) -> np.ndarray:
    transform = forward_kinematics(np.asarray(q, dtype=np.float64))
    return (transform[:3, 3] + transform[:3, :3] @ np.array([0.0, 0.0, KNIFE_OFFSET_M])) * 1e3


@dataclass(frozen=True)
class TouchSnippet:
    """A recorded contact touch: rows at `fps`, row 0 = `start_rel` frames after the recording's first contact."""

    name: str
    tactile: np.ndarray  # [T, 4]
    force: np.ndarray  # [T, 24]
    start_rel: int
    fps: float = 15.0

    def __post_init__(self) -> None:
        tactile, force = np.asarray(self.tactile), np.asarray(self.force)
        if tactile.ndim != 2 or tactile.shape[1] != TACTILE_DIMS or force.shape != (len(tactile), FORCE_DIMS):
            raise ValueError(f"touch snippet {self.name}: tactile {tactile.shape} / force {force.shape}, "
                             f"expected [T, {TACTILE_DIMS}] / [T, {FORCE_DIMS}]")
        if len(tactile) < 15 or not (np.all(np.isfinite(tactile)) and np.all(np.isfinite(force))) or self.fps <= 0:
            raise ValueError(f"touch snippet {self.name}: needs at least 15 finite rows and a positive rate")
        if math.hypot(float(tactile[0, 0]), float(tactile[0, 1])) <= CONTACT_PX:
            raise ValueError(f"touch snippet {self.name}: its first row is not a contact reading (shift <= {CONTACT_PX} px)")

    @classmethod
    def load(cls, path: str | Path, name: str) -> TouchSnippet:
        """Read snippet `name` from the file written by fr3_train/peel3/make_sw_touch.py."""
        with np.load(path, allow_pickle=False) as data:
            if f"tactile_{name}" not in data.files:
                known = sorted(key[len("tactile_"):] for key in data.files if key.startswith("tactile_"))
                raise ValueError(f"{path}: no touch snippet {name!r}; it holds {known}")
            return cls(name, data[f"tactile_{name}"].astype(np.float32), data[f"force_{name}"].astype(np.float32),
                       int(data[f"start_rel_{name}"]), float(data["fps"]))


@dataclass
class _Fed:
    t: float
    measured: np.ndarray
    tactile: np.ndarray
    force: np.ndarray | None  # None = the server computes the force inputs from the raw stream, as always


class TouchOverride:
    """Decides the touch each observation carries. One object per rollout; not thread-safe (control thread only)."""

    def __init__(
        self,
        mode: str,
        *,
        snippet: TouchSnippet | None = None,
        trigger_z_mm: float = 150.0,
        latch_px: float = 0.2,
        guard_s: float = 0.5,
        event: Callable[..., None] | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"touch override mode must be one of {MODES}, got {mode!r}")
        if mode == "inject" and snippet is None:
            raise ValueError("touch injection needs a recorded touch snippet")
        if not 0.0 < latch_px <= CONTACT_PX or guard_s < 0.0 or trigger_z_mm <= 0.0:
            raise ValueError("latch_px must be in (0, 0.5], guard_s non-negative and trigger_z_mm positive")
        self.mode = mode
        self.snippet = snippet
        self.trigger_z_mm = float(trigger_z_mm)
        self.latch_px = float(latch_px)
        self.guard_s = float(guard_s)
        self._event = event or (lambda *_args, **_detail: None)
        self._pending: deque[_Fed] = deque()
        self._history: list[_Fed] = []  # confirmed observations that were fed the measured touch (withhold)
        self._trigger_t: float | None = None
        self._latch_t: float | None = None
        self._held: _Fed | None = None
        self._contact_seen = False

    def describe(self) -> dict[str, Any]:
        """For the trial log's meta."""
        detail: dict[str, Any] = {"mode": self.mode}
        if self.mode == "inject":
            assert self.snippet is not None
            detail.update(trigger_z_mm=self.trigger_z_mm, snippet=self.snippet.name, start_rel=self.snippet.start_rel,
                          rows=int(len(self.snippet.tactile)), fps=self.snippet.fps)
        else:
            detail.update(latch_px=self.latch_px, guard_s=self.guard_s)
        return detail

    @property
    def active(self) -> bool:
        """True once the policy is being fed something other than the measured touch."""
        return self._trigger_t is not None or self._latch_t is not None

    def gel_sample(self, now: float, shift_px: tuple[float, float] | None, q: np.ndarray) -> None:
        """The measured gel shift at a control step (None when the reading is invalid): contact bookkeeping."""
        if shift_px is None:
            return
        size = math.hypot(float(shift_px[0]), float(shift_px[1]))
        if size > CONTACT_PX and not self._contact_seen:
            self._contact_seen = True
            self._event("gel_contact", px=round(size, 3), knife_z_mm=round(float(knife_point_mm(q)[2]), 1))
        if self.mode == "withhold" and self._latch_t is None and size > self.latch_px:
            self._latch(now, size, q)

    def _latch(self, now: float, size: float, q: np.ndarray) -> None:
        self._latch_t = now
        self._event("touch_latch", px=round(size, 3), knife_z_mm=round(float(knife_point_mm(q)[2]), 1))

    def feed(self, now: float, q: np.ndarray, measured: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(tactile, force override or None) for the observation being built now from joints `q`."""
        measured = np.asarray(measured, dtype=np.float32).reshape(-1)
        if measured.shape != (TACTILE_DIMS,) or not np.all(np.isfinite(measured)):
            raise SafetyViolation(f"measured tactile reading unusable: {measured}")
        knife_z = float(knife_point_mm(q)[2])
        fed = _Fed(now, measured, measured, None)
        detail: dict[str, Any] = {"source": "measured"}
        if self.mode == "inject":
            assert self.snippet is not None
            if self._trigger_t is None and knife_z <= self.trigger_z_mm:
                self._trigger_t = now
                self._event("touch_trigger", knife_z_mm=round(knife_z, 1), snippet=self.snippet.name)
            if self._trigger_t is not None:
                row = min(int(round((now - self._trigger_t) * self.snippet.fps)), len(self.snippet.tactile) - 1)
                fed = _Fed(now, measured, self.snippet.tactile[row].astype(np.float32),
                           self.snippet.force[row].astype(np.float32))
                detail = {"source": "snippet", "row": row, "rel": self.snippet.start_rel + row}
        else:
            size = math.hypot(float(measured[0]), float(measured[1]))
            if self._latch_t is None and size > self.latch_px:
                self._latch(now, size, q)
            if self._latch_t is not None:
                if self._held is None:
                    old = [h for h in self._history if h.t <= self._latch_t - self.guard_s]
                    if not old:
                        raise SafetyViolation(
                            "touch withholding: the gel registered contact before any free-air reading at least "
                            f"{self.guard_s:.1f} s old was confirmed; this run cannot be used"
                        )
                    self._held = old[-1]
                assert self._held.force is not None
                fed = _Fed(now, measured, self._held.tactile, self._held.force)
                detail = {"source": "held", "held_age_s": round(now - self._held.t, 2)}
        self._pending.append(fed)
        self._event("touch_fed", knife_z_mm=round(knife_z, 1), measured=np.round(measured, 4).tolist(),
                    fed=np.round(fed.tactile, 4).tolist(), **detail)
        return fed.tactile, fed.force

    def cancel(self) -> None:
        """The observation of the last `feed` was not sent after all."""
        if self._pending:
            self._pending.pop()

    def confirm(self, info: dict[str, Any]) -> None:
        """Check one inference result (in the order of `feed`) against what was sent; SafetyViolation if it differs."""
        if not self._pending:
            raise SafetyViolation("touch override: an inference result arrived for which no observation was recorded")
        fed = self._pending.popleft()
        force = info.get("force") if isinstance(info.get("force"), dict) else {}
        tactile = info.get("tactile") if isinstance(info.get("tactile"), dict) else {}
        if "window" not in force or "tactile" not in tactile:
            raise SafetyViolation("touch override: the server did not echo the force window and the tactile values")
        window = np.asarray(force["window"], dtype=np.float32).reshape(-1)
        seen = np.asarray(tactile["tactile"], dtype=np.float32).reshape(-1)
        if seen.shape != fed.tactile.shape or float(np.max(np.abs(seen - fed.tactile))) > ECHO_TOLERANCE:
            raise SafetyViolation(f"touch override: the model saw tactile {seen}, not the {fed.tactile} that was sent")
        if fed.force is None:
            if bool(force.get("overridden", False)):
                raise SafetyViolation("touch override: the server replaced the force inputs of an observation that asked for none")
            if window.shape == (FORCE_DIMS,):
                self._history.append(_Fed(fed.t, fed.measured, fed.tactile, window))
            return
        if not bool(force.get("overridden", False)) or window.shape != fed.force.shape \
                or float(np.max(np.abs(window - fed.force))) > ECHO_TOLERANCE:
            raise SafetyViolation(
                "touch override: the server did not feed the force inputs that were sent (is it running this "
                "fr3_demo revision? restart it with fr3_train/peel3/serve_sw.sh)"
            )
