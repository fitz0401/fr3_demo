"""Switch experiments (peel-v3sw, 2026-12-25): touch injection / withholding in the peel_force runner."""

import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from fr3_demo.kinematics import forward_kinematics
from fr3_pi05.policy import InferenceResult, SafetyViolation, build_droid_observation
from fr3_pi05.runner import _build_touch_override, _log_inference, _parse, _submit, _touch_inputs
from fr3_pi05.touch_override import TouchOverride, TouchSnippet, knife_point_mm

ROOT = Path(__file__).resolve().parents[1]
START_Q = np.array([-0.0334, -0.7522, -0.0277, -2.2872, -0.0163, 1.5795, 0.04])
FREE = np.array([0.02, -0.01, 0.0, 0.0], dtype=np.float32)


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_touch_test", ROOT / "fr3_train" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snippet(rows: int = 40) -> TouchSnippet:
    tactile = np.zeros((rows, 4), dtype=np.float32)
    tactile[:, 0] = 1.0 + np.arange(rows) * 0.01  # every row is a contact reading and tells its index
    force = np.arange(rows * 24, dtype=np.float32).reshape(rows, 24) / 100.0
    return TouchSnippet("ep100", tactile, force, start_rel=4)


def z_as_first_joint(q):
    """Stand-in for the kinematics: the test passes the knife height (mm) as the first joint value."""
    return np.array([0.0, 0.0, float(np.asarray(q)[0])])


def q_at(z_mm: float) -> np.ndarray:
    return np.array([z_mm, 0, 0, 0, 0, 0, 0], dtype=float)


def echo(tactile, window, overridden) -> dict:
    return {"force": {"window": np.asarray(window, np.float32).reshape(4, 6), "overridden": overridden},
            "tactile": {"tactile": np.asarray(tactile, np.float32)}}


class Events:
    def __init__(self):
        self.rows = []

    def __call__(self, name, **detail):
        self.rows.append((name, detail))

    def named(self, name):
        return [detail for n, detail in self.rows if n == name]


class KnifePointTest(unittest.TestCase):
    def test_knife_point_is_the_rule_of_cf_tools(self) -> None:
        transform = forward_kinematics(START_Q)
        expected = (transform[:3, 3] + transform[:3, :3] @ np.array([0.0, 0.0, 0.2])) * 1e3
        np.testing.assert_allclose(knife_point_mm(START_Q), expected)
        self.assertGreater(knife_point_mm(START_Q)[2], 300.0)  # the start pose is far above every lemon


class SnippetTest(unittest.TestCase):
    def test_load_and_refuse_bad_files(self) -> None:
        good = snippet()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sw_touch.npz"
            np.savez(path, fps=15.0, tactile_ep100=good.tactile, force_ep100=good.force, start_rel_ep100=4)
            loaded = TouchSnippet.load(path, "ep100")
            np.testing.assert_array_equal(loaded.force, good.force)
            self.assertEqual((loaded.start_rel, loaded.fps), (4, 15.0))
            with self.assertRaisesRegex(ValueError, "no touch snippet 'ep7'"):
                TouchSnippet.load(path, "ep7")
        with self.assertRaisesRegex(ValueError, "expected"):
            TouchSnippet("x", np.zeros((40, 3)), np.zeros((40, 24)), 4)
        with self.assertRaisesRegex(ValueError, "not a contact reading"):
            TouchSnippet("x", np.zeros((40, 4)), np.zeros((40, 24)), 4)
        with self.assertRaisesRegex(ValueError, "at least 15"):
            TouchSnippet("x", good.tactile[:5], good.force[:5], 4)


@patch("fr3_pi05.touch_override.knife_point_mm", z_as_first_joint)
class InjectTest(unittest.TestCase):
    def test_measured_touch_above_the_trigger_then_the_recording_time_aligned(self) -> None:
        events, s = Events(), snippet()
        override = TouchOverride("inject", snippet=s, trigger_z_mm=150.0, event=events)
        tactile, force = override.feed(10.0, q_at(185.0), FREE)
        np.testing.assert_array_equal(tactile, FREE)
        self.assertIsNone(force)
        self.assertFalse(override.active)
        tactile, force = override.feed(11.27, q_at(135.0), FREE)  # first observation at or below 150 mm
        np.testing.assert_array_equal(tactile, s.tactile[0])
        np.testing.assert_array_equal(force, s.force[0])
        self.assertTrue(override.active)
        tactile, force = override.feed(12.54, q_at(118.0), FREE)  # 1.27 s later = 19 rows at 15 Hz
        np.testing.assert_array_equal(tactile, s.tactile[19])
        np.testing.assert_array_equal(force, s.force[19])
        tactile, force = override.feed(11.27 + 60.0, q_at(300.0), FREE)  # past the end, and back up: last row, still on
        np.testing.assert_array_equal(force, s.force[-1])
        self.assertEqual(events.named("touch_trigger"), [{"knife_z_mm": 135.0, "snippet": "ep100"}])
        fed = events.named("touch_fed")
        self.assertEqual([row["source"] for row in fed], ["measured", "snippet", "snippet", "snippet"])
        self.assertEqual((fed[2]["row"], fed[2]["rel"]), (19, 23))
        np.testing.assert_allclose(fed[1]["measured"], FREE, atol=1e-4)  # the log keeps what the gel really read

    def test_confirm_requires_the_server_to_echo_what_was_sent(self) -> None:
        s = snippet()
        override = TouchOverride("inject", snippet=s, trigger_z_mm=150.0)
        override.feed(0.0, q_at(200.0), FREE)
        override.confirm(echo(FREE, np.zeros(24), False))
        tactile, force = override.feed(1.0, q_at(140.0), FREE)
        override.confirm(echo(tactile, force, True))
        tactile, force = override.feed(2.0, q_at(120.0), FREE)
        with self.assertRaisesRegex(SafetyViolation, "did not feed the force inputs"):
            override.confirm(echo(tactile, force, False))  # a server that ignored the override
        tactile, force = override.feed(3.0, q_at(110.0), FREE)
        with self.assertRaisesRegex(SafetyViolation, "did not feed the force inputs"):
            override.confirm(echo(tactile, force + 0.5, True))
        tactile, force = override.feed(4.0, q_at(110.0), FREE)
        with self.assertRaisesRegex(SafetyViolation, "model saw tactile"):
            override.confirm(echo(FREE, force, True))
        with self.assertRaisesRegex(SafetyViolation, "no observation was recorded"):
            override.confirm(echo(FREE, np.zeros(24), False))
        override.feed(5.0, q_at(110.0), FREE)
        with self.assertRaisesRegex(SafetyViolation, "did not echo"):
            override.confirm({"server_timing": {}})

    def test_an_unsent_observation_is_forgotten(self) -> None:
        override = TouchOverride("inject", snippet=snippet(), trigger_z_mm=150.0)
        override.feed(0.0, q_at(200.0), FREE)
        override.feed(0.1, q_at(200.0), FREE)
        override.cancel()
        override.confirm(echo(FREE, np.zeros(24), False))
        with self.assertRaises(SafetyViolation):
            override.confirm(echo(FREE, np.zeros(24), False))


@patch("fr3_pi05.touch_override.knife_point_mm", z_as_first_joint)
class WithholdTest(unittest.TestCase):
    def _run_to_contact(self, events=None) -> tuple[TouchOverride, list[np.ndarray]]:
        override = TouchOverride("withhold", latch_px=0.2, guard_s=0.5, event=events)
        windows = []
        for k, t in enumerate((0.0, 1.27, 2.54)):  # three free-air observations, each confirmed with its measured force
            reading = FREE + k * 0.01
            tactile, force = override.feed(t, q_at(200.0 - 30 * k), reading)
            np.testing.assert_array_equal(tactile, reading)
            self.assertIsNone(force)
            windows.append(np.full(24, float(k), dtype=np.float32))
            override.confirm(echo(reading, windows[-1], False))
            override.gel_sample(t + 0.5, (0.03, 0.02), q_at(190.0 - 30 * k))
        return override, windows

    def test_after_contact_the_policy_keeps_the_last_free_air_touch_old_enough(self) -> None:
        events = Events()
        override, windows = self._run_to_contact(events)
        self.assertFalse(override.active)
        override.gel_sample(2.8, (0.25, 0.0), q_at(105.0))  # contact 0.26 s after the third observation
        self.assertTrue(override.active)
        pressed = np.array([1.4, 0.3, 0.01, 0.001], dtype=np.float32)
        tactile, force = override.feed(3.81, q_at(103.0), pressed)
        # the third observation (2.54 s) is younger than contact - 0.5 s, so the second one (1.27 s) is held
        np.testing.assert_allclose(tactile, FREE + 0.01)
        np.testing.assert_array_equal(force, windows[1])
        override.confirm(echo(tactile, force, True))
        tactile, force = override.feed(5.08, q_at(101.0), FREE)  # the gel reads free air again: still held
        np.testing.assert_array_equal(force, windows[1])
        self.assertEqual(events.named("touch_latch"), [{"px": 0.25, "knife_z_mm": 105.0}])
        held = [row for row in events.named("touch_fed") if row["source"] == "held"]
        self.assertEqual([row["held_age_s"] for row in held], [2.54, 3.81])
        np.testing.assert_allclose(held[0]["measured"], pressed, atol=1e-4)
        self.assertEqual(events.named("gel_contact"), [])  # 0.25 px latches but is not yet the 0.5 px contact rule
        override.gel_sample(5.2, (0.6, 0.0), q_at(100.0))
        override.gel_sample(5.3, (0.9, 0.0), q_at(100.0))
        self.assertEqual(events.named("gel_contact"), [{"px": 0.6, "knife_z_mm": 100.0}])

    def test_a_contact_reading_is_never_fed_even_without_a_control_sample(self) -> None:
        override, windows = self._run_to_contact()
        tactile, force = override.feed(3.81, q_at(103.0), np.array([0.21, 0.0, 0.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(tactile, FREE + 0.02)  # latched at 3.81 s, so the third observation is old enough
        np.testing.assert_array_equal(force, windows[2])

    def test_contact_before_any_old_free_air_reading_stops_the_run(self) -> None:
        override = TouchOverride("withhold", latch_px=0.2, guard_s=0.5)
        override.feed(0.0, q_at(200.0), FREE)
        override.confirm(echo(FREE, np.zeros(24), False))
        override.gel_sample(0.2, (0.4, 0.0), q_at(200.0))
        with self.assertRaisesRegex(SafetyViolation, "cannot be used"):
            override.feed(1.27, q_at(190.0), FREE)

    def test_invalid_gel_samples_and_bad_settings(self) -> None:
        override, _ = self._run_to_contact()
        override.gel_sample(3.0, None, q_at(100.0))
        self.assertFalse(override.active)
        with self.assertRaises(SafetyViolation):
            override.feed(3.5, q_at(100.0), np.array([np.nan, 0, 0, 0]))
        for bad in ({"latch_px": 0.0}, {"latch_px": 0.6}, {"guard_s": -1.0}):
            with self.assertRaises(ValueError):
                TouchOverride("withhold", **bad)
        with self.assertRaises(ValueError):
            TouchOverride("inject")
        with self.assertRaises(ValueError):
            TouchOverride("mask")


class ProtocolTest(unittest.TestCase):
    def test_server_side_selection(self) -> None:
        bundle = _sibling("peel_bundle")
        measured = np.arange(24, dtype=np.float32)
        fed, overridden = bundle.select_force(measured, None)
        np.testing.assert_array_equal(fed, measured)
        self.assertFalse(overridden)
        fed, overridden = bundle.select_force(measured, list(np.ones(24)))
        np.testing.assert_array_equal(fed, np.ones(24, dtype=np.float32))
        self.assertTrue(overridden)
        for bad in (np.zeros(6), np.full(24, np.nan), np.zeros((4, 7))):
            with self.assertRaisesRegex(ValueError, "force_override"):
                bundle.select_force(measured, bad)
        self.assertEqual(bundle.FORCE_OVERRIDE_KEY, "observation/force_override")

    def test_observation_carries_the_override_only_with_touch(self) -> None:
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        t = 50.0 - np.arange(110)[::-1] / 860.0
        raw = np.concatenate([t[:, None], np.tile(START_Q, (110, 1)), np.zeros((110, 7))], axis=1)
        common = dict(exterior2_image=image, raw_force=raw, robot_timestamp=50.0, tactile=np.zeros(4))
        obs = build_droid_observation(image, image, np.tile(START_Q, (3, 1)), np.zeros(3), "peel the lemon", **common)
        self.assertNotIn("observation/force_override", obs)
        obs = build_droid_observation(image, image, np.tile(START_Q, (3, 1)), np.zeros(3), "peel the lemon", **common,
                                      force_override=np.ones(24))
        np.testing.assert_array_equal(obs["observation/force_override"], np.ones(24, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "24 finite values"):
            build_droid_observation(image, image, np.tile(START_Q, (3, 1)), np.zeros(3), "x", **common,
                                    force_override=np.ones(6))
        with self.assertRaisesRegex(ValueError, "only valid with"):
            build_droid_observation(image, image, START_Q, 0.0, "x", force_override=np.ones(24))


class RunnerTest(unittest.TestCase):
    def _args(self, *extra):
        with redirect_stdout(io.StringIO()):
            return _parse(["--checkpoint", "peel_force", *extra])

    def test_arguments(self) -> None:
        self.assertIsNone(self._args().touch_override)
        args = self._args("--touch-override", "withhold")
        self.assertEqual((args.touch_override, args.touch_latch_px, args.touch_guard_s), ("withhold", 0.2, 0.5))
        args = self._args("--touch-override", "inject", "--touch-snippet", "x.npz", "--touch-snippet-name", "ep100")
        self.assertEqual(args.touch_trigger_z_mm, 150.0)
        for bad in (["--touch-override", "inject"],
                    ["--touch-override", "withhold", "--touch-snippet", "x.npz"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self._args(*bad)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            _parse(["--checkpoint", "bc2f_force", "--touch-override", "withhold"])

    def test_override_is_refused_unless_the_server_can_do_it(self) -> None:
        self.assertIsNone(_build_touch_override(self._args(), {}, None))
        args = self._args("--touch-override", "withhold")
        with self.assertRaisesRegex(RuntimeError, "serve_sw.sh"):
            _build_touch_override(args, {"model": "pi05_peel"}, None)
        with self.assertRaisesRegex(RuntimeError, "tests nothing"):
            _build_touch_override(args, {"force_override": True, "absent_segments": ["force", "tactile"]}, None)
        override = _build_touch_override(args, {"force_override": True, "absent_segments": []}, None)
        self.assertEqual(override.describe(), {"mode": "withhold", "latch_px": 0.2, "guard_s": 0.5})
        good = snippet()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sw_touch.npz"
            np.savez(path, fps=15.0, tactile_ep100=good.tactile, force_ep100=good.force, start_rel_ep100=4)
            args = self._args("--touch-override", "inject", "--touch-snippet", str(path), "--touch-snippet-name", "ep100")
            override = _build_touch_override(args, {"force_override": True}, None)
            self.assertEqual(override.describe(), {"mode": "inject", "trigger_z_mm": 150.0, "snippet": "ep100",
                                                   "start_rel": 4, "rows": 40, "fps": 15.0})

    def test_touch_inputs_and_submit(self) -> None:
        self.assertEqual(_touch_inputs(None, None, START_Q), (None, None))
        tactile, force = _touch_inputs(lambda: FREE, None, START_Q)
        np.testing.assert_array_equal(tactile, FREE)
        self.assertIsNone(force)
        override = TouchOverride("inject", snippet=snippet(), trigger_z_mm=1000.0)  # the start pose is below 1 m
        tactile, force = _touch_inputs(lambda: FREE, override, START_Q)
        np.testing.assert_array_equal(force, snippet().force[0])
        policy = MagicMock()
        policy.submit.return_value = False  # the worker was busy: the observation is dropped
        _submit(policy, {}, override)
        with self.assertRaisesRegex(SafetyViolation, "no observation was recorded"):
            override.confirm(echo(tactile, force, True))

    def test_log_keeps_fed_and_measured_force(self) -> None:
        log = MagicMock()
        fed, measured = np.full((4, 6), 2.0, np.float32), np.full((4, 6), 0.5, np.float32)
        info = {"force": {"window": fed, "measured_window": measured, "overridden": True, "valid_fraction": 1.0,
                          "staleness_ms": 0.4}, "tactile": {"tactile": np.array([1.4, 0.2, 0.0, 0.0])}}
        _log_inference(log, InferenceResult(np.zeros((16, 8)), 0.0, 0.1, info))
        force_event = next(call for call in log.event.call_args_list if call.args[0] == "force")
        self.assertEqual(force_event.kwargs["wrench_mean"], [2.0] * 6)
        self.assertEqual(force_event.kwargs["measured_wrench_mean"], [0.5] * 6)
        info["force"]["overridden"] = False
        log.reset_mock()
        _log_inference(log, InferenceResult(np.zeros((16, 8)), 0.0, 0.1, info))
        force_event = next(call for call in log.event.call_args_list if call.args[0] == "force")
        self.assertNotIn("measured_wrench_mean", force_event.kwargs)


if __name__ == "__main__":
    unittest.main()
