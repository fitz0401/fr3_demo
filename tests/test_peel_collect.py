import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fr3_demo import peel_check
from fr3_demo.peel_plan import (
    HELD_CELLS,
    TRAIN_CELLS,
    PlanRow,
    check_plan,
    generate_plan,
    next_row,
    read_plan,
    tally,
    write_plan,
)
from fr3_demo.peel_session import PeelSession
from fr3_demo.replay import (
    MAX_DEPTH_M,
    PERTURB_LEAD_S,
    ReplayOutcome,
    ReplayPath,
    contact_point_positions,
    plan_depth_profile,
    replay_command,
    replay_command_terms,
    run_replay,
    save_command_terms,
    working_stretches,
)
from fr3_demo.teleop import _create_parser, _validate_args, replay_depth_profile
from peel_fixtures import DOWN, POINT, START, scrape_path, write_pair

LOW = {"config": 1, "stage": "pilot", "split": "train", "band": "low", "band_mm": 0.0, "shim_mm": 2.0,
       "lemon": "medium", "cell": "b2", "x_cm": 0.0, "y_cm": 0.0}


def _path(seed: int = 0, strokes: int = 2) -> ReplayPath:
    return scrape_path(0.10, strokes, np.random.default_rng(seed), Path("demo"))


class DepthProfileTest(unittest.TestCase):
    def test_the_depth_stays_within_zero_and_the_limit_whatever_is_drawn(self) -> None:
        for seed in range(8):
            profile = plan_depth_profile(_path(seed), POINT, DOWN, depth_range_m=(0.002, 0.003), perturb_m=0.0015, seed=seed)
            self.assertGreaterEqual(profile.depth_m.min(), 0.0)
            self.assertLessEqual(profile.depth_m.max(), MAX_DEPTH_M + 1e-12)
            self.assertLess(profile.depth_m[0], 1e-5)  # the start and the end pose stay the demonstration's
            self.assertLess(profile.depth_m[-1], 1e-5)

    def test_the_same_seed_draws_the_same_profile_and_another_seed_another(self) -> None:
        path = _path()
        first = plan_depth_profile(path, POINT, DOWN, depth_range_m=(0.002, 0.003), perturb_m=0.0015, seed=7)
        again = plan_depth_profile(path, POINT, DOWN, depth_range_m=(0.002, 0.003), perturb_m=0.0015, seed=7)
        other = plan_depth_profile(path, POINT, DOWN, depth_range_m=(0.002, 0.003), perturb_m=0.0015, seed=8)
        np.testing.assert_array_equal(first.depth_m, again.depth_m)
        self.assertFalse(np.array_equal(first.depth_m, other.depth_m))

    def test_without_errors_it_is_the_fixed_offset_it_replaces(self) -> None:
        path = _path()
        profile = plan_depth_profile(path, POINT, DOWN, depth_range_m=(0.002, 0.002))
        self.assertEqual(profile.events, ())
        self.assertFalse(profile.perturbed.any())
        np.testing.assert_allclose(
            path.with_depth(profile).positions, path.deepened(DOWN * 0.002, POINT).positions, atol=1e-4
        )

    def test_the_tool_goes_as_deep_as_told(self) -> None:
        path = _path()
        profile = plan_depth_profile(path, POINT, DOWN, depth_range_m=(0.0025, 0.0025), perturb_m=0.0015, seed=1)
        deep = path.with_depth(profile)
        moved = (contact_point_positions(deep.positions[::40], POINT) - contact_point_positions(path.positions[::40], POINT)) @ DOWN
        np.testing.assert_allclose(moved, profile.depth_m[::40], atol=5e-5)

    def test_a_landing_error_is_complete_well_before_the_tool_lands(self) -> None:
        path = _path()
        stretches = working_stretches(path.times[::10], -(contact_point_positions(path.positions[::10], POINT) @ DOWN))
        profile = plan_depth_profile(path, POINT, DOWN, depth_range_m=(0.002, 0.002), perturb_m=0.001, seed=3, stretches=stretches)
        landing = stretches[0][0]
        before = (path.times > landing - 0.9 * PERTURB_LEAD_S) & (path.times < landing - 0.1)
        self.assertLess(np.ptp(profile.depth_m[before]), 2e-5)  # held: the joints' history shows nothing of it
        self.assertEqual(profile.events[0][0], landing)

    def test_building_marks_only_errors_put_in_while_the_tool_is_down(self) -> None:
        profile = plan_depth_profile(_path(), POINT, DOWN, depth_range_m=(0.002, 0.002), perturb_m=0.001, seed=3)
        self.assertTrue(profile.building.any())
        self.assertFalse((profile.building & ~profile.contact).any())

    def test_it_is_saved_with_the_replay(self) -> None:
        profile = plan_depth_profile(_path(), POINT, DOWN, depth_range_m=(0.002, 0.003), perturb_m=0.001, seed=3)
        with tempfile.TemporaryDirectory() as temporary:
            with np.load(profile.save(Path(temporary))) as stored:
                np.testing.assert_array_equal(stored["depth_m"], profile.depth_m)
                self.assertEqual(len(stored["event_time_s"]), len(profile.events))
        summary = profile.summary()
        self.assertEqual(summary["seed"], 3)
        self.assertLessEqual(summary["max_mm"], 3.0)
        json.dumps(summary)

    def test_another_path_s_profile_is_refused(self) -> None:
        profile = plan_depth_profile(_path(0), POINT, DOWN, depth_range_m=(0.002, 0.002))
        with self.assertRaisesRegex(ValueError, "another path"):
            _path(1, strokes=1).with_depth(profile)


class CommandTermsTest(unittest.TestCase):
    def test_the_command_is_the_two_terms_scaled(self) -> None:
        path = _path()
        q = path.at(3.0)[0] + 0.01
        command, feedforward, feedback, scale = replay_command_terms(path, 3.0, q, 0.35)
        np.testing.assert_allclose(command, (feedforward + feedback) * scale)
        np.testing.assert_allclose(command, replay_command(path, 3.0, q, 0.35))
        self.assertEqual(replay_command_terms(path, 3.0, path.at(3.0)[0], 0.35)[3], 1.0)

    def test_a_replay_keeps_its_terms_and_they_are_written_next_to_it(self) -> None:
        class Clock:
            now = 0.0

            def __call__(self) -> float:
                return self.now

            def sleep(self, seconds: float) -> None:
                self.now += seconds

        class Arm:
            def __init__(self, q: np.ndarray, clock: Clock) -> None:
                self.q, self.clock = q.copy(), clock

            def state(self) -> dict:
                return {"qpos": self.q.copy()}

            def stream_velocity(self, velocity: np.ndarray) -> None:
                self.q = self.q + np.asarray(velocity) / 30.0

        path, clock = _path(strokes=1), Clock()
        outcome = run_replay(Arm(path.start, clock), path, rate_hz=30.0, max_speed=0.35, max_path_error=0.08, clock=clock, sleep=clock.sleep)
        self.assertTrue(outcome.completed)
        self.assertEqual(outcome.terms["feedforward"].shape[1], 7)
        self.assertEqual(len(outcome.terms["host_time_s"]), len(outcome.terms["feedback"]))
        with tempfile.TemporaryDirectory() as temporary:
            with np.load(save_command_terms(Path(temporary), outcome)) as stored:
                self.assertEqual(set(stored.files), {"host_time_s", "elapsed_s", "feedforward", "feedback", "scale"})
            self.assertIsNone(save_command_terms(Path(temporary), ReplayOutcome(True, None, 1.0, 0.0)))


class CollectorArgumentsTest(unittest.TestCase):
    def _args(self, *extra: str):
        parser = _create_parser()
        args = parser.parse_args(["--collect", "--external-camera-serial", "a", "--wrist-camera-serial", "b", "--hand-guide", "--replay", *extra])
        args.contact_limits = {"max_force_n": 10.0, "contact_point": POINT.tolist()}
        args.gel = None
        return parser, args

    def test_a_depth_range_and_errors_are_accepted_within_their_limits(self) -> None:
        parser, args = self._args("--replay-depth-range-mm", "2.5", "2.5", "--replay-perturb-mm", "1.5", "--replay-seed", "4")
        _validate_args(args, parser)
        profile = replay_depth_profile(args, _path(), Path("episode_000004"))
        self.assertAlmostEqual(profile.summary()["nominal_mm"], 2.5, places=2)
        self.assertEqual(profile.seed, replay_depth_profile(args, _path(), Path("episode_000004")).seed)
        self.assertNotEqual(profile.seed, replay_depth_profile(args, _path(), Path("episode_000006")).seed)

    def test_without_a_range_the_fixed_depth_stays(self) -> None:
        parser, args = self._args()
        _validate_args(args, parser)
        self.assertIsNone(replay_depth_profile(args, _path(), Path("episode_000004")))

    def test_what_is_out_of_bounds_is_refused(self) -> None:
        for extra in (
            ["--replay-depth-range-mm", "2", "3.5"],
            ["--replay-depth-range-mm", "3", "2"],
            ["--replay-perturb-mm", "1"],  # no range
            ["--replay-depth-range-mm", "2", "3", "--replay-perturb-mm", "2"],
            ["--replay-depth-range-mm", "2", "3", "--replay-depth-mm", "1"],
            ["--plan", "/nonexistent/peel3_plan.csv"],
        ):
            parser, args = self._args(*extra)
            with self.subTest(extra=extra), self.assertRaises(SystemExit), patch("sys.stderr"):
                _validate_args(args, parser)


class PlanTest(unittest.TestCase):
    def test_the_sheet_holds_out_what_the_tests_need(self) -> None:
        rows = generate_plan()
        self.assertEqual(check_plan(rows), [])
        counts = {key: cell["planned"] for key, cell in tally(rows, set()).items()}
        self.assertEqual(counts, {"train/low": 20, "train/high": 20, "test/low": 4, "test/high": 4, "validation/mid": 12, "test/mid": 12})
        self.assertEqual([row.stage for row in rows[:10]], ["pilot"] * 10)
        self.assertTrue(all(row.cell in TRAIN_CELLS for row in rows if row.split == "train"))
        self.assertTrue(all(row.cell in HELD_CELLS for row in rows if row.split == "test" and row.band != "mid"))
        self.assertEqual(generate_plan(), rows)  # drawn once: the same seed gives the same sheet

    def test_a_sheet_that_trains_on_the_held_out_band_is_refused(self) -> None:
        rows = generate_plan()
        bad = [PlanRow(**{**rows[0].metadata(), "band": "mid"}), *rows[1:]]
        self.assertTrue(any("middle band" in problem for problem in check_plan(bad)))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.csv"
            write_plan(path, rows)
            self.assertEqual(read_plan(path), rows)
            write_plan(path, bad)
            with self.assertRaisesRegex(ValueError, "not a usable collection sheet"):
                read_plan(path)

    def test_the_next_row_is_the_first_without_a_usable_episode(self) -> None:
        rows = generate_plan()
        self.assertEqual(next_row(rows, set()).config, 1)
        self.assertEqual(next_row(rows, {1, 2, 4}).config, 3)
        self.assertIsNone(next_row(rows, {row.config for row in rows}))


class EpisodeCheckTest(unittest.TestCase):
    """Each check has an episode it passes and one it fails."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.session = Path(cls.temporary.name) / "session"
        cls.ledger: list[dict[str, str]] = []
        for index in range(3):  # the reference episodes
            replay = write_pair(cls.session, index, {**LOW, "config": index + 1, "shim_mm": 1.0 + index}, seed=10 + index, depth_range_mm=(2.5, 2.5))
            result = peel_check.check_episode(replay, cls.ledger)
            assert result.verdict == "usable", result.reasons
            cls.ledger.append(peel_check.ledger_row(result))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def _check(self, index: int, plan: dict | None = None, **options):
        replay = write_pair(self.session, index, plan or {**LOW, "config": index + 1}, seed=40 + index, depth_range_mm=(2.5, 2.5), **options)
        return peel_check.check_episode(replay, self.ledger)

    def _failed(self, result) -> set[str]:
        return {check.name for check in result.checks if check.ok is False}

    def test_a_good_episode_is_usable_and_every_check_was_judged(self) -> None:
        result = self._check(10)
        self.assertEqual(result.verdict, "usable", result.reasons)
        self.assertEqual([check.ok for check in result.checks], [True] * 7)
        self.assertIn("USABLE", peel_check.format_episode(result))

    def test_e1_a_replay_that_stopped_or_was_not_registered_is_incomplete(self) -> None:
        self.assertEqual(self._failed(self._check(11, completed=False)), {"E1"})
        self.assertEqual(self._failed(self._check(12, register_plan=False)), {"E1"})
        result = self._check(13, peeled=None)
        self.assertIn("nobody said whether it peeled", result.reasons[0])

    def test_e2_a_gel_that_lost_its_markers(self) -> None:
        self.assertIn("E2", self._failed(self._check(14, tracked_share=0.6)))

    def test_e3_a_replay_that_took_no_peel_off(self) -> None:
        result = self._check(15, peeled=False)
        self.assertEqual(self._failed(result), {"E3"})
        self.assertEqual(result.verdict, "redo")

    def test_e4_e5_a_gel_that_does_not_follow_the_depth(self) -> None:
        self.assertEqual(self._failed(self._check(16, gel_follows_depth=False)), {"E4", "E5"})

    def test_e4_e5_are_not_judged_without_depth_errors(self) -> None:
        result = self._check(17, perturb_mm=0.0)
        self.assertEqual(result.verdict, "usable", result.reasons)
        self.assertEqual([check.ok for check in result.checks if check.name in ("E4", "E5")], [None, None])

    def test_e6_a_spacer_that_is_not_the_sheet_s(self) -> None:
        result = self._check(18, {**LOW, "config": 19, "band_mm": 30.0})  # the sheet says low; 30 mm are under it
        self.assertEqual(self._failed(result), {"E6"})

    def test_e7_a_tool_that_moved_in_the_grip_stops_the_collection(self) -> None:
        for index, options in ((19, {"shear_deg": 170.0}), (20, {"start_force_n": 6.0})):
            result = self._check(index, **options)
            self.assertEqual(self._failed(result), {"E7"}, [(check.name, check.ok, check.detail) for check in result.checks])
            self.assertEqual(result.verdict, "stop")
            self.assertIn("STOP COLLECTING", peel_check.format_episode(result))

    def test_an_unreadable_episode_is_reported_not_raised(self) -> None:
        result = peel_check.check_episode(self.session / "episode_999999", self.ledger)
        self.assertEqual(result.verdict, "redo")


class SetCheckTest(unittest.TestCase):
    def _collect(self, root: Path, count: int, **options) -> tuple[Path, dict]:
        plan_path = root / "peel3_plan.csv"
        rows = generate_plan()
        write_plan(plan_path, rows)
        status: dict = {}
        for index, row in enumerate(rows[:count]):
            replay = write_pair(root / "session", index, row.metadata(), seed=200 + index, depth_range_mm=(2.5, 2.5), **options)
            _, status = peel_check.check_and_record(replay, plan_path)
        return plan_path, status

    def test_touch_that_tells_of_the_landing_passes_and_the_set_is_tallied(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            plan_path, status = self._collect(Path(temporary), 10)
            self.assertTrue(status["S1"]["ok"], status["S1"])
            self.assertGreater(status["S1"]["gain"], 10 * abs(status["S1"]["gain_in_contact"]))
            self.assertTrue(status["S2"]["ok"])
            self.assertEqual(status["S3"]["tally"]["train/low"]["usable"] + status["S3"]["tally"]["train/high"]["usable"], status["usable"])
            self.assertTrue(status["S4"]["ok"])
            ledger = peel_check.read_ledger(plan_path.parent / peel_check.LEDGER_NAME)
            self.assertEqual(len(ledger), 10)
            # Checking an episode again replaces its row.
            peel_check.check_and_record(Path(temporary) / "session" / "episode_000001", plan_path)
            self.assertEqual(len(peel_check.read_ledger(plan_path.parent / peel_check.LEDGER_NAME)), 10)
            self.assertIn("S1", peel_check.format_status(status))
            saved = json.loads((plan_path.parent / peel_check.STATUS_NAME).read_text())
            self.assertEqual(saved["usable"], status["usable"])

    def test_touch_that_says_nothing_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, status = self._collect(root, 8, perturb_mm=0.0)
            # The same episodes with a gel that shows noise only: usable one by one (E4/E5 are not judged), useless as a set.
            rng = np.random.default_rng(0)
            for cache in root.glob("session/*/peel_check_cache.npz"):
                with np.load(cache) as stored:
                    deformation, tracked = stored["deformation"], stored["tracked"]
                shift = np.hypot(deformation[:, 0], deformation[:, 1])
                noise = rng.permutation(len(shift))
                np.savez(cache, deformation=deformation[noise], tracked=tracked)
            ledger = peel_check.read_ledger(root / peel_check.LEDGER_NAME)
            status = peel_check.set_status(ledger, None, root)
            self.assertIs(status["S1"]["ok"], False, status["S1"])

    def test_too_few_episodes_are_not_judged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            _, status = self._collect(Path(temporary), 2)
            self.assertIsNone(status["S1"]["ok"])
            self.assertIsNone(status["S2"]["ok"])


class PeelSessionTest(unittest.TestCase):
    def _session(self, root: Path, answers: list[str]) -> tuple[PeelSession, list[str]]:
        plan_path = root / "peel3_plan.csv"
        if not plan_path.exists():
            write_plan(plan_path, generate_plan())
        said: list[str] = []
        return PeelSession(plan_path, ask=lambda _: answers.pop(0), say=said.append, interactive=True), said

    def test_it_offers_the_next_configuration_and_takes_another_by_number(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session, said = self._session(Path(temporary), [""])
            self.assertEqual(session.choose().config, 1)
            self.assertIn("configuration 1 ", said[0])
            self.assertEqual(session.metadata()["peel_plan"]["config"], 1)
            session, said = self._session(Path(temporary), ["99", "7", ""])
            self.assertEqual(session.choose().config, 7)
            self.assertTrue(any("no configuration 99" in line for line in said))
            session, _ = self._session(Path(temporary), ["s"])
            self.assertIsNone(session.choose())

    def test_after_a_replay_it_registers_checks_and_says_the_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session, said = self._session(root, ["", "y", "7.5"])
            row = session.choose()
            replay = write_pair(root / "session", 0, row.metadata(), seed=5, depth_range_mm=(2.5, 2.5), peeled=None)
            self.assertEqual(session.after_replay({"replay": replay, "completed": True}), "usable")
            outcome = json.loads((replay / "metadata.json").read_text())["peel_outcome"]
            self.assertEqual(outcome, {"peeled": True, "peel_length_cm": 7.5})
            self.assertTrue(any("USABLE" in line for line in said))
            self.assertEqual(session.done(), {row.config})
            self.assertEqual(session.choose.__self__.rows[1].config, 2)

    def test_a_check_that_breaks_costs_neither_the_recording_nor_the_session(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session, said = self._session(root, ["", "n"])
            row = session.choose()
            replay = write_pair(root / "session", 0, row.metadata(), seed=5, peeled=None)
            with patch("fr3_demo.peel_session.check_and_record", side_effect=RuntimeError("boom")):
                self.assertIsNone(session.after_replay({"replay": replay, "completed": True}))
            self.assertTrue(any("the recording is saved" in line for line in said))
            self.assertTrue((replay / "trajectory.npz").exists())

    def test_no_replay_leaves_the_configuration_to_do(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session, said = self._session(Path(temporary), [""])
            session.choose()
            self.assertIsNone(session.after_replay({}))
            self.assertIn("still to do", said[-1])
            self.assertEqual(session.done(), set())


if __name__ == "__main__":
    unittest.main()
