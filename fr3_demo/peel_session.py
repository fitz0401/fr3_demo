"""What the collector does with a collection sheet: say what to set up, register how it went, check the replay."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fr3_demo.peel_check import LEDGER_NAME, check_and_record, format_episode, format_status, read_ledger
from fr3_demo.peel_plan import PlanRow, next_row, read_plan
from fr3_demo.recording import update_episode_metadata


def _noop() -> None:
    return None


class PeelSession:
    """One collection session against a sheet (peel_plan) and its ledger (peel_check)."""

    def __init__(
        self,
        plan_path: Path,
        *,
        check: bool = True,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
        interactive: bool | None = None,
    ) -> None:
        self.plan_path = plan_path.expanduser().resolve()
        self.rows = read_plan(self.plan_path)
        self.ledger_path = self.plan_path.parent / LEDGER_NAME
        self.check = check
        self.ask, self.say = ask, say
        self.interactive = sys.stdin.isatty() if interactive is None else interactive
        self.current: PlanRow | None = None

    def done(self) -> set[int]:
        """The configurations that already have a usable episode."""

        return {
            int(row["config"])
            for row in read_ledger(self.ledger_path)
            if row.get("verdict") == "usable" and row.get("config", "").isdigit()
        }

    def choose(self, pause: Callable[[], None] = _noop, resume: Callable[[], None] = _noop) -> PlanRow | None:
        """Show the next configuration and let the operator take it, name another, or back out (None)."""

        done = self.done()
        row = next_row(self.rows, done)
        if row is None:
            self.say("\nEvery configuration on the sheet has a usable episode. Name one to record it again.")
        else:
            self.say(f"\nSet up {row.describe()}.")
        if not self.interactive:
            self.current = row
            return row
        pause()
        try:
            while True:
                answer = self.ask(
                    "  Enter when it is set up (or a configuration number to record that one, s to skip): "
                ).strip().lower()
                if answer == "s":
                    row = None
                    break
                if not answer:
                    if row is not None:
                        break
                    continue
                match = next((other for other in self.rows if str(other.config) == answer), None)
                if match is None:
                    self.say(f"    The sheet has no configuration {answer}.")
                    continue
                row = match
                self.say(f"  Set up {row.describe()}" + (" (it already has a usable episode)." if row.config in done else "."))
        except (EOFError, KeyboardInterrupt):
            row = None
        finally:
            resume()
        self.current = row
        return row

    def metadata(self) -> dict[str, Any]:
        return {} if self.current is None else {"peel_plan": self.current.metadata()}

    def register_outcome(self, replay: Path, pause: Callable[[], None] = _noop, resume: Callable[[], None] = _noop) -> None:
        """Ask whether the replay took the peel off, and how long the peel is."""

        if not self.interactive:
            return
        outcome: dict[str, Any] = {}
        pause()
        try:
            while "peeled" not in outcome:
                answer = self.ask("  Did the replay take peel off? [y/n]: ").strip().lower()
                if answer in ("y", "n"):
                    outcome["peeled"] = answer == "y"
            if outcome["peeled"]:
                answer = self.ask("  Length of the peel in cm (blank to skip): ").strip()
                try:
                    if answer:
                        outcome["peel_length_cm"] = float(answer)
                except ValueError:
                    self.say("    Not a number: skipped.")
        except (EOFError, KeyboardInterrupt):
            self.say("\n  Not registered.")
        finally:
            resume()
        if "peeled" in outcome:
            update_episode_metadata(replay, peel_outcome=outcome)

    def after_replay(
        self, report: dict[str, Any], pause: Callable[[], None] = _noop, resume: Callable[[], None] = _noop
    ) -> str | None:
        """Register and check the replay just recorded; returns its verdict (None when nothing was recorded)."""

        row, self.current = self.current, None
        replay = report.get("replay")
        if replay is None:
            if row is not None:
                self.say(f"No replay was recorded: configuration {row.config} is still to do.")
            return None
        self.register_outcome(replay, pause, resume)
        if not self.check:
            return None
        try:
            result, status = check_and_record(replay, self.plan_path, replay.parent.parent)
        except Exception as error:  # the check must never cost a recording or the session
            self.say(f"The check did not run ({type(error).__name__}: {error}); the recording is saved. Later: fr3-peel-check {replay} --plan {self.plan_path}")
            return None
        self.say("\n" + format_episode(result))
        self.say(format_status(status))
        return result.verdict
