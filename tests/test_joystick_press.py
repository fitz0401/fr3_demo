"""Press counting on the raw Linux joystick event stream (2026-12-09).

peel-v3rt block 1 (2026-12-07): three trials ended as "operator_stop" before the first step with nobody touching Back.
joydev stops listening when its last reader closes, so Back pressed to end teleop or a trial is reported to the next
reader as still held, in the synthetic JS_EVENT_INIT burst sent on open. The reader counted that report as a press;
the runner had already taken its initial count, so the count differed and the trial stopped."""

import os
import threading
import time
import unittest

from fr3_demo.joystick import _EVENT, LinuxJoystick

INIT_BUTTON, BUTTON, BACK = 0x81, 0x01, 8


def press_counts(events: list[tuple[int, int, int]]) -> tuple[int, ...]:
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    js = LinuxJoystick("pipe")
    js._fd = read_fd
    js._axes, js._buttons, js._press_counts = [0.0] * 6, [False] * 12, [0] * 12
    thread = threading.Thread(target=js._read_loop, daemon=True)
    thread.start()
    for value, event_type, number in events:
        os.write(write_fd, _EVENT.pack(0, value, event_type, number))
    time.sleep(0.3)
    counts = js.snapshot().press_counts
    js._stop.set()
    thread.join(timeout=1.0)
    os.close(write_fd)
    os.close(read_fd)
    return counts


class JoystickPressCountTest(unittest.TestCase):
    def test_init_report_of_a_held_button_is_not_a_press(self) -> None:
        self.assertEqual(press_counts([(1, INIT_BUTTON, BACK), (0, INIT_BUTTON, 1)])[BACK], 0)

    def test_real_press_after_a_stale_init_report_counts(self) -> None:
        # stale "held" in the init report, then the operator really presses Back: the stop must not be lost
        self.assertEqual(press_counts([(1, INIT_BUTTON, BACK), (1, BUTTON, BACK), (0, BUTTON, BACK)])[BACK], 1)

    def test_press_release_press_counts_twice(self) -> None:
        self.assertEqual(press_counts([(0, INIT_BUTTON, BACK), (1, BUTTON, BACK), (0, BUTTON, BACK), (1, BUTTON, BACK)])[BACK], 2)


if __name__ == "__main__":
    unittest.main()
