"""Frame-level desk drop tests; they need the real numpy and cv2, so run this file on its own."""

from __future__ import annotations

import unittest

import cv2  # noqa: F401  (loaded before anything can stub it)
import numpy as np

from app.safety import DeskDropWatcher


class TestDeskDropWatcher(unittest.TestCase):
    PASSER = {"x1": 0.40, "y1": 0.45, "x2": 0.60, "y2": 0.95}
    SEATED_ABOVE = {"x1": 0.52, "y1": 0.40, "x2": 0.70, "y2": 0.62}  # landing point is just outside the box
    SEATED_AWAY = {"x1": 0.60, "y1": 0.40, "x2": 0.78, "y2": 0.62}

    def _alerts(self, person_from: float, person_to: float, person: dict[str, float] = PASSER) -> int:
        """Drop a bright square off a desk at t=1.0 s while a person is in the picture for a while."""
        watcher = DeskDropWatcher("桌面", [[0.3, 0.2], [0.7, 0.2], [0.7, 0.4], [0.3, 0.4]])
        count = 0
        for i in range(75):
            t = i / 15
            frame = np.full((432, 768), 90, dtype=np.uint8)
            fallen = min(1.0, max(0.0, (t - 1.0) / 0.4)) ** 2
            y = int((0.36 + 0.30 * fallen) * 432)
            frame[y - 8 : y + 8, 376:392] = 220
            people = [person] if person_from <= t < person_to else []
            count += watcher.update(frame, now_ts=t, person_boxes=people) is not None
        return count

    def test_object_at_rest_below_the_desk_alerts_once(self) -> None:
        self.assertEqual(self._alerts(9, 9), 1)

    def test_person_who_left_before_the_verdict_still_rules_it_out(self) -> None:
        self.assertEqual(self._alerts(1.7, 2.3), 0)

    def test_chair_beside_a_seated_person_is_not_a_drop(self) -> None:
        self.assertEqual(self._alerts(0, 9, self.SEATED_ABOVE), 0)
        self.assertEqual(self._alerts(0, 9, self.SEATED_AWAY), 1)


if __name__ == "__main__":
    unittest.main()
