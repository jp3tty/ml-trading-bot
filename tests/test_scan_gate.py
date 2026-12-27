"""Tests for the scan gate.

Run from the project folder: poetry run python -m unittest tests.test_scan_gate
"""
import unittest
from datetime import datetime, timezone

from scan_gate import should_scan


def utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


class Gate(unittest.TestCase):
    def test_windows(self):
        self.assertTrue(should_scan(utc("2026-12-28T15:17"), [])[0])    # 10:17 ET
        self.assertFalse(should_scan(utc("2026-12-28T14:17"), [])[0])   # 9:17 ET
        self.assertTrue(should_scan(utc("2026-07-06T14:17"), [])[0])    # 10:17 ET in summer
        self.assertFalse(should_scan(utc("2026-12-28T20:45"), [])[0])   # 15:45 ET
        self.assertFalse(should_scan(utc("2026-12-26T16:00"), [])[0])   # Saturday

    def test_once_per_window(self):
        done = [utc("2026-12-28T15:20")]
        self.assertFalse(should_scan(utc("2026-12-28T16:17"), done)[0])
        self.assertTrue(should_scan(utc("2026-12-28T18:17"), done)[0])
        self.assertTrue(should_scan(utc("2026-12-29T15:17"), done)[0])


if __name__ == "__main__":
    unittest.main()
