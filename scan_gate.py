"""Decide whether a scheduled GitHub run should scan now.

GitHub often starts scheduled jobs hours late, so the workflow fires every hour
and this script picks the useful ones: one scan in the morning window and one
in the afternoon window, New York time. A window counts as done once
signals.csv has a row from it, so a scan that fails before logging anything is
retried by the next hourly run.

Holidays and early closes are not known here; paper_trade_validator.py asks
Alpaca's clock before it scans. Standard library only, so this can run before
the project's dependencies are installed.
"""
import csv
import os
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
SIGNAL_LOG = "paper_trade_log/signals.csv"
WINDOWS = {
    "morning":   (time(9, 35), time(12, 45)),
    "afternoon": (time(12, 45), time(15, 40)),
}


def window_for(now_et):
    if now_et.weekday() >= 5:
        return None
    for name, (start, end) in WINDOWS.items():
        if start <= now_et.time() < end:
            return name
    return None


def should_scan(now_utc, scan_times_utc):
    """Return (run, reason). All datetimes are timezone-aware UTC."""
    now_et = now_utc.astimezone(NEW_YORK)
    window = window_for(now_et)
    if window is None:
        return False, f"{now_et:%a %H:%M} ET is outside the scan windows"
    for t in scan_times_utc:
        t_et = t.astimezone(NEW_YORK)
        if t_et.date() == now_et.date() and window_for(t_et) == window:
            return False, f"{window} scan already ran at {t_et:%H:%M} ET"
    return True, f"{window} scan due at {now_et:%H:%M} ET"


def logged_scan_times(path=SIGNAL_LOG):
    """Scan times from the signal log. The GitHub runner writes them in UTC."""
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        stamps = {row["timestamp"] for row in csv.DictReader(f)}
    return [datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in stamps]


if __name__ == "__main__":
    run, reason = should_scan(datetime.now(timezone.utc), logged_scan_times())
    print(reason)
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"run={'true' if run else 'false'}\n")
