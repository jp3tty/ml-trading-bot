"""Bar filters shared by training and (later) live inference."""
import os

import pandas as pd

LEGACY_DIRS = {'historical_4h'}   # Nov-2024 IEX snapshot: read exactly as it was trained


def regular_hours_only(df, bar_minutes=240):
    """Keep bars whose window overlaps the regular US session (9:30–16:00 ET).

    SIP fills pre-market (08:00 UTC) and after-hours (20:00 UTC in summer, 00:00)
    bars that IEX rarely did; dropping them restores the ~2.3 bars/day schedule
    the models were built on (12:00, 16:00, plus 20:00 in winter when it covers
    3–4 pm EST). Daylight saving handled via America/New_York.
    """
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize('UTC')
    loc = idx.tz_convert('America/New_York')
    start = loc.hour * 60 + loc.minute
    return df[(start < 16 * 60) & (start + bar_minutes > 9 * 60 + 30)]


def wants_regular_hours(data_dir):
    """True for every data folder except the legacy Nov-2024 IEX snapshot."""
    return os.path.basename(os.path.normpath(data_dir)) not in LEGACY_DIRS
