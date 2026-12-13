"""Shared settings: opening hours and the 30-minute interval grid."""
import pandas as pd

START = "2026-08-31"          # first Monday of the history
END = "2026-11-22"            # last day with call data (12 weeks)
ROSTER_END = "2026-11-29"     # the roster is also planned for the following week
INTERVAL_S = 1800             # 30-minute intervals
SHRINKAGE = 0.25              # share of rostered time that is not available (breaks, training, sick)
AHT_DEFAULT = 330             # average handling time in seconds (used for the plan)
SL_TARGET = 0.80              # 80 percent of calls answered ...
SL_THRESHOLD = 20             # ... within 20 seconds


def open_slots(date):
    """Opening hours: Mon-Fri 08:00-20:00, Sat 09:00-14:00, Sunday closed."""
    d = pd.Timestamp(date).normalize()
    dow = d.dayofweek
    if dow <= 4:
        start, end = 8, 20
    elif dow == 5:
        start, end = 9, 14
    else:
        return []
    return list(pd.date_range(d + pd.Timedelta(hours=start), d + pd.Timedelta(hours=end),
                              freq="30min", inclusive="left"))


def open_grid(start, end):
    days = pd.date_range(start, end, freq="D")
    slots = [s for d in days for s in open_slots(d)]
    return pd.DatetimeIndex(slots)
