import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import open_grid, open_slots
from erlang import erlang_c, required_agents, scheduled_agents, service_level
from etl import clean
from planning import forecast, intraday_reforecast, staffing_plan


def test_erlang_c_known_value():
    # 10 erlangs of traffic and 12 agents: well-known probability of waiting is about 0.449
    assert abs(erlang_c(12, 10) - 0.4494) < 0.001


def test_required_agents_meets_target_and_is_minimal():
    n = required_agents(100, 180, target=0.8, threshold=20)
    assert service_level(n, 100, 180, 20) >= 0.8
    assert service_level(n - 1, 100, 180, 20) < 0.8 or 100 * 180 / 1800 / (n - 1) > 0.9


def test_more_calls_need_more_agents_and_shrinkage_adds_agents():
    assert required_agents(150, 300) > required_agents(100, 300)
    assert scheduled_agents(20, 0.25) == 27


def test_opening_hours():
    assert len(open_slots("2026-09-07")) == 24      # Monday
    assert len(open_slots("2026-09-12")) == 10      # Saturday
    assert open_slots("2026-09-13") == []           # Sunday


def _calls(days=3, value=100):
    grid = open_grid("2026-09-07", pd.Timestamp("2026-09-07") + pd.Timedelta(days=days - 1))
    return pd.DataFrame({"ts": grid, "calls": value, "answered": value, "aht": 300.0, "sl": 90.0})


def test_clean_handles_duplicates_negatives_spikes_and_gaps():
    df = _calls(days=21)
    df = pd.concat([df, df.iloc[[5]]])                   # duplicate
    df.loc[df.index[10], "calls"] = -1                    # negative
    df.loc[df.index[20], "calls"] = 5000                  # spike
    df = df[~df.ts.isin(df.ts.iloc[40:45])]               # gap of 5 intervals
    full, q = clean(df, "2026-09-07", "2026-09-27")
    assert q["duplicates_removed"] == 1 and q["negative_values"] == 1 and q["spikes_removed"] == 1
    assert full.calls.iloc[10] == 100 and full.calls.iloc[20] == 100     # short gaps filled
    assert full.calls.iloc[40:45].isna().all()                            # long gap stays empty


def test_forecast_uses_only_earlier_data_and_follows_the_weekly_pattern():
    grid = open_grid("2026-09-07", "2026-10-04")
    hist = pd.DataFrame({"ts": grid, "calls": np.where(grid.dayofweek == 0, 200, 100), "aht": 300.0})
    t = open_grid("2026-10-05", "2026-10-06")
    fc = forecast(hist, t, pd.Timestamp("2026-10-05"))
    assert np.allclose(fc.loc[fc.ts.dt.dayofweek == 0, "median4"], 200)
    assert np.allclose(fc.loc[fc.ts.dt.dayofweek == 1, "median4"], 100)


def test_staffing_gap_and_intraday_factor():
    grid = open_grid("2026-09-07", "2026-10-06")
    hist = pd.DataFrame({"ts": grid, "calls": 100, "aht": 300.0})
    roster = pd.Series(10, index=grid)
    plan = staffing_plan(hist, roster, "2026-10-05", "2026-10-05")
    assert (plan.gap < 0).all()                            # 10 agents are far too few for 100 calls
    hist.loc[hist.ts.dt.date == pd.Timestamp("2026-10-05").date(), "calls"] = 150
    _, factor = intraday_reforecast(hist, roster, "2026-10-05", "2026-10-05 12:00")
    assert abs(factor - 1.5) < 0.01
