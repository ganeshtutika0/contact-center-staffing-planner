"""Planning functions: call volume forecast, staffing need (Erlang C), roster gap, intraday check."""
import sqlite3

import numpy as np
import pandas as pd

from common import (AHT_DEFAULT, INTERVAL_S, SHRINKAGE, SL_TARGET, SL_THRESHOLD, open_grid)
from erlang import required_agents, scheduled_agents, service_level

DB = "staffing.db"
METHODS = {"last_week": "Same time last week", "median4": "Median of last 4 weeks",
           "profile": "Median of 6 weeks x level factor"}


def load_history(db=DB):
    with sqlite3.connect(db) as con:
        df = pd.read_sql("SELECT * FROM intervals", con, parse_dates=["ts"])
    return df


def load_roster(db=DB):
    with sqlite3.connect(db) as con:
        return pd.read_sql("SELECT * FROM roster", con, parse_dates=["ts"]).set_index("ts")["agents"]


def _lags(series, targets, n):
    """Values of the same weekday and time in the previous n weeks, as columns."""
    return pd.concat([series.reindex(targets - pd.Timedelta(weeks=k)).reset_index(drop=True)
                      for k in range(1, n + 1)], axis=1)


def _median_lags(series, targets, n):
    return np.nanmedian(_lags(series, targets, n).to_numpy(float), axis=1)


def forecast(hist, targets, train_end, methods=("last_week", "median4", "profile")):
    """Forecast calls for `targets` using only data before `train_end`."""
    s = hist.loc[hist.ts < train_end].set_index("ts")["calls"]
    targets = pd.DatetimeIndex(targets)
    out = pd.DataFrame({"ts": targets})
    with np.errstate(all="ignore"):
        med4 = _median_lags(s, targets, 4)
        out["median4"] = med4
        last = _lags(s, targets, 1).iloc[:, 0].to_numpy(float)
        out["last_week"] = np.where(np.isnan(last), med4, last)
        # profile: 6-week median multiplied by a level factor taken from the last 14 days
        recent = open_grid(train_end - pd.Timedelta(days=14), train_end - pd.Timedelta(days=1))
        recent = recent[recent.isin(s.index)]
        base_recent = _median_lags(s, recent, 6)
        actual_recent = s.reindex(recent).to_numpy(float)
        ok = ~np.isnan(base_recent) & ~np.isnan(actual_recent)
        level = actual_recent[ok].sum() / base_recent[ok].sum() if ok.any() else 1.0
        level = float(np.clip(level, 0.85, 1.2))
        out["profile"] = _median_lags(s, targets, 6) * level
    out["level_factor"] = level
    return out[["ts", *methods, "level_factor"]]


def evaluate(hist, holdout_start="2026-11-09", holdout_end="2026-11-22"):
    """Forecast the holdout period with data before it and measure the error (WAPE and bias)."""
    t0 = pd.Timestamp(holdout_start)
    targets = open_grid(t0, holdout_end)
    fc = forecast(hist, targets, t0)
    act = hist.set_index("ts")["calls"].reindex(targets).to_numpy(float)
    rows = []
    for m, name in METHODS.items():
        f = fc[m].to_numpy(float)
        ok = ~np.isnan(act) & ~np.isnan(f)
        wape = np.abs(act[ok] - f[ok]).sum() / act[ok].sum()
        bias = (f[ok] - act[ok]).sum() / act[ok].sum()
        rows.append({"method": name, "key": m, "wape_pct": round(100 * wape, 1),
                     "bias_pct": round(100 * bias, 1), "intervals": int(ok.sum())})
    return pd.DataFrame(rows)


def aht_forecast(hist, targets, train_end):
    s = hist.loc[hist.ts < train_end].set_index("ts")["aht"]
    with np.errstate(all="ignore"):
        v = _median_lags(s, pd.DatetimeIndex(targets), 4)
    return np.where(np.isnan(v), AHT_DEFAULT, v)


def staffing_plan(hist, roster, start, end, target=SL_TARGET, threshold=SL_THRESHOLD,
                  shrinkage=SHRINKAGE, aht=None, method="profile", train_end=None):
    """Forecast, required agents (Erlang C), rostered agents and the gap for each interval."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    train_end = train_end or start
    targets = open_grid(start, end)
    fc = forecast(hist, targets, train_end)
    calls = fc[method].to_numpy(float)
    ahts = aht_forecast(hist, targets, train_end) if aht is None else np.full(len(targets), float(aht))
    plan = pd.DataFrame({"ts": targets, "forecast_calls": np.round(calls, 1), "aht": np.round(ahts, 0)})
    plan["required_on_phone"] = [required_agents(c, a, target, threshold, INTERVAL_S) if c == c else 0
                                 for c, a in zip(calls, ahts)]
    plan["required_rostered"] = [scheduled_agents(r, shrinkage) for r in plan["required_on_phone"]]
    plan["rostered"] = roster.reindex(targets).to_numpy()
    plan["gap"] = plan["rostered"] - plan["required_rostered"]
    plan["status"] = np.where(plan.gap < 0, "understaffed", np.where(plan.gap > 2, "overstaffed", "ok"))
    return plan


def plan_summary(plan):
    """Short numbers for a staffing plan."""
    under = plan[plan.gap < 0]
    over = plan[plan.gap > 2]
    return {
        "intervals": len(plan),
        "understaffed_intervals": len(under),
        "understaffed_share_pct": round(100 * len(under) / max(1, len(plan)), 1),
        "missing_agent_hours": round(float(-under.gap.sum()) * 0.5, 1),
        "overstaffed_intervals": len(over),
        "surplus_agent_hours": round(float((over.gap - 2).sum()) * 0.5, 1),
        "peak_required_rostered": int(plan.required_rostered.max()),
    }


def intraday_reforecast(hist, roster, day, now, target=SL_TARGET, threshold=SL_THRESHOLD,
                        shrinkage=SHRINKAGE, window=4):
    """At time `now` compare actual calls with the forecast and correct the rest of the day.

    The correction factor is the ratio of actual to forecast calls in the last `window` intervals.
    """
    day, now = pd.Timestamp(day).normalize(), pd.Timestamp(now)
    plan = staffing_plan(hist, roster, day, day, target, threshold, shrinkage, train_end=day)
    actual = hist.set_index("ts")["calls"].reindex(plan.ts).to_numpy(float)
    plan["actual_calls"] = actual
    done = plan.ts < now
    recent = plan[done].tail(window)
    a, f = recent.actual_calls.sum(), recent.forecast_calls.sum()
    factor = float(np.clip(a / f, 0.7, 1.6)) if f > 0 and a == a else 1.0
    plan["reforecast_calls"] = np.round(np.where(done, plan.actual_calls, plan.forecast_calls * factor), 1)
    plan["required_rostered_new"] = [scheduled_agents(required_agents(c, a_, target, threshold, INTERVAL_S), shrinkage)
                                     if c == c else 0 for c, a_ in zip(plan.reforecast_calls, plan.aht)]
    plan["gap_new"] = plan["rostered"] - plan["required_rostered_new"]
    return plan, factor
