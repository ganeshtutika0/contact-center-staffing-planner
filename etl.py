"""ETL: read the phone system export and the roster export, clean them and load them into SQLite."""
import sqlite3

import numpy as np
import pandas as pd

from common import START, END, open_grid

DB = "staffing.db"
MAX_FILL = 2          # gaps of up to 2 intervals (1 hour) are filled, longer gaps stay empty
SPIKE_FACTOR = 6      # a value above 6 times the median of the same weekday and time is an error


def read_calls(path="data/call_data.csv"):
    df = pd.read_csv(path, sep=";", decimal=",", dtype={"Servicelevel_Prozent": str})
    df["ts"] = pd.to_datetime(df["Zeitstempel"], format="%d.%m.%Y %H:%M")
    df["sl"] = pd.to_numeric(df["Servicelevel_Prozent"].str.replace(",", "."), errors="coerce")
    return df.rename(columns={"Anrufe_eingehend": "calls", "Anrufe_beantwortet": "answered",
                              "AHT_Sekunden": "aht"})[["ts", "calls", "answered", "aht", "sl"]]


def read_roster(path="data/roster.csv"):
    df = pd.read_csv(path, sep=";")
    df["ts"] = pd.to_datetime(df["Zeitstempel"], format="%d.%m.%Y %H:%M")
    return df.rename(columns={"Agenten_eingeplant": "agents"})[["ts", "agents"]]


def clean(calls, start=START, end=END):
    """Returns (clean table on the full 30-minute opening-hour grid, quality report)."""
    q = {"rows_in_export": len(calls)}
    n = len(calls)
    calls = calls.drop_duplicates(subset="ts", keep="first")
    q["duplicates_removed"] = n - len(calls)

    calls = calls.set_index("ts").sort_index()
    neg = calls["calls"] < 0
    q["negative_values"] = int(neg.sum())
    calls.loc[neg, "calls"] = np.nan

    key = [calls.index.dayofweek, calls.index.hour * 2 + calls.index.minute // 30]
    med = calls["calls"].groupby(key).transform("median")
    spike = calls["calls"] > SPIKE_FACTOR * med
    q["spikes_removed"] = int(spike.sum())
    calls.loc[spike, "calls"] = np.nan

    grid = open_grid(start, end)
    full = calls.reindex(grid)
    full.index.name = "ts"
    missing = full["calls"].isna()
    q["missing_or_invalid_intervals"] = int(missing.sum())

    # run length of every gap, so that only short gaps are filled
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    fillable = missing & (run_len <= MAX_FILL)
    filled = full[["calls", "aht"]].interpolate(method="time", limit_area="inside")
    for col in ["calls", "aht"]:
        full.loc[fillable, col] = filled.loc[fillable, col]
    full["calls"] = full["calls"].round()
    full["filled"] = fillable
    q["gaps_filled_by_interpolation"] = int(fillable.sum())
    q["intervals_left_empty"] = int((missing & ~fillable).sum())
    return full.reset_index(), q


def load(db=DB):
    calls, q = clean(read_calls())
    roster = read_roster()
    events = pd.read_csv("data/known_events.csv")
    calls = calls.merge(roster, on="ts", how="left")
    q["intervals_without_roster"] = int(calls["agents"].isna().sum())
    q["rows_loaded"] = len(calls)
    with sqlite3.connect(db) as con:
        calls.rename(columns={"agents": "roster"}).to_sql("intervals", con, if_exists="replace", index=False)
        roster.to_sql("roster", con, if_exists="replace", index=False)
        events.to_sql("events", con, if_exists="replace", index=False)
        pd.DataFrame(list(q.items()), columns=["check", "value"]).to_sql(
            "data_quality", con, if_exists="replace", index=False)
        con.execute("DROP VIEW IF EXISTS daily_calls")
        con.execute("""CREATE VIEW daily_calls AS
            SELECT date(ts) AS day, SUM(calls) AS calls, ROUND(AVG(aht), 0) AS aht,
                   ROUND(AVG(sl), 1) AS service_level
            FROM intervals GROUP BY date(ts)""")
    return q


if __name__ == "__main__":
    for k, v in load().items():
        print(f"{k}: {v}")
