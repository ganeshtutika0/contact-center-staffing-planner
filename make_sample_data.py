"""Creates example exports of a bank contact center (generated data, not real customer data).

Files in data/:
  call_data.csv    phone system export, 30-minute values, German format (; and decimal comma)
  roster.csv       planned agents per interval (workforce management export)
  known_events.csv special events placed in the data, used to check the forecast
"""
import numpy as np
import pandas as pd

from common import (START, END, ROSTER_END, AHT_DEFAULT, SHRINKAGE, SL_TARGET,
                    SL_THRESHOLD, INTERVAL_S, open_slots)
from erlang import required_agents, scheduled_agents, service_level

rng = np.random.default_rng(7)

WEEKDAY_FACTOR = {0: 1.25, 1: 1.05, 2: 0.95, 3: 0.95, 4: 0.90, 5: 0.55}
BASE_DAILY_CALLS = 1900
TREND_PER_WEEK = 0.004

EVENTS = [
    ("2026-10-13 08:00", "2026-10-15 20:00", "campaign", "App release and mailing: +35% calls", 1.35),
    ("2026-11-03 10:00", "2026-11-03 13:00", "outage", "Online banking outage: +90% calls, longer calls", 1.90),
]


def shape(ts):
    """Typical intraday curve: morning peak, lunch dip, second peak in the afternoon."""
    h = ts.hour + ts.minute / 60
    return (0.45 + 0.9 * np.exp(-0.5 * ((h - 10.0) / 1.3) ** 2)
            + 0.55 * np.exp(-0.5 * ((h - 16.0) / 1.5) ** 2)
            - 0.2 * np.exp(-0.5 * ((h - 13.0) / 0.6) ** 2))


def daily_total(day, with_extras=True):
    total = BASE_DAILY_CALLS * WEEKDAY_FACTOR[day.dayofweek]
    if with_extras:
        week = (day - pd.Timestamp(START)).days // 7
        total *= 1 + TREND_PER_WEEK * week
        if day.day <= 3:                       # start of month: statements and salary questions
            total *= 1.15
    return total


def expected_calls(day, with_extras=True):
    slots = open_slots(day)
    if not slots:
        return [], np.array([])
    w = np.array([shape(s) for s in slots])
    return slots, daily_total(day, with_extras) * w / w.sum()


def make_history():
    rows = []
    days = pd.date_range(START, END, freq="D")
    for day in days:
        slots, exp = expected_calls(day)
        day_noise = rng.lognormal(0, 0.04)
        for s, e in zip(slots, exp):
            mult, aht_mult = 1.0, 1.0
            for a, b, kind, _, m in EVENTS:
                if pd.Timestamp(a) <= s < pd.Timestamp(b):
                    mult = m
                    if kind == "outage":
                        aht_mult = 1.25
            calls = rng.poisson(e * day_noise * mult)
            h = s.hour + s.minute / 60
            aht = (AHT_DEFAULT + 25 * np.sin((h - 8) / 12 * np.pi)) * aht_mult * rng.normal(1, 0.04)
            rows.append((s, int(calls), float(aht)))
    return pd.DataFrame(rows, columns=["ts", "calls", "aht"])


def make_roster():
    """Plan made from last quarter's average: flat level, shifts in 2-hour blocks."""
    rows = []
    for day in pd.date_range(START, ROSTER_END, freq="D"):
        slots, exp = expected_calls(day, with_extras=False)
        if not slots:
            continue
        sched = [scheduled_agents(required_agents(c, AHT_DEFAULT, SL_TARGET, SL_THRESHOLD, INTERVAL_S),
                                  SHRINKAGE) for c in exp]
        block = [max(sched[i:i + 4]) for i in range(0, len(sched), 4) for _ in range(len(sched[i:i + 4]))]
        for s, n in zip(slots, block):
            rows.append((s, int(n + rng.integers(-1, 2))))
    return pd.DataFrame(rows, columns=["ts", "agents"])


def main():
    hist, roster = make_history(), make_roster()
    df = hist.merge(roster, on="ts", how="left")

    # what the phone system reports: service level and answered calls depend on the agents on the phone
    day_shrink = {d: rng.normal(SHRINKAGE, 0.03) for d in df.ts.dt.normalize().unique()}
    answered, sl = [], []
    for r in df.itertuples():
        productive = max(1, int(round(r.agents * (1 - day_shrink[r.ts.normalize()]))))
        level = service_level(productive, r.calls, r.aht, SL_THRESHOLD, INTERVAL_S)
        level = float(np.clip(level + rng.normal(0, 0.02), 0, 1))
        abandoned = rng.binomial(r.calls, 0.2 * (1 - level)) if r.calls > 0 else 0
        answered.append(r.calls - abandoned)
        sl.append(level * 100)
    df["answered"], df["sl"] = answered, sl

    out = df[["ts", "calls", "answered", "aht", "sl"]].copy()
    # typical export problems
    out = pd.concat([out, out.sample(20, random_state=1)])                    # duplicate rows
    out = out[~out.ts.between("2026-10-21 14:00", "2026-10-21 15:30")]       # 4 missing intervals in a row
    out = out.drop(out.sample(26, random_state=2).index.intersection(out.index), errors="ignore")
    out = out.reset_index(drop=True)
    for i in rng.choice(len(out), 3, replace=False):
        out.loc[i, "calls"] = -1                                              # impossible negative value
    for i in rng.choice(len(out), 3, replace=False):
        out.loc[i, "calls"] = int(out.loc[i, "calls"] * 40 + 400)             # typing/export error
    out = out.sort_values("ts").reset_index(drop=True)

    exp = pd.DataFrame({
        "Zeitstempel": out.ts.dt.strftime("%d.%m.%Y %H:%M"),
        "Anrufe_eingehend": out.calls,
        "Anrufe_beantwortet": out.answered.round(0).astype("Int64"),
        "AHT_Sekunden": out.aht.round(0).astype("Int64"),
        "Servicelevel_Prozent": out.sl.round(1).astype(str).str.replace(".", ",", regex=False),
    })
    exp.to_csv("data/call_data.csv", sep=";", index=False)
    pd.DataFrame({"Zeitstempel": roster.ts.dt.strftime("%d.%m.%Y %H:%M"),
                  "Agenten_eingeplant": roster.agents}).to_csv("data/roster.csv", sep=";", index=False)
    pd.DataFrame([(a, b, k, d) for a, b, k, d, _ in EVENTS],
                 columns=["start", "end", "type", "description"]).to_csv("data/known_events.csv", index=False)
    print(f"call_data.csv: {len(exp)} rows | roster.csv: {len(roster)} rows | events: {len(EVENTS)}")


if __name__ == "__main__":
    main()
