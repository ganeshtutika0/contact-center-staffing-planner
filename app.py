import sqlite3

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import AHT_DEFAULT, INTERVAL_S, SHRINKAGE, SL_TARGET, SL_THRESHOLD
from erlang import occupancy, required_agents, scheduled_agents, service_level
from planning import (DB, METHODS, evaluate, intraday_reforecast, load_history, load_roster,
                      plan_summary, staffing_plan)

st.set_page_config(page_title="Contact Center Staffing Planner", layout="wide")
st.title("Contact center staffing planner")
st.caption("Call volume forecast, staffing need and roster check for a bank contact center. "
           "30-minute intervals. Generated example data.")


@st.cache_data
def data():
    with sqlite3.connect(DB) as con:
        quality = pd.read_sql("SELECT * FROM data_quality", con)
        events = pd.read_sql("SELECT * FROM events", con)
        daily = pd.read_sql("SELECT * FROM daily_calls", con, parse_dates=["day"])
    return load_history(), load_roster(), quality, events, daily


hist, roster, quality, events, daily = data()

with st.sidebar:
    st.header("Settings")
    target = st.slider("Service level target (%)", 60, 95, int(SL_TARGET * 100)) / 100
    threshold = st.slider("... answered within (seconds)", 10, 60, SL_THRESHOLD)
    shrinkage = st.slider("Shrinkage (%)", 10, 40, int(SHRINKAGE * 100)) / 100
    st.caption("Shrinkage is the share of rostered time in which agents are not available "
               "(breaks, training, sickness, holidays).")

ev = evaluate(hist)
best = ev.sort_values("wape_pct").iloc[0]
nxt_start, nxt_end = pd.Timestamp("2026-11-23"), pd.Timestamp("2026-11-29")
next_plan = staffing_plan(hist, roster, nxt_start, nxt_end, target, threshold, shrinkage)
past_plan = staffing_plan(hist, roster, "2026-11-09", "2026-11-22", target, threshold, shrinkage)
sm_next = plan_summary(next_plan)

tab = st.tabs(["Overview", "Forecast", "Staffing plan", "Intraday", "What-if", "Data quality", "Definitions"])

# ---------------------------------------------------------------- Overview
with tab[0]:
    c = st.columns(4)
    c[0].metric("Calls per weekday (average)", f"{daily[daily.day.dt.dayofweek < 5].calls.mean():,.0f}")
    c[1].metric("Forecast error (WAPE), best method", f"{best.wape_pct:.1f} %")
    c[2].metric("Average service level so far", f"{hist.sl.mean():.0f} %")
    c[3].metric("Next week: understaffed intervals", f"{sm_next['understaffed_share_pct']:.0f} %")
    c = st.columns(3)
    c[0].metric("Next week: missing agent hours", f"{sm_next['missing_agent_hours']:,.0f} h")
    c[1].metric("Next week: surplus agent hours", f"{sm_next['surplus_agent_hours']:,.0f} h")
    c[2].metric("Peak need next week (rostered agents)", sm_next["peak_required_rostered"])

    st.subheader("Calls per day")
    d = daily.assign(day_label=daily.day.dt.strftime("%d.%m."))
    d = d[d.calls > 0]
    chart = alt.Chart(d).mark_line(point=True).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%d.%m.")), y=alt.Y("calls:Q", title="calls"),
        tooltip=["day:T", "calls:Q"]).properties(height=280)
    st.altair_chart(chart, width="stretch")
    st.caption("The peaks on 13.-15.10. (campaign) and on 03.11. (online banking outage) are special events "
               "that no weekly pattern can predict. Mondays are the busiest weekday, Saturdays are short.")

    worst = next_plan[next_plan.gap < 0].sort_values("gap").head(1)
    txt = (f"Best forecast method: {best.method} (WAPE {best.wape_pct:.1f} %). "
           f"For {nxt_start:%d.%m.} to {nxt_end:%d.%m.} the roster is short in "
           f"{sm_next['understaffed_intervals']} of {sm_next['intervals']} intervals "
           f"({sm_next['missing_agent_hours']:.0f} agent hours) and has a surplus of "
           f"{sm_next['surplus_agent_hours']:.0f} agent hours in other intervals.")
    if len(worst):
        w = worst.iloc[0]
        txt += f" Largest shortage: {w.ts:%a %d.%m. %H:%M}, {int(-w.gap)} agents missing."
    st.info(txt)

# ---------------------------------------------------------------- Forecast
with tab[1]:
    st.write("Each method forecasts the last two weeks of the data (09.-22.11.) using only data before 09.11. "
             "The forecast is then compared with what really happened.")
    st.dataframe(ev.drop(columns="key").rename(columns={"wape_pct": "WAPE (%)", "bias_pct": "bias (%)"}),
                 hide_index=True, width="stretch")
    st.caption("WAPE = total absolute error divided by total calls. Bias > 0 means the method forecasts too many calls. "
               "With about 80 calls per interval, random variation alone causes roughly 9-10 % error, "
               "so no method can get much below that.")
    key = {v: k for k, v in METHODS.items()}[st.selectbox("Method", list(METHODS.values()), index=2)]
    days = pd.date_range("2026-11-09", "2026-11-21")
    days = [d for d in days if d.dayofweek < 6]
    day = st.selectbox("Day", days, index=0, format_func=lambda d: d.strftime("%a %d.%m.%Y"))
    from planning import forecast
    from common import open_grid
    t0 = pd.Timestamp("2026-11-09")
    targets = open_grid(day, day)
    fc = forecast(hist, targets, t0)
    act = hist.set_index("ts")["calls"].reindex(targets)
    pdf = pd.DataFrame({"time": targets, "Actual": act.to_numpy(), "Forecast": fc[key].to_numpy()}).melt("time")
    st.altair_chart(alt.Chart(pdf).mark_line(point=True).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("value:Q", title="calls per 30 min"),
        color=alt.Color("variable:N", title=None)).properties(height=320), width="stretch")

# ---------------------------------------------------------------- Staffing plan
with tab[2]:
    st.write("Required agents come from the forecast with Erlang C: the smallest number of agents on the phone "
             "that reaches the service level target. Shrinkage turns it into rostered agents.")
    sel = st.radio("Period", ["Next week (23.-29.11.)", "Last two weeks (09.-22.11.)"], horizontal=True)
    plan = next_plan if sel.startswith("Next") else past_plan
    s = plan_summary(plan)
    c = st.columns(3)
    c[0].metric("Understaffed intervals", f"{s['understaffed_intervals']} ({s['understaffed_share_pct']:.0f} %)")
    c[1].metric("Missing agent hours", f"{s['missing_agent_hours']:,.0f} h")
    c[2].metric("Surplus agent hours (more than 2 above need)", f"{s['surplus_agent_hours']:,.0f} h")
    days = sorted(plan.ts.dt.normalize().unique())
    day = st.selectbox("Day", days, format_func=lambda d: pd.Timestamp(d).strftime("%a %d.%m.%Y"), key="sp_day")
    p = plan[plan.ts.dt.normalize() == day]
    long = p.melt("ts", ["required_rostered", "rostered"], var_name="series", value_name="agents")
    long["series"] = long.series.map({"required_rostered": "Required (rostered)", "rostered": "Rostered"})
    st.altair_chart(alt.Chart(long).mark_line(interpolate="step-after").encode(
        x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("agents:Q", title="agents"),
        color=alt.Color("series:N", title=None)).properties(height=320), width="stretch")
    st.dataframe(p[["ts", "forecast_calls", "aht", "required_on_phone", "required_rostered", "rostered", "gap", "status"]]
                 .assign(ts=p.ts.dt.strftime("%H:%M")), hide_index=True, width="stretch")

# ---------------------------------------------------------------- Intraday
with tab[3]:
    st.write("During the day the real call volume often differs from the forecast. The tool compares both and "
             "corrects the rest of the day with the ratio of the last two hours.")
    days = [d for d in pd.date_range("2026-09-07", "2026-11-21") if d.dayofweek < 6]
    day = st.selectbox("Day", days, index=days.index(pd.Timestamp("2026-10-13")),
                       format_func=lambda d: d.strftime("%a %d.%m.%Y"), key="id_day")
    slots = list(pd.date_range(day + pd.Timedelta(hours=10), day + pd.Timedelta(hours=16), freq="30min"))
    now = st.select_slider("Current time", slots, value=slots[4], format_func=lambda t: t.strftime("%H:%M"))
    plan_i, factor = intraday_reforecast(hist, roster, day, now, target, threshold, shrinkage)
    c = st.columns(3)
    c[0].metric("Correction factor", f"{factor:.2f}")
    rest = plan_i[plan_i.ts >= now]
    c[1].metric("Missing agent hours, rest of the day", f"{-rest[rest.gap_new < 0].gap_new.sum() * 0.5:,.1f} h")
    c[2].metric("Missing agent hours, next 2 hours",
                f"{-plan_i[(plan_i.ts >= now) & (plan_i.ts < now + pd.Timedelta(hours=2)) & (plan_i.gap_new < 0)].gap_new.sum() * 0.5:,.1f} h")
    long = plan_i.melt("ts", ["forecast_calls", "actual_calls", "reforecast_calls"], var_name="series", value_name="calls")
    long["series"] = long.series.map({"forecast_calls": "Forecast (morning)", "actual_calls": "Actual",
                                      "reforecast_calls": "Corrected forecast"})
    long = long[~((long.series == "Actual") & (long.ts >= now))]
    long = long[~((long.series == "Corrected forecast") & (long.ts < now - pd.Timedelta(minutes=30)))]
    st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("ts:T", title=None, axis=alt.Axis(format="%H:%M")), y=alt.Y("calls:Q", title="calls per 30 min"),
        color=alt.Color("series:N", title=None)).properties(height=320), width="stretch")
    st.dataframe(rest[["ts", "reforecast_calls", "required_rostered_new", "rostered", "gap_new"]]
                 .assign(ts=rest.ts.dt.strftime("%H:%M"))
                 .rename(columns={"required_rostered_new": "required now", "gap_new": "gap"}),
                 hide_index=True, width="stretch")
    st.caption("Try 13.10. at 12:00: the campaign started and calls run well above the morning forecast.")

# ---------------------------------------------------------------- What-if
with tab[4]:
    st.write("How many agents does one interval need? Change the values and watch the result.")
    c = st.columns(3)
    calls = c[0].slider("Calls per 30 minutes", 10, 250, 120)
    aht = c[1].slider("Average handling time (seconds)", 150, 600, AHT_DEFAULT)
    agents_now = c[2].slider("Agents on the phone", 1, 80, 30)
    req = required_agents(calls, aht, target, threshold, INTERVAL_S)
    c = st.columns(4)
    c[0].metric("Workload (erlangs)", f"{calls * aht / INTERVAL_S:.1f}")
    c[1].metric("Agents needed on the phone", req)
    c[2].metric("Agents to roster (with shrinkage)", scheduled_agents(req, shrinkage))
    c[3].metric(f"Service level with {agents_now} agents",
                f"{100 * service_level(agents_now, calls, aht, threshold, INTERVAL_S):.0f} %",
                f"occupancy {100 * occupancy(agents_now, calls, aht, INTERVAL_S):.0f} %", delta_color="off")
    rows = [{"calls": n, "AHT": f"{a} s", "agents": required_agents(n, a, target, threshold, INTERVAL_S)}
            for a in (aht - 60, aht, aht + 60) for n in range(10, 251, 10)]
    st.altair_chart(alt.Chart(pd.DataFrame(rows)).mark_line().encode(
        x=alt.X("calls:Q", title="calls per 30 minutes"), y=alt.Y("agents:Q", title="agents needed on the phone"),
        color=alt.Color("AHT:N", title="handling time")).properties(height=300), width="stretch")
    st.caption("A call that takes one minute longer needs noticeably more agents, so average handling time is one of "
               "the most important levers.")

# ---------------------------------------------------------------- Data quality
with tab[5]:
    st.write("What the ETL found and fixed when it read the phone system export and the roster.")
    labels = {"rows_in_export": "Rows in the export", "duplicates_removed": "Duplicate rows removed",
              "negative_values": "Negative call values set to missing",
              "spikes_removed": "Impossible peaks (more than 6x the usual value) set to missing",
              "missing_or_invalid_intervals": "Intervals missing or invalid",
              "gaps_filled_by_interpolation": "Short gaps (up to 1 hour) filled by interpolation",
              "intervals_left_empty": "Longer gaps left empty", "intervals_without_roster": "Intervals without roster",
              "rows_loaded": "Intervals loaded into the database"}
    qd = quality.assign(check=quality.check.map(labels))
    st.dataframe(qd, hide_index=True, width="stretch")
    st.subheader("Special events in the data")
    st.dataframe(events, hide_index=True, width="stretch")

# ---------------------------------------------------------------- Definitions
with tab[6]:
    st.markdown("""
**Interval**: 30 minutes. Opening hours Monday to Friday 08:00-20:00, Saturday 09:00-14:00.

**AHT (average handling time)**: talk time plus after-call work per call, in seconds.

**Workload (erlangs)**: calls per interval x AHT / 1800 seconds. 10 erlangs means 10 agents are busy all the time.

**Service level**: share of calls answered within the threshold (here 80 % in 20 seconds).

**Erlang C**: formula for the waiting probability. It gives the smallest number of agents that reaches the service level.
It assumes that callers never hang up and that all agents are equal, which is a simplification.

**Occupancy**: workload divided by agents. The plan keeps it below 90 %, so agents are not busy every second.

**Shrinkage**: share of rostered time that agents are not available. Rostered agents = needed on the phone / (1 - shrinkage).

**Gap**: rostered minus required (rostered). Below 0: understaffed. More than 2 above: overstaffed.

**WAPE**: total absolute forecast error divided by total actual calls.

**Intraday management**: watching the day while it runs and correcting the plan when calls differ from the forecast.
""")
