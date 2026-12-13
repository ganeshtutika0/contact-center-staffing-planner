"""MCP server: lets an AI assistant (for example Claude Desktop) call the planning functions as tools.

The server contains no AI. It only offers read-only tools that read the SQLite database (staffing.db).
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd
from mcp.server.fastmcp import FastMCP

from common import AHT_DEFAULT, INTERVAL_S, SHRINKAGE, SL_TARGET, SL_THRESHOLD
from erlang import occupancy, required_agents, scheduled_agents
from planning import (evaluate, intraday_reforecast, load_history, load_roster, plan_summary,
                      staffing_plan)

DB = str(Path(__file__).with_name("staffing.db"))
mcp = FastMCP("contact-center-staffing")


def _data():
    return load_history(DB), load_roster(DB)


@mcp.tool()
def forecast_accuracy() -> str:
    """How accurate are the call volume forecasts? Error (WAPE) and bias per method on the last two weeks."""
    hist, _ = _data()
    return evaluate(hist).drop(columns="key").to_json(orient="records")


@mcp.tool()
def staffing_gap(day: str) -> str:
    """Required versus rostered agents for one day (YYYY-MM-DD, Monday to Saturday).
    Returns a summary and the five intervals with the largest shortage."""
    hist, roster = _data()
    d = pd.Timestamp(day)
    plan = staffing_plan(hist, roster, d, d)
    if plan.empty:
        return json.dumps({"error": "the contact center is closed on this day"})
    worst = plan.sort_values("gap").head(5)
    worst = worst.assign(time=worst.ts.dt.strftime("%H:%M"))[
        ["time", "forecast_calls", "required_rostered", "rostered", "gap"]]
    return json.dumps({"day": day, "summary": plan_summary(plan),
                       "largest_shortages": worst.to_dict(orient="records")})


@mcp.tool()
def week_overview(start_day: str) -> str:
    """Summary of the staffing gap for the 7 days from start_day (YYYY-MM-DD)."""
    hist, roster = _data()
    s = pd.Timestamp(start_day)
    plan = staffing_plan(hist, roster, s, s + pd.Timedelta(days=6))
    return json.dumps(plan_summary(plan))


@mcp.tool()
def agents_needed(calls_per_30min: int, aht_seconds: int = AHT_DEFAULT,
                  service_level_target: float = SL_TARGET, answer_within_seconds: int = SL_THRESHOLD,
                  shrinkage: float = SHRINKAGE) -> str:
    """Erlang C: agents needed for one 30-minute interval."""
    req = required_agents(calls_per_30min, aht_seconds, service_level_target, answer_within_seconds, INTERVAL_S)
    return json.dumps({
        "workload_erlangs": round(calls_per_30min * aht_seconds / INTERVAL_S, 1),
        "agents_on_phone": req,
        "agents_to_roster": scheduled_agents(req, shrinkage),
        "occupancy_pct": round(100 * occupancy(req, calls_per_30min, aht_seconds), 1)})


@mcp.tool()
def intraday_check(day: str, time: str) -> str:
    """At `time` (HH:MM) on `day` (YYYY-MM-DD): do actual calls differ from the forecast, and how many agents
    are missing in the next two hours?"""
    hist, roster = _data()
    d = pd.Timestamp(day)
    now = pd.Timestamp(f"{day} {time}")
    plan, factor = intraday_reforecast(hist, roster, d, now)
    nxt = plan[(plan.ts >= now) & (plan.ts < now + pd.Timedelta(hours=2))]
    return json.dumps({"correction_factor": round(factor, 2),
                       "missing_agent_hours_next_2h": round(float(-nxt[nxt.gap_new < 0].gap_new.sum()) * 0.5, 1),
                       "worst_gap_next_2h": int(nxt.gap_new.min()) if len(nxt) else None})


@mcp.tool()
def data_quality_report() -> str:
    """What the ETL cleaned: duplicates, negative values, spikes, gaps."""
    with sqlite3.connect(DB) as con:
        return pd.read_sql("SELECT * FROM data_quality", con).to_json(orient="records")


if __name__ == "__main__":
    mcp.run()
