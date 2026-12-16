# Contact center staffing planner

A small workforce management project for a bank contact center: forecast the number of calls, work out how
many agents are needed, compare that with the roster and correct the plan during the day.

It reads two raw exports (phone system and roster), cleans them (ETL), stores them in SQLite, and shows the
results in a Streamlit web app. A small MCP server lets an AI assistant ask the same questions through tools.

## Why I built this and how

I wanted to understand how a call volume forecast turns into a staffing need, and what a wrong plan costs in agent hours.

- **My questions:** How accurate is a simple forecast? How many agents are needed per interval? Where does the roster have gaps or surplus?
- **My decisions:** I chose simple forecasting methods that can be explained (last-weeks median, weekly profile), the Erlang C method for staffing, an intraday check for unexpected call spikes, and an MCP server for AI-assisted questions.
- **Tools:** I built this with an AI coding assistant. I specified the method and the checks, reviewed the code, and tested it. I read the results against what I expected.
- **Data:** the data is generated example data, not from a real contact center.


![Overview](screenshots/overview.png)

![Staffing plan](screenshots/staffing_plan.png)

## The problem in simple words

A contact center has to have the right number of agents at the right time. Too few and customers wait
for a long time. Too many and the bank pays for agents who have nothing to do. Three questions come up every day:

1. **Workforce planning:** how many calls will come in each 30 minutes next week?
2. **Staffing need:** how many agents does that need, so that 80 % of calls are answered within 20 seconds?
3. **Intraday management:** it is 12:00 and more calls than expected are coming in. What now?

## What the project does

| File | Purpose |
|---|---|
| `make_sample_data.py` | creates example exports: 12 weeks of 30-minute call data, the roster, two special events |
| `etl.py` | reads and cleans both exports, loads SQLite (`staffing.db`), writes a data quality report |
| `erlang.py` | Erlang C: agents needed for a service level target |
| `planning.py` | forecast methods, forecast evaluation, staffing gap, intraday correction |
| `app.py` | Streamlit app: Overview, Forecast, Staffing plan, Intraday, What-if, Data quality, Definitions |
| `mcp_server.py` | MCP server with six read-only tools; `demo_client.py` calls them |
| `tests/` | 9 tests (Erlang C against a known value, cleaning, forecast logic, gap, MCP tools) |

## Cleaning steps (in `etl.py`)

| Problem | What the ETL does |
|---|---|
| German format (`;`, decimal comma, `dd.mm.yyyy`) | converts to numbers and timestamps |
| Duplicate rows | removes them |
| Negative call counts | sets them to missing |
| Impossible peaks (more than 6 times the usual value for that weekday and time) | sets them to missing |
| Missing intervals | builds the full grid of opening hours (Mon-Fri 08-20, Sat 09-14) |
| Gaps of up to 1 hour | fills them by interpolation and marks them |
| Longer gaps | leaves them empty; forecasts ignore them |

## Methods

**Forecast** (compared on the last two weeks, using only earlier data):

- Same time last week
- Median of the last 4 weeks (same weekday and time)
- Median of 6 weeks multiplied by a level factor from the last 14 days

**Staffing need:** Erlang C finds the smallest number of agents on the phone that reaches 80 % in 20 seconds
with an occupancy below 90 %. Shrinkage (25 %: breaks, training, sickness) turns it into rostered agents.

**Intraday:** the ratio of actual to forecast calls in the last two hours corrects the rest of the day.

## Results on the example data

| Method | WAPE | Bias |
|---|---|---|
| Same time last week | 15.6 % | +4.5 % |
| Median of last 4 weeks | 11.2 % | +1.8 % |
| Median of 6 weeks x level factor | 11.0 % | +4.6 % |

- The last-week method is worst because the special events (campaign, outage) in a single week distort it. The
  medians are more robust.
- With about 80 calls per interval, random variation alone causes roughly 9-10 % error, so the two median
  methods are already close to what any forecast can reach on this data.
- For the next week (23.-29.11.) the roster is short in 38 of 130 intervals (54 agent hours) and has a surplus of
  150 agent hours in others. Shifts in 2-hour blocks are too high at the start of a block and too low at the end.
- Intraday example, 13.10. at 12:00: calls run 22 % above the forecast (campaign day). The corrected plan
  shows about 4.5 missing agent hours in the next two hours.

## Limits (please read)

- The data is **generated example data**, not real call center data. The patterns (weekday effect, two peaks per
  day, trend, campaign, outage) are placed on purpose.
- **Erlang C is a simplification.** It assumes that callers never hang up and that all agents are equal. Real
  planning tools often use Erlang A or simulation, and plan by skill group.
- The project does not optimise shifts or breaks. It shows where the existing roster is too high or too low.
- The forecast uses simple, explainable methods. There is no seasonal model for holidays and no machine
  learning; a natural next step is to add one and compare it with the same evaluation.
- The MCP server contains no AI. It offers tools; an AI assistant that supports MCP can use them to answer questions.

## Run it

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
pip install -r requirements.txt
python make_sample_data.py
python etl.py
streamlit run app.py
```

Tests: `pytest`. MCP demo: `python demo_client.py`.

To use the tools in Claude Desktop, add the server `mcp_server.py` to its MCP configuration (see the MCP documentation).
