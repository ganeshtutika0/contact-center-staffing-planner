import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def _call(name, args):
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            return (await s.call_tool(name, args)).content[0].text


def test_agents_needed_tool():
    out = json.loads(asyncio.run(_call("agents_needed", {"calls_per_30min": 100, "aht_seconds": 180})))
    assert out["agents_on_phone"] == 14 and out["agents_to_roster"] == 19


def test_staffing_gap_tool_and_closed_sunday():
    out = json.loads(asyncio.run(_call("staffing_gap", {"day": "2026-11-24"})))
    assert out["summary"]["intervals"] == 24 and len(out["largest_shortages"]) == 5
    assert "error" in json.loads(asyncio.run(_call("staffing_gap", {"day": "2026-11-29"})))
