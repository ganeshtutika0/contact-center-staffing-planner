"""Calls every MCP tool once, like an AI assistant would. Run: python demo_client.py"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

CALLS = [("forecast_accuracy", {}), ("staffing_gap", {"day": "2026-11-24"}),
         ("week_overview", {"start_day": "2026-11-23"}), ("agents_needed", {"calls_per_30min": 120}),
         ("intraday_check", {"day": "2026-10-13", "time": "12:00"}), ("data_quality_report", {})]


async def main():
    params = StdioServerParameters(command=sys.executable, args=["mcp_server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("Tools:", [t.name for t in tools.tools], "\n")
            for name, args in CALLS:
                res = await session.call_tool(name, args)
                print(name, args, "\n  ->", res.content[0].text[:300], "\n")


asyncio.run(main())
