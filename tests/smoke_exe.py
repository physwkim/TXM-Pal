"""`python tests/smoke_exe.py dist/main.exe`: the frozen app starts and
answers over MCP, so every module it imports made it into the bundle."""
import os
import sys

import anyio
from mcp import Client, StdioServerParameters


async def main():
    server = StdioServerParameters(command=sys.argv[1], args=["--mcp"], env=dict(os.environ))
    async with Client(server) as c:
        tools = {t.name for t in (await c.list_tools()).tools}
        assert "gui_click" in tools, tools
        state = (await c.call_tool("gui_state", {})).structured_content
        assert state["windows"][0]["title"] == "TXM-Pal Agreement", state
        print(f"{sys.argv[1]}: started, {len(tools)} tools, showing {state['windows'][0]['title']!r}")


anyio.run(main)
