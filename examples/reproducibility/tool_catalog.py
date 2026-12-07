"""Generate or check the public list of tool signatures from an installed server."""

import argparse
import asyncio
import json
from pathlib import Path
from fastmcp import Client
from mathkernel_mcp.server import mcp


async def generate():
    async with Client(mcp) as client:
        tools = sorted(await client.list_tools(), key=lambda t: t.name)
        return (
            json.dumps(
                [{"name": t.name, "inputSchema": t.inputSchema} for t in tools],
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("tool_catalog.json")
    content = asyncio.run(generate())
    if args.check:
        raise SystemExit(0 if path.read_text() == content else "Tool catalog changed")
    path.write_text(content, encoding="utf-8")
