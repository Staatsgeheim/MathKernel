"""Measure stdio startup or connections to warm HTTP/SSE services."""

import argparse
import asyncio
import json
import time
from fastmcp import Client
from fastmcp.client.transports import (
    SSETransport,
    StdioTransport,
    StreamableHttpTransport,
)


async def run(args):
    for i in range(args.runs):
        transport = (
            StdioTransport("mathkernel-mcp", [])
            if args.mode == "stdio"
            else (SSETransport if args.mode == "sse" else StreamableHttpTransport)(
                args.url
            )
        )
        start = time.perf_counter()
        async with Client(transport) as client:
            tools = await client.list_tools()
            connected = time.perf_counter()
            expr = await client.call_tool("math_parse", {"expression": "x*y"})
            answer = await client.call_tool(
                "math_differentiate",
                {"expr_id": expr.data["data"]["expr_id"], "variable": "x"},
            )
            print(
                json.dumps(
                    {
                        "mode": args.mode,
                        "run": i,
                        "tools": len(tools),
                        "connect_and_list_seconds": connected - start,
                        "warm_chain_seconds": time.perf_counter() - connected,
                        "correct": answer.data["data"]["result"] == "y",
                    }
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("stdio", "streamable-http", "sse"), default="stdio"
    )
    parser.add_argument("--url")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs <= 0 or (args.mode != "stdio" and not args.url):
        parser.error("Provide positive runs and an endpoint URL for network transports")
    asyncio.run(run(args))
