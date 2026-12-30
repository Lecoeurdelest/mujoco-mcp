"""Connect to the running server and inspect sessions without changing them."""

import argparse
import asyncio
import json
import sys

import httpx
from mcp import ClientSession, McpError
from mcp.client.streamable_http import streamable_http_client

CONNECT_SECONDS = 15


async def main(url: str) -> None:
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as client:
            async with asyncio.timeout(CONNECT_SECONDS):
                info = await client.initialize()
            print("Connected:", info.serverInfo.name, info.serverInfo.version)
            tools = (await client.list_tools()).tools
            print("Tools:", ", ".join(tool.name for tool in tools))
            result = await client.call_tool("mujoco_list_sessions", {})
            if result.isError:
                raise RuntimeError(result.content[0].text)
            print(json.dumps(json.loads(result.content[0].text), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    url = parser.parse_args().url
    try:
        asyncio.run(main(url))
    except Exception as error:
        while isinstance(error, ExceptionGroup):
            error = error.exceptions[0]
        if isinstance(error, httpx.HTTPStatusError):
            code, host = error.response.status_code, error.request.url.host
            advice = f" Start it with --allowed-host {host}, or connect to 127.0.0.1." if code == 421 else ""
            sys.exit(f"The server at {url} refused the request (HTTP {code}).{advice}")
        if not isinstance(error, (httpx.HTTPError, httpx.InvalidURL, McpError, TimeoutError)):
            raise
        reason = next(iter(str(error).splitlines()), type(error).__name__)
        sys.exit(f"No MCP server answers at {url} ({reason}). Start one first, e.g. make server-headless")
