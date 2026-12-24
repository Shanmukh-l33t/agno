"""Gainflow MCP Agent - Read a pricing page with one authenticated web tool

Connect an Agno agent to Gainflow's hosted MCP server, which exposes web
scraping, search and monitoring tools, and keep only `scrape_url` in the
registry. The example prints the registered tool names before it creates the
agent, so you can confirm the filter without making a model call.

Setup:
1. Install dependencies: `uv pip install "agno[mcp,openai]"`
   MCPTools builds its connection with FastMCP, which the `agno[mcp]` extra
   installs. Installing the `mcp` SDK alone is not enough.
2. Create a Gainflow API key at https://app.gainflow.ai/api-keys
3. Set `GAINFLOW_API_KEY` and `OPENAI_API_KEY` in your environment

Run: `python cookbook/91_tools/mcp/gainflow.py`

Gainflow MCP docs: https://docs.gainflow.ai/mcp-tools
"""

import asyncio
from os import getenv
from textwrap import dedent

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno.tools.mcp import MCPTools, StreamableHTTPClientParams
from agno.utils.log import log_error

GAINFLOW_MCP_URL = "https://mcp.gainflow.ai/mcp"
GAINFLOW_PRICING_URL = "https://gainflow.ai/pricing"


def build_server_params(api_key: str) -> StreamableHTTPClientParams:
    """Build the authenticated Streamable HTTP connection parameters."""
    return StreamableHTTPClientParams(
        url=GAINFLOW_MCP_URL,
        headers={"Authorization": f"Bearer {api_key}"},
    )


async def run_agent(page_url: str) -> None:
    """Connect with a bearer token, confirm the tool filter, then read the page."""
    api_key = getenv("GAINFLOW_API_KEY")
    if not api_key:
        log_error("GAINFLOW_API_KEY environment variable not set.")
        return

    async with MCPTools(
        transport="streamable-http",
        server_params=build_server_params(api_key),
        include_tools=["scrape_url"],
    ) as gainflow_tools:
        tool_names = sorted(gainflow_tools.get_functions())
        print(f"Registered tools: {tool_names}")
        if tool_names != ["scrape_url"]:
            log_error(
                f"Expected only scrape_url, got {tool_names}. Check the key's scopes."
            )
            return

        agent = Agent(
            name="GainflowAgent",
            model=OpenAIResponses(id="gpt-5.6-luna"),
            tools=[gainflow_tools],
            markdown=True,
            instructions=dedent("""\
                You read web pages with Gainflow's scrape_url tool.

                - Read the page before answering; never answer from memory
                - Report each plan's amount, billing unit and billing period together,
                  for example "$19 per month"
                - Include any annual billing condition the page states for a plan
                - End with the source URL of the page you scraped
                - If the page shows no price, say so instead of estimating
            """),
        )
        await agent.aprint_response(
            f"Read {page_url} and report the plans and their prices.",
            stream=True,
        )


# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    asyncio.run(run_agent(GAINFLOW_PRICING_URL))
