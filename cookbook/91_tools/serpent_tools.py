"""
Serpent Tools
=============

Demonstrates the Serpent toolkit for country-specific web search.

Setup:
    pip install -U "agno[serpent]"
    export SERPENT_API_KEY=...  # get a key at https://apiserpent.com
"""

from agno.agent import Agent
from agno.tools.serpent import SerpentTools

# ---------------------------------------------------------------------------
# Create Agent
# ---------------------------------------------------------------------------


agent = Agent(
    tools=[SerpentTools()],
)

# ---------------------------------------------------------------------------
# Run Agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    agent.print_response(
        "Search for the best coffee shops in London using country gb and cite the sources",
        markdown=True,
    )
