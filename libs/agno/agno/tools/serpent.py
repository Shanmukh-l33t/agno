import json
from os import getenv
from typing import Any, Dict, List, Optional

from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error

try:
    from serpent_api import SerpentAPI, SerpentAPIError
except ImportError:
    raise ImportError("`serpent-api` not installed. Please install using `pip install serpent-api`")


class SerpentTools(Toolkit):
    """Web search with Serpent, localized by country.

    Args:
        api_key (Optional[str]): Serpent API key. Uses the SERPENT_API_KEY environment variable if omitted.
        enable_web_search (bool): Register the web_search tool. Default is True.
        all (bool): Register all available tools. Default is False.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        enable_web_search: bool = True,
        all: bool = False,
        **kwargs: Any,
    ):
        self.api_key = api_key or getenv("SERPENT_API_KEY")
        if not self.api_key:
            raise ValueError("SERPENT_API_KEY not set. Please set the SERPENT_API_KEY environment variable.")

        self.client = SerpentAPI(api_key=self.api_key)

        tools: List[Any] = []
        if all or enable_web_search:
            tools.append(self.web_search)

        super().__init__(name="serpent_tools", tools=tools, **kwargs)

    def web_search(self, query: str, country: str = "us", max_results: int = 5) -> str:
        """Search the web with Serpent and return country-specific results.

        Args:
            query (str): The search query.
            country (str): Two-letter country code for localized results. Default is "us".
            max_results (int): Maximum number of results to return, between 1 and 100. Default is 5.

        Returns:
            str: A JSON list of results, each with title, link and snippet keys. An empty
                list means the search succeeded with no results. A JSON object with an
                error key reports an invalid request or a failed API call.
        """
        if not query or not query.strip():
            return json.dumps({"error": "Please provide a query to search for"})
        if max_results < 1:
            return json.dumps({"error": "max_results must be at least 1"})
        if max_results > 100:
            return json.dumps({"error": "max_results must be at most 100"})

        log_debug(f"Searching Serpent for: {query} (country={country}, max_results={max_results})")
        try:
            response = self.client.quick_search(query, country=country, num=max_results)
        except SerpentAPIError as e:
            log_error(f"Serpent search failed: {e}")
            return json.dumps({"error": str(e)})

        if not isinstance(response, dict):
            log_error("Serpent search returned an unexpected response")
            return json.dumps({"error": "Unexpected response from the Serpent API"})

        results = response.get("results")
        organic = results.get("organic") if isinstance(results, dict) else None
        rows = organic if isinstance(organic, list) else []

        items: List[Dict[str, str]] = [
            {
                "title": row.get("title") or "",
                "link": row.get("url") or "",
                "snippet": row.get("snippet") or "",
            }
            for row in rows[:max_results]
            if isinstance(row, dict)
        ]
        return json.dumps(items, indent=2)
