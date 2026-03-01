from __future__ import annotations

import asyncio
import logging
import os

logger = logging.getLogger(__name__)


async def search_tavily(query: str, max_results: int = 5) -> list[dict]:
    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = await client.search(query, max_results=max_results)
    return [
        {
            "url": r["url"],
            "title": r.get("title", ""),
            "content": r.get("content", ""),
            "score": r.get("score", 0.0),
        }
        for r in response.get("results", [])
    ]


async def search_exa(query: str, max_results: int = 5) -> list[dict]:
    from exa_py import AsyncExa

    client = AsyncExa(api_key=os.environ["EXA_API_KEY"])
    response = await client.search_and_contents(query, num_results=max_results, text=True)
    return [
        {
            "url": r.url,
            "title": r.title or "",
            "content": r.text or "",
            "score": r.score or 0.0,
        }
        for r in response.results
    ]


def deduplicate_results(results: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for result in results:
        url = result.get("url")
        if not url:
            continue
        if url not in seen or result["score"] > seen[url]["score"]:
            seen[url] = result
    return list(seen.values())


async def run_searches(
    queries: list[str],
    search_api: str,
    max_results_per_query: int = 5,
) -> list[dict]:
    if search_api == "tavily":
        if not os.environ.get("TAVILY_API_KEY"):
            raise EnvironmentError("TAVILY_API_KEY is not set")
        search_fn = search_tavily
    elif search_api == "exa":
        if not os.environ.get("EXA_API_KEY"):
            raise EnvironmentError("EXA_API_KEY is not set")
        search_fn = search_exa
    else:
        raise ValueError(f"Unknown search_api: {search_api!r}")

    batches = await asyncio.gather(
        *(search_fn(q, max_results=max_results_per_query) for q in queries),
        return_exceptions=True,
    )
    flat: list[dict] = []
    for query, batch in zip(queries, batches):
        if isinstance(batch, Exception):
            logger.warning("Search failed for query %r: %s", query, batch)
            continue
        flat.extend(batch)
    return deduplicate_results(flat)
