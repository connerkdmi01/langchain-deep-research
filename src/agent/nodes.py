from __future__ import annotations

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..tools.search import run_searches
from .prompts import (
    GENERATE_QUERIES_PROMPT,
    REFLECT_PROMPT,
    REPORT_STRUCTURES,
    WRITE_REPORT_PROMPT,
)
from .state import GenerateQueriesOutput, ReflectOutput, ResearchConfig, ResearchState

logger = logging.getLogger(__name__)


def _get_config(config: RunnableConfig) -> ResearchConfig:
    return config.get("configurable", {}).get("research_config", ResearchConfig())


def _build_llm(model: str) -> ChatAnthropic:
    return ChatAnthropic(model=model)


def _format_results_summary(results: list[dict]) -> str:
    lines = []
    for i, r in enumerate(results, 1):
        snippet = r["content"][:300].replace("\n", " ")
        lines.append(f"[{i}] {r['title']} ({r['url']})\n    {snippet}")
    return "\n\n".join(lines)


async def generate_queries(state: ResearchState, config: RunnableConfig) -> dict:
    cfg = _get_config(config)
    llm = _build_llm(cfg.model).with_structured_output(GenerateQueriesOutput)
    query = state["messages"][0].content
    prompt = GENERATE_QUERIES_PROMPT.format(query=query, num_searches=cfg.num_searches)
    result: GenerateQueriesOutput = await llm.ainvoke([HumanMessage(content=prompt)])
    return {
        "query": query,
        "search_queries": result.queries[: cfg.num_searches],
        "iteration": 0,
        "max_iterations": cfg.max_iterations,
    }


async def execute_searches(state: ResearchState, config: RunnableConfig) -> dict:
    cfg = _get_config(config)
    new_results = await run_searches(state["search_queries"], search_api=cfg.search_api)
    existing = state.get("search_results") or []
    return {"search_results": existing + new_results}


async def reflect(state: ResearchState, config: RunnableConfig) -> dict:
    cfg = _get_config(config)
    llm = _build_llm(cfg.model).with_structured_output(ReflectOutput)
    summary = _format_results_summary(state["search_results"])
    prompt = REFLECT_PROMPT.format(
        query=state["query"],
        search_results_summary=summary,
    )
    result: ReflectOutput = await llm.ainvoke([HumanMessage(content=prompt)])
    updates: dict = {
        "iteration": state["iteration"] + 1,
        "search_queries": result.follow_up_queries if result.has_gaps else [],
    }
    return updates


async def write_report(state: ResearchState, config: RunnableConfig) -> dict:
    cfg = _get_config(config)
    llm = _build_llm(cfg.model)
    numbered_refs = _format_results_summary(state["search_results"])
    report_fmt = REPORT_STRUCTURES.get(cfg.report_structure, REPORT_STRUCTURES["standard"])
    prompt = WRITE_REPORT_PROMPT.format(
        query=state["query"],
        numbered_references=numbered_refs,
        report_structure=report_fmt,
    )
    response = await llm.ainvoke(
        [HumanMessage(content=prompt)],
        config={"system": cfg.system_prompt},
    )
    report_text = response.content
    return {
        "report": report_text,
        "messages": [AIMessage(content=report_text)],
    }
