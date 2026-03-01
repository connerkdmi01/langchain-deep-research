from __future__ import annotations

from typing import Literal

from langgraph.graph import END, StateGraph

from .nodes import execute_searches, generate_queries, reflect, write_report
from .state import ResearchState


def should_continue(state: ResearchState) -> Literal["continue", "done"]:
    has_follow_up = bool(state.get("search_queries"))
    under_limit = state["iteration"] < state.get("max_iterations", 2)
    if has_follow_up and under_limit:
        return "continue"
    return "done"


def build_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("generate_queries", generate_queries)
    builder.add_node("execute_searches", execute_searches)
    builder.add_node("reflect", reflect)
    builder.add_node("write_report", write_report)

    builder.set_entry_point("generate_queries")
    builder.add_edge("generate_queries", "execute_searches")
    builder.add_edge("execute_searches", "reflect")
    builder.add_conditional_edges(
        "reflect",
        should_continue,
        {"continue": "execute_searches", "done": "write_report"},
    )
    builder.add_edge("write_report", END)

    return builder.compile()


graph = build_graph()
