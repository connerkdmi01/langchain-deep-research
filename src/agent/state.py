from __future__ import annotations

from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, model_validator
from typing_extensions import TypedDict

from .prompts import DEFAULT_SYSTEM_PROMPT


class ResearchState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    search_queries: list[str]
    search_results: list[dict]
    report: str
    iteration: int
    max_iterations: int  # written once by generate_queries; read by should_continue


class ResearchConfig(BaseModel):
    num_searches: int = Field(default=3, ge=1, le=10)
    max_iterations: int = Field(default=2, ge=1, le=5)
    model: str = "claude-sonnet-4-20250514"
    search_api: Literal["tavily", "exa"] = "tavily"
    report_structure: Literal["standard", "bullet", "academic"] = "standard"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


class ReflectOutput(BaseModel):
    has_gaps: bool
    gap_description: str
    follow_up_queries: list[str]

    @model_validator(mode="after")
    def clear_queries_when_no_gaps(self) -> ReflectOutput:
        if not self.has_gaps:
            self.follow_up_queries = []
        return self


class GenerateQueriesOutput(BaseModel):
    queries: list[str]
