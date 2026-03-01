from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage


# ---------------------------------------------------------------------------
# Tier 1: Pure unit tests (no mocks)
# ---------------------------------------------------------------------------


def test_deduplicate_keeps_highest_score():
    from src.tools.search import deduplicate_results

    results = [
        {"url": "https://a.com", "title": "A", "content": "x", "score": 0.5},
        {"url": "https://a.com", "title": "A", "content": "x", "score": 0.9},
        {"url": "https://b.com", "title": "B", "content": "y", "score": 0.7},
    ]
    deduped = deduplicate_results(results)
    assert len(deduped) == 2
    a = next(r for r in deduped if r["url"] == "https://a.com")
    assert a["score"] == 0.9


def test_deduplicate_skips_missing_url():
    from src.tools.search import deduplicate_results

    results = [
        {"url": "https://a.com", "title": "A", "content": "x", "score": 0.5},
        {"title": "No URL", "content": "y", "score": 1.0},
    ]
    assert len(deduplicate_results(results)) == 1


def test_research_config_defaults():
    from src.agent.state import ResearchConfig

    cfg = ResearchConfig()
    assert cfg.num_searches == 3
    assert cfg.max_iterations == 2
    assert cfg.search_api == "tavily"
    assert cfg.report_structure == "standard"


def test_research_config_rejects_zero():
    from src.agent.state import ResearchConfig

    with pytest.raises(Exception):
        ResearchConfig(num_searches=0)
    with pytest.raises(Exception):
        ResearchConfig(max_iterations=0)


def test_reflect_output_clears_queries_when_no_gaps():
    from src.agent.state import ReflectOutput

    r = ReflectOutput(has_gaps=False, gap_description="", follow_up_queries=["stray"])
    assert r.follow_up_queries == []


def test_reflect_output_keeps_queries_when_gaps():
    from src.agent.state import ReflectOutput

    r = ReflectOutput(has_gaps=True, gap_description="missing info", follow_up_queries=["follow-up"])
    assert r.follow_up_queries == ["follow-up"]


def test_should_continue_routing():
    from src.agent.graph import should_continue

    assert should_continue({"search_queries": ["q"], "iteration": 0, "max_iterations": 2}) == "continue"
    assert should_continue({"search_queries": [],    "iteration": 0, "max_iterations": 2}) == "done"
    assert should_continue({"search_queries": ["q"], "iteration": 2, "max_iterations": 2}) == "done"


def test_format_results_summary():
    from src.agent.nodes import _format_results_summary

    results = [
        {"url": "https://a.com", "title": "Title A", "content": "Content A", "score": 0.9},
        {"url": "https://b.com", "title": "Title B", "content": "Content B", "score": 0.8},
    ]
    summary = _format_results_summary(results)
    assert "[1]" in summary and "Title A" in summary and "https://a.com" in summary
    assert "[2]" in summary and "Title B" in summary and "https://b.com" in summary


# ---------------------------------------------------------------------------
# Tier 2: Node unit tests (mocked LLM and search)
# ---------------------------------------------------------------------------


async def test_generate_queries_returns_correct_state():
    from src.agent.nodes import generate_queries
    from src.agent.state import GenerateQueriesOutput

    mock_chain = AsyncMock()
    mock_chain.ainvoke.return_value = GenerateQueriesOutput(queries=["q1", "q2", "q3"])
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_chain

    state = {"messages": [HumanMessage(content="test query")]}

    with patch("src.agent.nodes._build_llm", return_value=mock_llm):
        result = await generate_queries(state, {"configurable": {}})

    assert result["query"] == "test query"
    assert result["search_queries"] == ["q1", "q2", "q3"]
    assert result["iteration"] == 0
    assert result["max_iterations"] == 2  # ResearchConfig default


async def test_execute_searches_appends_to_existing():
    from src.agent.nodes import execute_searches

    existing = [{"url": "https://old.com", "title": "Old", "content": "", "score": 0.5}]
    new = [{"url": "https://new.com", "title": "New", "content": "", "score": 0.8}]

    state = {"search_queries": ["query"], "search_results": existing}

    with patch("src.agent.nodes.run_searches", new_callable=AsyncMock, return_value=new):
        result = await execute_searches(state, {"configurable": {}})

    urls = [r["url"] for r in result["search_results"]]
    assert "https://old.com" in urls
    assert "https://new.com" in urls


async def test_reflect_sets_queries_when_gaps():
    from src.agent.nodes import reflect
    from src.agent.state import ReflectOutput

    mock_chain = AsyncMock()
    mock_chain.ainvoke.return_value = ReflectOutput(
        has_gaps=True, gap_description="missing context", follow_up_queries=["follow-up"]
    )
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_chain

    state = {
        "query": "test",
        "search_results": [{"url": "https://a.com", "title": "A", "content": "x", "score": 0.9}],
        "iteration": 0,
        "search_queries": [],
    }

    with patch("src.agent.nodes._build_llm", return_value=mock_llm):
        result = await reflect(state, {"configurable": {}})

    assert result["iteration"] == 1
    assert result["search_queries"] == ["follow-up"]


async def test_reflect_does_not_set_queries_when_no_gaps():
    from src.agent.nodes import reflect
    from src.agent.state import ReflectOutput

    mock_chain = AsyncMock()
    mock_chain.ainvoke.return_value = ReflectOutput(
        has_gaps=False, gap_description="", follow_up_queries=[]
    )
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_chain

    state = {
        "query": "test",
        "search_results": [{"url": "https://a.com", "title": "A", "content": "x", "score": 0.9}],
        "iteration": 1,
        "search_queries": ["old"],
    }

    with patch("src.agent.nodes._build_llm", return_value=mock_llm):
        result = await reflect(state, {"configurable": {}})

    assert result["iteration"] == 2
    assert result["search_queries"] == []


async def test_write_report_returns_report_and_message():
    from src.agent.nodes import write_report

    mock_llm = AsyncMock()
    mock_llm.ainvoke.return_value = AIMessage(content="# Report\n\nFindings here.")

    state = {
        "query": "test query",
        "search_results": [{"url": "https://a.com", "title": "A", "content": "x", "score": 0.9}],
    }

    with patch("src.agent.nodes._build_llm", return_value=mock_llm):
        result = await write_report(state, {"configurable": {}})

    assert result["report"] == "# Report\n\nFindings here."
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)
    assert result["messages"][0].content == result["report"]


# ---------------------------------------------------------------------------
# Tier 3: Integration test (mock at HTTP boundary)
# ---------------------------------------------------------------------------


async def test_full_graph_single_iteration():
    from src.agent import graph
    from src.agent.state import GenerateQueriesOutput, ReflectOutput

    fake_results = [
        {"url": "https://example.com", "title": "Example", "content": "Content about the topic.", "score": 0.9}
    ]
    report_text = "# Test Report\n\nFindings [1].\n\n## Sources\n- [1] Example — https://example.com"

    # Route by schema type rather than call order — more robust against LangGraph's task scheduling
    def build_llm_side_effect(model):
        mock = MagicMock()

        def with_structured_output(schema):
            chain = AsyncMock()
            if schema == GenerateQueriesOutput:
                chain.ainvoke.return_value = GenerateQueriesOutput(queries=["q1", "q2"])
            elif schema == ReflectOutput:
                chain.ainvoke.return_value = ReflectOutput(
                    has_gaps=False, gap_description="", follow_up_queries=[]
                )
            return chain

        mock.with_structured_output.side_effect = with_structured_output
        mock.ainvoke = AsyncMock(return_value=AIMessage(content=report_text))
        return mock

    with patch("src.agent.nodes.run_searches", new_callable=AsyncMock, return_value=fake_results):
        with patch("src.agent.nodes._build_llm", side_effect=build_llm_side_effect):
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="What is fusion energy?")]}
            )

    assert result["report"] == report_text
    assert any(isinstance(m, AIMessage) and m.content == report_text for m in result["messages"])
    assert result["iteration"] == 1
    assert len(result["search_results"]) == 1
