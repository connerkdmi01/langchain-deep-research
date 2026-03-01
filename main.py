from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deep Research Agent — generate a cited research report from a query."
    )
    parser.add_argument("query", nargs="?", help="Research query (reads from stdin if omitted)")
    parser.add_argument("--num-searches", type=int, default=3, metavar="N",
                        help="Search queries to generate per iteration (default: 3)")
    parser.add_argument("--max-iterations", type=int, default=2, metavar="N",
                        help="Max reflect→search loops (default: 2)")
    parser.add_argument("--search-api", choices=["tavily", "exa"], default="tavily",
                        help="Search backend to use (default: tavily)")
    parser.add_argument("--report-format", choices=["standard", "bullet", "academic"],
                        default="standard", help="Report structure (default: standard)")
    parser.add_argument("--model", default="gpt-4o",
                        help="Claude model to use")
    parser.add_argument("--output", type=Path, metavar="FILE",
                        help="Write report to file instead of stdout")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    from langchain_core.messages import HumanMessage

    from src.agent import graph
    from src.agent.state import ResearchConfig

    query = args.query or sys.stdin.read().strip()
    if not query:
        print("Error: provide a query as an argument or via stdin.", file=sys.stderr)
        sys.exit(1)

    cfg = ResearchConfig(
        num_searches=args.num_searches,
        max_iterations=args.max_iterations,
        search_api=args.search_api,
        report_structure=args.report_format,
        model=args.model,
    )

    print(f"Researching: {query!r}", file=sys.stderr)
    print(f"Config: {cfg.num_searches} searches/iter, {cfg.max_iterations} max iterations, "
          f"{cfg.search_api}, {cfg.report_structure} format", file=sys.stderr)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {"research_config": cfg}},
    )

    report = result["report"]

    if args.output:
        args.output.write_text(report, encoding="utf-8")
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(report)


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
