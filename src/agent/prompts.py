DEFAULT_SYSTEM_PROMPT = """You are an expert research analyst. Your goal is to produce accurate, \
well-structured, and citation-grounded reports based on web search results. \
Always cite your sources inline using [n] notation and include a Sources section at the end."""

GENERATE_QUERIES_PROMPT = """\
You are a research assistant planning a web search strategy.

Original query: {query}

Generate exactly {num_searches} diverse, specific search queries that together will provide \
comprehensive coverage of the topic. Each query should target a different angle or aspect.

Avoid redundant queries — each should retrieve meaningfully different information."""

REFLECT_PROMPT = """\
You are evaluating the completeness of research gathered so far.

Original query: {query}

Search results gathered so far:
{search_results_summary}

Assess whether the results adequately answer the original query. Identify specific knowledge gaps \
(missing subtopics, unanswered questions, insufficient depth in key areas).

If gaps exist, provide targeted follow-up search queries to fill them.
If the research is sufficiently comprehensive, indicate that no further searches are needed."""

WRITE_REPORT_PROMPT = """\
Synthesize the following search results into a structured research report answering this query:

Query: {query}

Use [n] inline citations (e.g. "Solar capacity has grown rapidly [1][3].") and populate \
the Sources section with matching numbered entries.

Report format:
{report_structure}

References (use these as your sources):
{numbered_references}"""

REPORT_STRUCTURES: dict[str, str] = {
    "standard": """\
# [Topic Title]

## Executive Summary
2-3 sentence TL;DR of key findings.

## Key Findings
### [Theme 1]
### [Theme 2]
(add more themes as needed)

## Analysis
Synthesis, trends, implications, and cross-source reasoning.

## Sources
- [1] Title — https://url
- [2] Title — https://url""",

    "bullet": """\
# [Topic Title]

## Summary
- Key point 1
- Key point 2
- Key point 3

## Details
### [Theme 1]
- ...

### [Theme 2]
- ...

## Sources
- [1] Title — https://url
- [2] Title — https://url""",

    "academic": """\
# [Topic Title]

## Abstract
Concise summary of the research question, methodology, and findings.

## Introduction
Background and motivation.

## Findings
### [Section 1]
### [Section 2]

## Discussion
Implications, limitations, and areas for further research.

## References
- [1] Title — https://url
- [2] Title — https://url""",
}
