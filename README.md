# Deep Research Agent

A LangGraph-based research agent that accepts a user query and returns a structured, citation-grounded report synthesized from web search results.

## How It Works

The agent runs an iterative research loop:

1. **Generate queries** — given the user's question, produces N diverse search queries
2. **Execute searches** — fans out all queries in parallel via Tavily (or Exa)
3. **Reflect** — evaluates coverage gaps and either generates follow-up queries or signals completion
4. **Write report** — synthesizes all gathered results into a structured markdown report with inline citations

```
User Query
    │
    ▼
generate_queries → execute_searches → reflect ──done──► write_report → END
                          ▲               │
                          └───continue────┘
                           (gaps found AND
                           iter < max_iterations)
```

![LangSmith trace of a live agent run](langchain_run_example.png)

## Setup

### Prerequisites

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [Tavily API key](https://tavily.com/) (or [Exa](https://exa.ai/) if using `--search-api exa`)

### Install

```bash
git clone <repo-url>
cd deep-research-agent

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### Configure

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```
OPENAI_API_KEY=sk-proj-...
TAVILY_API_KEY=tvly-...
```

## Running

```bash
python main.py "What are the latest advances in nuclear fusion energy?"
```

Save the report to a file:

```bash
python main.py "What are the latest advances in nuclear fusion energy?" --output report.md
```

Pipe a query from stdin:

```bash
echo "What are the latest advances in nuclear fusion energy?" | python main.py
```

### Options

```
positional arguments:
  query                 Research query (reads from stdin if omitted)

options:
  --num-searches N      Search queries to generate per iteration (default: 3)
  --max-iterations N    Max reflect→search loops (default: 2)
  --search-api          tavily or exa (default: tavily)
  --report-format       standard, bullet, or academic (default: standard)
  --model               OpenAI model to use (default: gpt-4o)
  --output FILE         Write report to file instead of stdout
```

### Examples

```bash
# More thorough research with 5 queries per iteration and 3 loops
python main.py "History of the Roman Empire" --num-searches 5 --max-iterations 3

# Bullet-point format using Exa search
python main.py "Best practices for Kubernetes security" --search-api exa --report-format bullet

# Academic format saved to file
python main.py "CRISPR gene editing mechanisms" --report-format academic --output crispr.md
```

## Running Tests

```bash
pytest tests/ -v
```

Tests cover all node logic, routing, deduplication, and a full integration test with mocked external calls — no API keys required.

## Report Structure

The default (`standard`) report format:

```markdown
# [Topic Title]

## Executive Summary
2–3 sentence TL;DR of key findings.

## Key Findings
### [Theme 1]
### [Theme 2]

## Analysis
Synthesis, trends, implications, and cross-source reasoning.

## Sources
- [1] Title — https://url
- [2] Title — https://url
```

Alternative formats (`bullet`, `academic`) are available via `--report-format`.
