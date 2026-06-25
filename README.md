# Multi-Agent Deep Research Agent

A production-style, multi-agent research system that autonomously plans, decomposes, and executes open-ended research queries — orchestrating a fleet of tool-calling sub-agents that search and scrape the live web, then synthesizing everything into a single cited markdown report. Built with **smolagents**, **Firecrawl (MCP)**, and **Ollama Cloud**.


## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [How It Works](#how-it-works)
- [Setup](#setup)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Design Decisions](#design-decisions)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

Instead of a single LLM answering a question from memory, this system treats research as a **pipeline of cooperating agents**, each with a narrow responsibility:

1. **Planner** — turns a one-line query into a detailed research plan.
2. **Task Splitter** — decomposes that plan into 3–8 independent, non-overlapping subtasks (JSON).
3. **Coordinator Agent** — spawns one sub-agent per subtask and merges their reports.
4. **Sub-Agents** — each searches and scrapes the web through Firecrawl's MCP toolkit, then returns a structured markdown report.
5. **Synthesis** — the coordinator stitches every mini-report into a single, deeply cited document.

Key characteristics:
- **Multi-agent orchestration** with `smolagents` `ToolCallingAgent`s and a custom `initialize_subagent` tool.
- **MCP tool reuse** — Firecrawl's search/scrape tools are imported via the Model Context Protocol instead of being hand-rolled.
- **Cloud LLMs via Ollama** — every LLM call routes through Ollama Cloud's OpenAI-compatible API. No vendor lock-in, swappable models.
- **Streaming planner** — watch the planner reason token-by-token.
- **Robust parsing** — resilient JSON extraction with retries, since cloud models don't always honor `json_schema` strictly.
- **Pluggable models** — planner, splitter, sub-agents, and coordinator are independently configurable through environment variables.


## Architecture

```
                        ┌──────────────────────────────────────────┐
                        │              User Query (CLI)            │
                        └────────────────────┬─────────────────────┘
                                             │
                                             ▼
                          ┌──────────────────────────────────────┐
                          │   Planner  (planner.py)              │
                          │   Ollama Cloud LLM — streams a plan  │
                          └────────────────────┬─────────────────┘
                                               │ research_plan
                                               ▼
                          ┌──────────────────────────────────────┐
                          │   Task Splitter  (task_splitter.py)   │
                          │   Plan → 3-8 subtasks (JSON)          │
                          └────────────────────┬─────────────────┘
                                               │ subtasks[]
                                               ▼
        ┌──────────────────────────────────────────────────────────────┐
        │              Coordinator Agent  (coordinator.py)              │
        │   Tool: initialize_subagent(id, title, description)           │
        └────────────────────┬──────────────────────────────────────────┘
                             │ calls one sub-agent per subtask
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
        ┌───────────┐  ┌───────────┐  ┌───────────┐
        │ Sub-Agent │  │ Sub-Agent │  │ Sub-Agent │   …N
        │  (smol-   │  │  (smol-   │  │  (smol-   │
        │  agents)  │  │  agents)  │  │  agents)  │
        └─────┬─────┘  └─────┬─────┘  └─────┬─────┘
              │               │               │
              ▼               ▼               ▼
        ┌─────────────────────────────────────────┐
        │   Firecrawl MCP Tools (search + scrape)  │
        │   https://mcp.firecrawl.dev/…/v2/mcp     │
        └────────────────────┬────────────────────┘
                             │ markdown reports
                             ▼
        ┌──────────────────────────────────────────────────────┐
        │   Coordinator synthesizes all reports into ONE       │
        │   coherent, cited markdown document                  │
        └────────────────────┬─────────────────────────────────┘
                             │
                             ▼
                ┌────────────────────────┐
                │  research_result.md     │
                └────────────────────────┘
```

### Data flow

| Stage | Module | Responsibility |
|-------|--------|----------------|
| 1. Plan | `planner.py` | Converts a user query into detailed research instructions |
| 2. Decompose | `task_splitter.py` | Splits the plan into independent, non-overlapping subtasks |
| 3. Orchestrate | `coordinator.py` | Spawns one sub-agent per subtask, then synthesizes |
| 4. Research | `coordinator.py` (sub-agents) | Searches & scrapes the web via Firecrawl MCP |
| 5. Synthesize | `coordinator.py` | Merges all reports into a single cited document |

---

## How It Works

### 1. Drafting the research plan
The planner LLM receives the user query along with a strict system prompt instructing it to **produce instructions, not answers** — maximizing specificity, preserving the user's language, preferring primary sources, and requesting a structured output format.

### 2. Splitting into subtasks
A second LLM call breaks the plan into 3–8 focused subtasks grouped by dimensions (time, region, actor, theme). Each subtask carries an `id`, `title`, and a detailed `description`. Because cloud models don't reliably enforce `json_schema`, the splitter uses **lenient JSON extraction** (handling fenced blocks, bare arrays, and string items) with retries, then validates against a Pydantic schema.

### 3. Coordinator + sub-agents sharing Firecrawl tools
The coordinator's only tool is `initialize_subagent(subtask_id, subtask_title, subtask_description)`. Inside, a fresh `ToolCallingAgent` is created with access to **Firecrawl's MCP tools** (live web search + page scraping). Each sub-agent is prompted with the global query, the full plan, and its specific subtask, and returns a markdown report with a fixed structure (Summary → Detailed Analysis → Key Points → Sources).

### 4. Synthesis
After all sub-agents report back, the coordinator integrates every finding into a single, coherent report — eliminating redundancy, adding structure, and merging/deduplicating the bibliography — and returns polished markdown.

---

## Setup

**Prerequisites:** Python ≥ 3.14, an [Ollama Cloud](https://ollama.com) API key, and a [Firecrawl](https://firecrawl.dev) API key.

Install dependencies:

```bash
# Using uv (recommended)
uv sync
.venv\Scripts\activate          # Windows
# source .venv/bin/activate    # Linux / macOS

# Using pip
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate    # Linux / macOS
pip install -e .
```

Configure credentials in a `.env` file at the repository root:

```env
# LLMs (Ollama Cloud — OpenAI-compatible)
OLLAMA_API_KEY=your_ollama_cloud_api_key
OLLAMA_BASE_URL=https://ollama.com

# Web search/scrape (Firecrawl MCP)
FIRECRAWL_API_KEY=your_firecrawl_api_key
```

---

## Usage

### Run the full pipeline

```bash
uv run main.py
# Enter your research query: What are the latest developments in solid-state battery technology in 2024?
```

The pipeline streams the planner's reasoning, logs each spawned sub-agent, and writes the final cited report to `research_result.md`.

### Run individual stages

```python
from dotenv import load_dotenv
load_dotenv()

from planner import generate_research_plan
from task_splitter import split_into_subtasks
from coordinator import run_deep_research

# Stage 1 — draft a plan
plan = generate_research_plan("Causes of urban air pollution in megacities")

# Stage 2 — split into subtasks
subtasks = split_into_subtasks(plan)

# Full pipeline — plan → split → coordinate → synthesize
report = run_deep_research("Causes of urban air pollution in megacities")
```

### Public API

| Function | Module | Purpose |
|----------|--------|---------|
| `generate_research_plan(query)` | `planner.py` | Stream and return a research plan |
| `split_into_subtasks(plan)` | `task_splitter.py` | Return a validated list of subtask dicts |
| `run_deep_research(query)` | `coordinator.py` | Full pipeline → markdown report string |

---

## Configuration

All knobs are environment-driven. Sensible defaults are provided.

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_API_KEY` | — | **Required.** Ollama Cloud API key |
| `OLLAMA_BASE_URL` | `https://ollama.com` | Ollama Cloud endpoint |
| `OLLAMA_MODEL` | `glm-4.7` | Default model for planner & splitter |
| `PLANNER_MODEL` | `=` `OLLAMA_MODEL` | Override for the planner LLM |
| `SPLITTER_MODEL` | `=` `OLLAMA_MODEL` | Override for the task splitter LLM |
| `SUBAGENT_MODEL` | `glm-4.7` | Sub-agent model (**must support tools**) |
| `COORDINATOR_MODEL` | `deepseek-v4-pro:cloud` | Coordinator model (**must support tools**) |
| `FIRECRAWL_API_KEY` | — | **Required.** Firecrawl API key |

> ⚠️ The sub-agent and coordinator models **must support tool/function calling**. Verified working on Ollama Cloud: `glm-4.7` and `deepseek-v4-pro:cloud`.

### Switching models

```env
# All routine LLMs on the cost-effective GLM model
OLLAMA_MODEL=glm-4.7        # planner + splitter
SUBAGENT_MODEL=glm-4.7      # sub-agents

# Stronger synthesis at the top
COORDINATOR_MODEL=deepseek-v4-pro:cloud
```

---

## Project Structure

```text
.
├── main.py              # Tiny CLI entrypoint
├── prompts.py           # System instructions & prompt templates
├── llm_client.py        # Ollama Cloud client + model resolution
├── planner.py           # Step 1: draft the research plan
├── task_splitter.py     # Step 2: split plan into subtasks (JSON)
├── coordinator.py       # Step 3: coordinator + Firecrawl sub-agents
├── config.py            # Environment config reference
├── research_result.md   # Latest generated report (output artifact)
├── pyproject.toml       # Dependency specification (PEP 621)
├── uv.lock             # Locked dependency versions
├── .env                 # API credentials (excluded from VCS)
├── .gitignore
└── README.md
```



## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Ollama Cloud for all LLMs** | OpenAI-compatible API, no vendor lock-in, swappable models; avoids paid HF credit limits. |
| **Firecrawl via MCP** | Reuse production-grade search/scrape tools instead of hand-rolling brittle scrapers. |
| **Pydantic schema + lenient parsing** | Get validation guarantees, but survive models that ignore `json_schema`. |
| **Separate planner & splitter stages** | Each stage has a narrow job and its own prompt; both are independently overridable via `PLANNER_MODEL` / `SPLITTER_MODEL`. |
| **`flatten_messages_as_text=True`** | Maximizes compatibility with Ollama-hosted models that prefer flat chat history. |
| **Single `initialize_subagent` tool** | Keeps the coordinator's action space tiny and its behavior predictable. |

---

## Roadmap

- [ ] Human-in-the-loop plan approval before sub-agents run
- [ ] Parallel sub-agent execution for latency reduction
- [ ] Firecrawl result caching to cut redundant searches
- [ ] Retry/timeout logic and structured logging for sub-agent calls
- [ ] OpenTelemetry tracing for observability
- [ ] `managed_agents` lifecycle handling in smolagents
- [ ] Web UI wrapper around the CLI

---

## License

MIT — feel free to learn from, fork, and build on this.