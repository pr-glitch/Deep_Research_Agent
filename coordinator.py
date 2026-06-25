

import json
import os
import sys

from smolagents import OpenAIServerModel, ToolCallingAgent, MCPClient, tool

from llm_client import (
    COORDINATOR_MODEL,
    SUBAGENT_MODEL,
    openai_server_model,
)
from planner import generate_research_plan
from prompts import COORDINATOR_PROMPT_TEMPLATE, SUBAGENT_PROMPT_TEMPLATE
from task_splitter import split_into_subtasks

# Ensure unicode prints on Windows consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _firecrawl_api_key() -> str:
    key = os.environ.get("FIRECRAWL_API_KEY") or os.environ.get("FireCrawl_API_KEY", "")
    if not key:
        print("ERROR: Set FIRECRAWL_API_KEY (or FireCrawl_API_KEY) in your .env file.",
              file=sys.stderr)
        sys.exit(1)
    return key


def run_deep_research(user_query: str) -> str:
    """Run the full multi-agent deep-research pipeline and return a markdown report."""
    # Step 1: draft the research plan (Ollama)
    research_plan = generate_research_plan(user_query)

    # Step 2: split the plan into focused subtasks (Ollama)
    subtasks = split_into_subtasks(research_plan)

    # Models for coordinator and sub-agents (Ollama Cloud, tool-capable)
    subagent_model = openai_server_model(SUBAGENT_MODEL)
    coordinator_model = openai_server_model(COORDINATOR_MODEL)

    firecrawl_key = _firecrawl_api_key()
    mcp_url = f"https://mcp.firecrawl.dev/{firecrawl_key}/v2/mcp"

    # The sub-agents share the Firecrawl MCP tools (search & scrape) via this
    # context manager. Inside, we define the initialize_subagent tool that the
    # coordinator calls once per subtask.
    with MCPClient(
        {"url": mcp_url, "transport": "streamable-http"},
        structured_output=True,
    ) as mcp_tools:

        @tool
        def initialize_subagent(
            subtask_id: str,
            subtask_title: str,
            subtask_description: str,
        ) -> str:
            """Spawn a specialized research sub-agent for a single subtask.

            The sub-agent searches and scrapes the web via Firecrawl tools and
            returns a markdown report for its subtask.

            Args:
                subtask_id: Short unique identifier of the subtask.
                subtask_title: Short descriptive title of the subtask.
                subtask_description: Detailed instructions describing what the
                    sub-agent must research.
            """
            subagent = ToolCallingAgent(
                tools=mcp_tools,  # Firecrawl search/scrape
                model=subagent_model,
                add_base_tools=False,
                name=f"subagent_{subtask_id}",
            )

            subagent_prompt = SUBAGENT_PROMPT_TEMPLATE.format(
                user_query=user_query,
                research_plan=research_plan,
                subtask_id=subtask_id,
                subtask_title=subtask_title,
                subtask_description=subtask_description,
            )
            print(f"\n>>> Spawning sub-agent for [{subtask_id}] {subtask_title}")
            return subagent.run(subagent_prompt)

        coordinator = ToolCallingAgent(
            tools=[initialize_subagent],
            model=coordinator_model,
            add_base_tools=False,
            name="coordinator_agent",
        )

        coordinator_prompt = COORDINATOR_PROMPT_TEMPLATE.format(
            user_query=user_query,
            research_plan=research_plan,
            subtasks_json=json.dumps(subtasks, indent=2, ensure_ascii=False),
        )

        print("\n=== Coordinator is orchestrating sub-agents ===")
        final_report = coordinator.run(coordinator_prompt)
        print("\n=== Coordinator finished ===")
        return final_report