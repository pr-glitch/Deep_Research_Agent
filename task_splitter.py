
import json
import re
import sys
import time

from openai import OpenAI
from pydantic import BaseModel, Field

from llm_client import OLLAMA_API_KEY, OLLAMA_BASE_URL, SPLITTER_MODEL
from prompts import TASK_SPLITTER_SYSTEM_INSTRUCTIONS

MAX_RETRIES = 3

# Ensure unicode prints on Windows consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class Subtask(BaseModel):
    id: str = Field(..., description="Short unique identifier for the subtask.")
    title: str = Field(..., description="Short descriptive title.")
    description: str = Field(..., description="Detailed instructions for the sub-agent.")


class SubtaskList(BaseModel):
    subtasks: list[Subtask] = Field(..., description="List of non-overlapping subtasks.")


def _extract_subtasks(raw: str) -> list[dict]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\[.*\]|\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        obj = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if obj:
            text = obj.group(1)

    data = json.loads(text)

    if isinstance(data, dict):
        items = data.get("subtasks", data.get("tasks", []))
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"Unexpected JSON shape: {type(data)}")

    normalized: list[dict] = []
    for idx, item in enumerate(items):
        if isinstance(item, str):
            slug = re.sub(r"[^a-z0-9]+", "_", item.lower()).strip("_")[:40] or f"task_{idx}"
            normalized.append({"id": slug, "title": item, "description": item})
        elif isinstance(item, dict):
            sid = str(item.get("id") or item.get("name") or f"task_{idx}")
            normalized.append({
                "id": sid,
                "title": str(item.get("title") or sid),
                "description": str(item.get("description") or item.get("title") or sid),
            })
        else:
            raise ValueError(f"Unexpected subtask item shape: {type(item)}")
    return normalized


def split_into_subtasks(research_plan: str) -> list[dict]:
    client = OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key=OLLAMA_API_KEY)

    messages = [
        {"role": "system", "content": TASK_SPLITTER_SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": research_plan},
    ]

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=SPLITTER_MODEL,
                messages=messages,
            )
            return _finalize(completion.choices[0].message.content)
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"  (split attempt {attempt + 1} failed: {e})")
            time.sleep(2 ** attempt)

    raise RuntimeError(f"Failed to split subtasks: {last_err}")


def _finalize(raw: str) -> list[dict]:
    subtasks = _extract_subtasks(raw)
    # Validate against the pydantic schema for safety.
    SubtaskList(subtasks=[Subtask(**s) for s in subtasks])
    print(f"=== Split plan into {len(subtasks)} subtasks ===")
    for s in subtasks:
        print(f"  - [{s['id']}] {s['title']}")
    print()
    return subtasks


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    plan = sys.stdin.read()
    print(json.dumps(split_into_subtasks(plan), indent=2, ensure_ascii=False))