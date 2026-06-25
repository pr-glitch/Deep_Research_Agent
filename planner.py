import sys

from openai import OpenAI

from llm_client import OLLAMA_API_KEY, OLLAMA_BASE_URL, PLANNER_MODEL
from prompts import PLANNER_SYSTEM_INSTRUCTIONS

# Ensure unicode (subscripts, etc.) prints on Windows consoles.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def generate_research_plan(user_query: str) -> str:
    """Call the planner LLM and return the full research plan as text.

    Tokens are streamed to stdout so you can watch the planner think, then the
    concatenated plan is returned. If streaming yields no content (e.g. a
    reasoning model emits everything in a separate field), it falls back to a
    single non-streaming request.
    """
    client = OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key=OLLAMA_API_KEY)

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": user_query},
    ]

    print("\n=== Drafting research plan ===")
    chunks: list[str] = []
    try:
        stream = client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                print(piece, end="", flush=True)
                chunks.append(piece)
    except Exception as e:  # noqa: BLE001
        print(f"\n(streaming planner failed: {e})")

    plan = "".join(chunks)
    if not plan.strip():
        print("(no streamed content; falling back to non-streaming request)")
        completion = client.chat.completions.create(model=PLANNER_MODEL, messages=messages)
        plan = completion.choices[0].message.content or ""
        print(plan)

    print("\n=== Research plan complete ===\n")
    return plan


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    query = input("Enter your research query: ")
    print(generate_research_plan(query))