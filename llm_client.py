import os

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "https://ollama.com")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "ollama") or "ollama"

DEFAULT_PLANNER_MODEL = "glm-4.7"
DEFAULT_SUBAGENT_MODEL = "glm-4.7"
DEFAULT_COORDINATOR_MODEL = "deepseek-v4-pro:cloud"

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", DEFAULT_PLANNER_MODEL)

PLANNER_MODEL = os.environ.get("PLANNER_MODEL", OLLAMA_MODEL)
SPLITTER_MODEL = os.environ.get("SPLITTER_MODEL", OLLAMA_MODEL)
SUBAGENT_MODEL = os.environ.get("SUBAGENT_MODEL", DEFAULT_SUBAGENT_MODEL)
COORDINATOR_MODEL = os.environ.get("COORDINATOR_MODEL", DEFAULT_COORDINATOR_MODEL)


def get_chat_client():
    """Return an OpenAI-compatible chat-completions client for Ollama Cloud."""
    from openai import OpenAI
    return OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key=OLLAMA_API_KEY)


def openai_server_model(model_id: str):
    """Return a smolagents OpenAIServerModel pointed at Ollama Cloud."""
    from smolagents import OpenAIServerModel
    return OpenAIServerModel(
        model_id=model_id,
        api_base=f"{OLLAMA_BASE_URL}/v1",
        api_key=OLLAMA_API_KEY,
        flatten_messages_as_text=True,
    )