import os

# LLMs run on Ollama Cloud (OpenAI-compatible API).
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "https://ollama.com")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "glm-4.7")

# Firecrawl is used for web search/scrape (not an LLM).
FireCrawl_API_KEY = os.getenv("FireCrawl_API_KEY", "")