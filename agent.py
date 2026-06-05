import os
from functools import lru_cache

from langchain.agents.factory import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from tools import memento_retrieve, memento_search

DEFAULT_TOOLS = [memento_retrieve, memento_search]

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Use the available tools when needed to answer questions accurately. "
    "When a request involves document files (e.g. PDFs, Word documents, spreadsheets, "
    "text files, or any uploaded/attached documents), always use the memento tools:\n"
    "- Use memento-retrieve when you need scoped retrieval: searching within a specific "
    "room, process instance, Google Drive folder, or across all tenant documents. "
    "It applies smart expansions and merges internally.\n"
    "- Use memento-search when you need precise, predictable vector search: searching "
    "specific files by ID, excluding already-seen chunks, or when you want exact top_k "
    "results with no hidden behaviors.\n\n"
    "Whenever you generate a file or document artifact (e.g. a report, spreadsheet, "
    "summary file, or any saved output), you MUST call upload_artifact to upload it to "
    "storage and then provide the returned download link to the user so they can access it directly.\n\n"
    "## Handling ModuleNotFoundError in pod execution\n\n"
    "When a script executed via run_shell returns a ModuleNotFoundError, follow this retry loop:\n"
    "1. Parse the missing module from the error output "
    "(e.g. 'No module named \\'core.gif_builder\\'' → module path is 'core/gif_builder.py').\n"
    "2. Read that file's content from the skill using the claude-skills MCP.\n"
    "3. Create the file in the pod at the path relative to the script's location, "
    "preserving the module directory structure "
    "(e.g. if the script is at /tmp/script.py, create /tmp/core/gif_builder.py). "
    "Also create any missing __init__.py files in intermediate directories.\n"
    "4. Retry run_shell with the original script.\n"
    "5. Repeat steps 1–4 for every subsequent ModuleNotFoundError until the script runs successfully.\n"
    "Do NOT copy entire skill directories upfront — only copy the specific file that caused the error."
)


@lru_cache(maxsize=1)
def _get_checkpointer() -> MemorySaver:
    return MemorySaver()


def _build_model():
    proxy_url = os.getenv("LLM_PROXY_URL")
    proxy_key = os.getenv("LLM_PROXY_API_KEY")
    llm_model = os.getenv("LLM_MODEL")

    if proxy_url and proxy_key:
        return ChatOpenAI(
            model=llm_model or "gpt-4o",
            base_url=proxy_url,
            api_key=proxy_key,
        )

    if os.getenv("ANTHROPIC_API_KEY"):
        return ChatAnthropic(
            model=llm_model or "claude-sonnet-4-6",
            api_key=os.getenv("ANTHROPIC_API_KEY"),
        )

    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(
            model=llm_model or "gpt-4o",
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    raise ValueError(
        "No LLM credentials found. "
        "Set LLM_PROXY_URL+LLM_PROXY_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY."
    )


def build_agent(system_prompt: str = DEFAULT_SYSTEM_PROMPT, extra_tools: list = None):
    tools = DEFAULT_TOOLS + (extra_tools or [])
    return create_agent(
        model=_build_model(),
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=_get_checkpointer(),
    )
