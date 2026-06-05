import asyncio
import os

import uvicorn
from dotenv import load_dotenv
from processgpt_agent_sdk import ProcessGPTAgentServer
from starlette.applications import Starlette

from executor import LangchainReactExecutor
from tools import load_mcp_tools

load_dotenv()

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"

async def main():
    extra_tools = await load_mcp_tools("mcp.json")
    executor = await LangchainReactExecutor.create(extra_tools=extra_tools)

    server = ProcessGPTAgentServer(
        agent_executor=executor,
        agent_type="langchain-react",
    )

    app = Starlette()
    server.mount_chat_sse(app, path="/chat/stream")

    uvicorn_config = uvicorn.Config(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8008")),
    )

    await asyncio.gather(
        server.run(),
        uvicorn.Server(uvicorn_config).serve(),
    )


if __name__ == "__main__":
    asyncio.run(main())
