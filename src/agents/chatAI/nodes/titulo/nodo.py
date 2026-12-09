import os

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from agents.chatAI.nodes.titulo.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State


async def titulo(state: State, config: RunnableConfig) -> dict[str, str | int]:
    configurable = config.get("configurable", {})
    llm = ChatOpenAI(
        openai_api_base="https://proxy-qrwr.onrender.com",
        openai_api_key=os.getenv("PROXY_KEY"),
        model=configurable.get("model_name"),
        temperature=0,
        streaming=False,
        stream_usage=True,
    )
    response = await llm.ainvoke(
        [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    )

    if not isinstance(response.content, str):
        raise TypeError("El modelo devolvió un título con formato no textual.")

    generated_title = " ".join(response.content.split())
    if not generated_title:
        raise ValueError("El modelo devolvió un título vacío.")

    usage = response.usage_metadata
    if usage is None or "input_tokens" not in usage or "output_tokens" not in usage:
        raise RuntimeError("El modelo no devolvió el uso de tokens del título.")

    return {
        "titulo": " ".join(generated_title.split()[:20]),
        "tokensTituloEntrada": usage["input_tokens"],
        "tokensTituloSalida": usage["output_tokens"],
    }
