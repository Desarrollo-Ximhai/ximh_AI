import os

from langchain_core.messages import SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from agents.chatAI.nodes.titulo.prompt import SYSTEM_PROMPT
from agents.chatAI.node_config import (
    get_model_name,
    get_system_instruction,
    get_token_budget,
)
from agents.chatAI.state import State
from agents.chatAI.errors import capture_node_error
from functions.cost_aware_chat_openai import CostAwareChatOpenAI


async def _titulo(state: State, config: RunnableConfig) -> dict[str, str | int]:
    configurable = config.get("configurable", {})
    max_tokens, token_counter = get_token_budget(configurable, "titulo", 6000)
    model_name = get_model_name(configurable, "titulo")
    system_instruction = get_system_instruction(
        configurable,
        "titulo",
        SYSTEM_PROMPT,
    )
    recent_messages = trim_messages(
            state["messages"],
            max_tokens=max_tokens,
            strategy="last",
            token_counter=token_counter,
            include_system=True,
            start_on="human",
            end_on="human",
        )
    llm = CostAwareChatOpenAI(
            openai_api_base="https://proxy-qrwr.onrender.com",      
            openai_api_key=os.getenv("PROXY_KEY"),   
            model=model_name,                               
            temperature=0,
            streaming=False,
            stream_usage=True,
            include_response_headers=True,
            extra_body={
                "metadata": {
                    "trace_name": "Titulo",
                    "run_name": "Titulo",
                }
            },
        )
    response = await llm.ainvoke(
        [SystemMessage(content=system_instruction), *recent_messages]
    )

    if not isinstance(response.content, str):
        response.content = 'Titulo de chat'

    generated_title = " ".join(response.content.split())
    if not generated_title:
        generated_title = "Titulo de chat"

    usage = response.usage_metadata
    if usage is None or "input_tokens" not in usage or "output_tokens" not in usage:
        usage = {"input_tokens": 0, "output_tokens": 0}

    costo_titulo = response.response_metadata.get("litellm_cost_usd")
    print('costo_titulo')
    print(costo_titulo)
    return {
        "titulo": " ".join(generated_title.split()[:20]),
        "tokensTituloEntrada": usage["input_tokens"],
        "tokensTituloSalida": usage["output_tokens"],
        "costoUSD": costo_titulo,
    }


async def titulo(state: State, config: RunnableConfig) -> dict[str, str | int]:
    try:
        return await _titulo(state, config)
    except Exception as error:
        return capture_node_error("titulo", error)
