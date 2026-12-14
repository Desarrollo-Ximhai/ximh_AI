import os

from dotenv import load_dotenv
from langchain_core.messages.utils import trim_messages
from langchain_core.runnables import RunnableConfig

from agents.chatAI.nodes.chit_chat.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State
from agents.chatAI.errors import capture_node_error
from agents.chatAI.node_config import (
    get_model_name,
    get_system_instruction,
    get_token_budget,
)
from functions.cost_aware_chat_openai import CostAwareChatOpenAI

load_dotenv()




def _chit_chat(state: State, config: RunnableConfig):
    configurable = config.get("configurable", {})
    model_name = get_model_name(configurable, "chit_chat")
    max_tokens, token_counter = get_token_budget(configurable, "chit_chat", 1024)
    system_instruction = get_system_instruction(
        configurable,
        "chit_chat",
        SYSTEM_PROMPT,
    )
    """Handle casual conversation with the user."""
    new_state = {}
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
        streaming=configurable.get("streaming", False),
        stream_usage=True,
        include_response_headers=True,
        extra_body={
                "metadata": {
                    "trace_name": "Chit-Chat",
                    "run_name": "Chit-Chat",
                }
        },
    )

    response = llm.invoke(
        [("system", system_instruction), *recent_messages]
    )
    usage = response.usage_metadata or {}
    costo_chit_chat = response.response_metadata.get("litellm_cost_usd")
    if costo_chit_chat is None:
        costo_chit_chat = 0.0
    print('costo_chit_chat:', costo_chit_chat)
    new_state = {
        "messages": [response],
        "tokensEntrada": state.get("tokensEntrada", 0) + usage.get("input_tokens", 0),
        "tokensSalida": state.get("tokensSalida", 0) + usage.get("output_tokens", 0),
        "costoUSD": costo_chit_chat,
    }

    return new_state


def chit_chat(state: State, config: RunnableConfig):
    try:
        return _chit_chat(state, config)
    except Exception as error:
        return capture_node_error("chit_chat", error)


