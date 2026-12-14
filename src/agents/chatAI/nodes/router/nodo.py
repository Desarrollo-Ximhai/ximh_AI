import os  # noqa: I001
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from agents.chatAI.nodes.router.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State
from agents.chatAI.errors import capture_node_error
from agents.chatAI.node_config import (
    get_model_name,
    get_system_instruction,
    get_token_budget,
)
from pprint import pprint

from functions.cost_aware_chat_openai import CostAwareChatOpenAI

load_dotenv()



class RouteDecision(BaseModel):
    """Destination selected for the user's message."""

    destination: Literal["rag", "chit_chat"] = Field(
        description="The next node that should handle the user's message"
    )

def _router(state: State, config: RunnableConfig) -> dict:
    """Choose whether the message needs retrieval or casual conversation."""
    configurable = config.get("configurable", {})
    model_name = get_model_name(configurable, "router")
    max_tokens, token_counter = get_token_budget(configurable, "router", 6000)
    system_instruction = get_system_instruction(
        configurable,
        "router",
        '',
    )
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=max_tokens,
        strategy="last",
        token_counter=token_counter,
        include_system=True,
        start_on="human",
    )
    
    llm = CostAwareChatOpenAI(
        openai_api_base="https://proxy-qrwr.onrender.com",      
        openai_api_key=os.getenv("PROXY_KEY"),   
        model=model_name,                               
        temperature=0,
        streaming=False,
        include_response_headers=True,
        extra_body={
            "metadata": {
                "trace_name": "Router",
                "run_name": "Router",
            }
        },
    )

    router_llm = llm.with_structured_output(
        RouteDecision,
        method="function_calling",
        include_raw=True,
    )
    decision = router_llm.invoke(
        [
            SystemMessage(content=system_instruction),
            *recent_messages,
        ]
    )

    parsed_decision = decision.get("parsed")
    if parsed_decision is None:
        parsing_error = decision.get("parsing_error")
        raise RuntimeError(
            "El router no pudo interpretar la respuesta estructurada. "
            f"Error de parsing: {parsing_error!r}"
        )

    usage = decision["raw"].usage_metadata or {}
    costo_router = decision["raw"].response_metadata.get("litellm_cost_usd")
    print('costo_router:', costo_router)

    new_state = {
        "tokensEntrada": state.get("tokensEntrada", 0) + usage.get("input_tokens", 0),
        "tokensSalida": state.get("tokensSalida", 0) + usage.get("output_tokens", 0),
        "destination": parsed_decision.destination,
        "costoUSD": costo_router,
    }
    # print('State after router decision:')
    # pprint(new_state)
    return new_state


def router(state: State, config: RunnableConfig) -> dict:
    try:
        return _router(state, config)
    except Exception as error:
        return capture_node_error("router", error)

