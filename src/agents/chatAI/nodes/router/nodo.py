import os  # noqa: I001
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.chatAI.nodes.router.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State
from pprint import pprint

load_dotenv()



class RouteDecision(BaseModel):
    """Destination selected for the user's message."""

    destination: Literal["rag", "chit_chat"] = Field(
        description="The next node that should handle the user's message"
    )




def router(state: State, config: RunnableConfig) -> dict:
    """Choose whether the message needs retrieval or casual conversation."""
    configurable = config.get("configurable", {})
    pprint(dict(state))
    model_name = configurable.get("model_name")
    max_tokens = configurable.get("max_tokens", 6000)
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=max_tokens,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
    )
    
    llm = ChatOpenAI(
    openai_api_base="https://proxy-qrwr.onrender.com",      
    openai_api_key=os.getenv("PROXY_KEY"),   
    model=model_name,                               
    temperature=0,
    extra_body={
            "metadata": {
                "trace_name": "Router",
                "run_name": "Router",
            }
    },
)

    router_llm = llm.with_structured_output(RouteDecision, include_raw=True)
    decision = router_llm.invoke(
        [
            SystemMessage(
                content=(
                    f"{SYSTEM_PROMPT.invoke({'meeting_requested': state.get('meeting_requested', False)}).text}\n\n"
                    "Devuelve únicamente una decisión de ruta válida."
                )
            ),
            *recent_messages,
        ]
    )
   

    
    

    usage = decision["raw"].usage_metadata or {}
    new_state = {
        "tokensEntrada": state.get("tokensEntrada", 0) + usage.get("input_tokens", 0),
        "tokensSalida": state.get("tokensSalida", 0) + usage.get("output_tokens", 0),
        "destination": decision["parsed"].destination,
    }
    # print('State after router decision:')
    # pprint(new_state)
    return new_state

