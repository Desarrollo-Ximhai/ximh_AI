import os  # noqa: I001
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.chatAI.nodes.router.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State


load_dotenv()
llm = ChatOpenAI(
    openai_api_base="https://proxy-qrwr.onrender.com",      
    openai_api_key=os.getenv("PROXY_KEY"),   
    model="mercury-ximhai-chat",                               
    #model="gemini-lite",                               
    temperature=0,
    model_kwargs={
            "extra_body": {
                "metadata": {
                    "trace_name": "Router", 
                    "run_name": "Router"    
                }
            }
        }
)

class RouteDecision(BaseModel):
    """Destination selected for the user's message."""

    destination: Literal["rag", "chit_chat", "meeting_extractor"] = Field(
        description="The next node that should handle the user's message"
    )


MAX_MESSAGES = 10


def router(state: State) -> str:
    """Choose whether the message needs retrieval or casual conversation."""

    recent_messages = trim_messages(
        state["messages"],
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
        
    )
    router_llm = llm.with_structured_output(RouteDecision)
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
    return decision.destination

