import os
from pprint import pprint

from dotenv import load_dotenv
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig

from agents.chatAI.nodes.chit_chat.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State

load_dotenv()
MAX_MESSAGES = 10




def chit_chat(state: State, config: RunnableConfig):
    configurable = config.get("configurable", {})
    model_name = configurable.get("model_name")
    pprint(dict(state))
    """Handle casual conversation with the user."""
    new_state = {}
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
        end_on="human",
    )

    
    llm = ChatOpenAI(
        openai_api_base="https://proxy-qrwr.onrender.com",      
        openai_api_key=os.getenv("PROXY_KEY"),   
        model=model_name,                               
        temperature=0,
        streaming=configurable.get("streaming", False),
        stream_usage=True,
        extra_body={
                "metadata": {
                    "trace_name": "Chit-Chat",
                    "run_name": "Chit-Chat",
                }
        },
    )

    response = llm.invoke(
        [("system", SYSTEM_PROMPT), *recent_messages]
    )
    usage = response.usage_metadata or {}
    new_state = {
    "messages": [response],
    "tokensEntrada": state.get("tokensEntrada", 0) + usage.get("input_tokens", 0),
    "tokensSalida": state.get("tokensSalida", 0) + usage.get("output_tokens", 0),
    }
    # print('State after chit-chat response:')
    # pprint(new_state)
    return new_state


