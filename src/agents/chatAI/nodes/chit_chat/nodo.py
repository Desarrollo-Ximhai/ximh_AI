import os

from dotenv import load_dotenv
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI

from agents.chatAI.nodes.chit_chat.prompt import SYSTEM_PROMPT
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
                    "trace_name": "Chit-Chat",
                    "run_name": "Chit-Chat"
                }
            }
        }
)
MAX_MESSAGES = 10


def chit_chat(state: State):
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
    response = llm.invoke(
        [("system", SYSTEM_PROMPT), *recent_messages]
    )
    new_state["messages"] = [response]
    print('Respuesta que se va a streamear al usuario final')
    print(response.content)
    return new_state


