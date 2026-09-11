import os

from dotenv import load_dotenv
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI

from agents.chatAI.nodes.synthesizer.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State


load_dotenv()
llm = ChatOpenAI(
    openai_api_base="https://proxy-qrwr.onrender.com",      
    openai_api_key=os.getenv("PROXY_KEY"),   
    model="mercury-ximhai-chat",                               
    temperature=0,
    model_kwargs={
            "extra_body": {
                "metadata": {
                    "trace_name": "Synthesizer", 
                    "run_name": "Synthesizer"    
                }
            }
        }
)
MAX_MESSAGES = 20


def synthesizer(state: State):
    """Generate the final response from the conversation and branch result."""

    new_state = {}
    rag_context = "\n".join(state.get("rag", None) or [])
    meeting_context = "\n".join(state.get("meeting", None) or [])
    system_message = SYSTEM_PROMPT.invoke(
        {
            "rag": rag_context,
            "meeting": meeting_context,
            "nombre": state.get("nombre"),
            "interes": state.get("interes", 0),
            "meeting_requested": state.get("meeting_requested", False),
        }
    ).text
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
    )

    response = llm.invoke(
        [
            ("system", system_message),
            *recent_messages,
        ]
    )
    new_state["messages"] = [response]
    new_state["final_response"] = response.content
    new_state["evaluation_attempts"] = 0
    print('Respuesta que se va a streamear al usuario final')
    print(response.content)
    return new_state



