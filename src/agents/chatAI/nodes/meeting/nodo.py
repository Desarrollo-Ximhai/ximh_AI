from datetime import datetime, timezone
import os  # noqa: I001

from dotenv import load_dotenv
from langchain.agents import create_agent 
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI

from agents.chatAI.state import State
from agents.chatAI.nodes.meeting.prompt import SYSTEM_PROMPT

from agents.chatAI.nodes.meeting.tool import ejecutarFuncion, obtener_funciones, verFunciones


load_dotenv()
llm = ChatOpenAI(
    openai_api_base="https://proxy-qrwr.onrender.com",      
    openai_api_key=os.getenv("PROXY_KEY"),   
    model="mercury-ximhai-chat",                               
    # model="gemini-lite",                               
    temperature=0,
    model_kwargs={
            "extra_body": {
                "metadata": {
                    "trace_name": "Meeting",
                    "run_name": "Meeting"
                }
            }
        }
)
MAX_MESSAGES = 20

def meeting(state: State):
    """Run the meeting agent and its tools."""
    messages = list(state["messages"])
    
    messages = trim_messages(
        messages,
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
    )
    nombre = state.get("nombre") or 'null'
    correo = state.get("correo") or 'null' 
    telefono = state.get("telefono") or 'null'
    fecha_actual = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    system_prompt = SYSTEM_PROMPT.invoke(
        {
            "nombre": nombre,
            "correo": correo,
            "telefono": telefono,
            "fecha_actual": fecha_actual,
            "funciones": obtener_funciones(),
            
        }
    ).text

    meeting_agent = create_agent(
        model=llm,
        tools=[verFunciones, ejecutarFuncion],
        system_prompt=system_prompt,
    )

    result = meeting_agent.invoke({"messages": messages})
    agent_response = result["messages"][-1]

    return {
        "messages": result["messages"],
        "meeting": [agent_response.content or ""],
}