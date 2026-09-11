import os  # noqa: I001

from dotenv import load_dotenv
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.chatAI.state import State
from agents.chatAI.nodes.meeting_extractor.prompt import SYSTEM_PROMPT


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
                    "trace_name": "Meeting-Extractor",
                    "run_name": "Meeting-Extractor"
                }
            }
        }
)
MAX_MESSAGES = 5

class info(BaseModel):
    """Contact info for a person"""
    nombre: str = Field(description="Nombre de la persona (Solo si no esta vacio, no inventes datos)")
    correo: str = Field(description="Correo de la persona (Solo si no esta vacio, no inventes datos)")
    telefono: str = Field(description="Teléfono de la persona (Solo si no esta vacio, no inventes datos)")
    


def meeting_extractor(state:State):
    """Run the tracker agent and its tools."""
    messages = list(state["messages"])
    messages = trim_messages(
        messages,
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
    )
    llm_structured_output = llm.with_structured_output(schema=info)
    new_state = {}
    if(state.get("nombre", None) == None and state.get("correo", None) == None ):
        
        response = llm_structured_output.invoke(
                [
                    ("system", SYSTEM_PROMPT),
                    *messages,
                ]
            )
        new_state["nombre"] = response.nombre
        new_state["correo"] = response.correo
        new_state["telefono"] = response.telefono or None
    
    return new_state