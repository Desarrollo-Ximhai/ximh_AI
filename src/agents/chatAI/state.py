from operator import add
from typing import Annotated, NotRequired

from langgraph.graph import MessagesState
from pydantic.v1 import BaseModel
class LeadUpdate(BaseModel):
    nombre: str | None = None
    correo: str | None = None
    telefono: str | None = None
    interes: int | None = None
    comentarios: str | None = None
    session_id: str | None = None

class State(MessagesState):
    final_response: str
    tokensEntrada: int 
    tokensSalida: int 
    destination: str
    error: NotRequired[str]
    titulo: NotRequired[str]
    tokensTituloEntrada: NotRequired[int]
    tokensTituloSalida: NotRequired[int]
    costoUSD: NotRequired[Annotated[float, add]]
    lead: NotRequired[LeadUpdate]
    # rag: list[str]
    # meeting: list[str]
    # rag_feedback: str
    # evaluation: dict[str, bool | str]
    # evaluation_attempts: int
    # 
    # interes: int
    # meeting_requested: bool