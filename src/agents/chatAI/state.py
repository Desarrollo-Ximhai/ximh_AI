from operator import add
from typing import Annotated, NotRequired

from langgraph.graph import MessagesState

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
    # nombre: str | None
    # correo: str | None
    # telefono: str | None
    # rag: list[str]
    # meeting: list[str]
    # rag_feedback: str
    # evaluation: dict[str, bool | str]
    # evaluation_attempts: int
    # 
    # interes: int
    # meeting_requested: bool