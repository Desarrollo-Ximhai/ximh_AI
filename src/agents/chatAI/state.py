from langgraph.graph import MessagesState

class State(MessagesState):
    final_response: str
    tokensEntrada: int 
    tokensSalida: int 
    destination: str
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