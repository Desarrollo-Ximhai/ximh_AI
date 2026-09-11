from langgraph.graph import MessagesState

class State(MessagesState):
    nombre: str | None
    correo: str | None
    telefono: str | None
    rag: list[str]
    meeting: list[str]
    rag_feedback: str
    evaluation: dict[str, bool | str]
    evaluation_attempts: int
    final_response: str
    interes: int
    meeting_requested: bool