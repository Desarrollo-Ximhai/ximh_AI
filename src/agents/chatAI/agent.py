from langgraph.graph import END, START, StateGraph

from agents.chatAI.nodes.chit_chat.nodo import chit_chat
from agents.chatAI.nodes.rag.nodo import rag
from agents.chatAI.nodes.router.nodo import router
from agents.chatAI.state import State

builder = StateGraph(State)
builder.add_node("rag", rag)
builder.add_node("chit_chat", chit_chat)
builder.add_node("router", router)
builder.add_edge(START, "router")

builder.add_conditional_edges(
	"router",
	lambda state: state["destination"],
    {
        "rag": "rag",
        "chit_chat": "chit_chat",
    },
)
builder.add_edge("rag", END)
builder.add_edge("chit_chat", END)

agent = builder.compile()