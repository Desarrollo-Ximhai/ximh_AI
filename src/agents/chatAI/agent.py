import sys
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

source_dir = str(Path(__file__).resolve().parents[2])
if source_dir in sys.path:
    sys.path.remove(source_dir)
sys.path.insert(0, source_dir)

from agents.chatAI.nodes.chit_chat.nodo import chit_chat
from agents.chatAI.nodes.rag.nodo import rag
from agents.chatAI.nodes.router.nodo import router
from agents.chatAI.nodes.titulo.nodo import titulo
from agents.chatAI.nodes.lead.nodo import lead
from agents.chatAI.state import State
    
builder = StateGraph(State)
builder.add_node("rag", rag)
builder.add_node("chit_chat", chit_chat)
builder.add_node("router", router)
builder.add_node("titulo", titulo)
builder.add_node("lead", lead)
builder.add_edge(START, "router")


def _route_after_router(state: State, config: RunnableConfig) -> list[str]:
    if state.get("error"):
        return [END]

    destinations = [state["destination"]]
    if config.get("configurable", {}).get("nuevo", False):
        destinations.append("titulo")
    if config.get("configurable", {}).get("lead", False):
        destinations.append("lead")
    return destinations


builder.add_conditional_edges(
	"router",
	_route_after_router,
    {
        "rag": "rag",
        "chit_chat": "chit_chat",
        "titulo": "titulo",
        "lead": "lead",
        END: END,
    },
)
builder.add_edge("rag", END)
builder.add_edge("chit_chat", END)
builder.add_edge("titulo", END)
builder.add_edge("lead", END)

agent = builder.compile()