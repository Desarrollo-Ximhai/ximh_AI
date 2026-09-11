from langgraph.graph import END, START, StateGraph

from agents.chatAI.nodes.chit_chat.nodo import chit_chat
from agents.chatAI.nodes.evaluator.nodo import evaluation_route, evaluator
from agents.chatAI.nodes.rag.nodo import rag
from agents.chatAI.nodes.router.nodo import router
from agents.chatAI.nodes.synthesizer.nodo import synthesizer
from agents.chatAI.nodes.tracker.nodo import tracker
from agents.chatAI.nodes.meeting_extractor.nodo import meeting_extractor
from agents.chatAI.nodes.meeting.nodo import meeting
from agents.chatAI.state import State

builder = StateGraph(State)
builder.add_node("rag", rag)
builder.add_node("chit_chat", chit_chat)
builder.add_node("synthesizer", synthesizer)
builder.add_node("evaluator", evaluator)
builder.add_node("tracker", tracker)
builder.add_node("meeting_extractor", meeting_extractor)
builder.add_node("meeting", meeting)

builder.add_conditional_edges(
	START,
	router,
	{
		"rag": "rag",
		"chit_chat": "chit_chat",
		"meeting_extractor": "meeting_extractor",
        
	},
)
builder.add_edge("meeting_extractor", "meeting")
builder.add_edge("meeting", "synthesizer")
builder.add_edge("chit_chat", "tracker")
builder.add_edge("rag", "evaluator")
builder.add_conditional_edges(
	"evaluator",
	evaluation_route,
	{
		"rag": "rag",
		"synthesizer": "synthesizer",
	},
)
builder.add_edge("synthesizer", "tracker")
builder.add_edge("tracker", END)
agent = builder.compile()