import os  # noqa: I001
import random

from dotenv import load_dotenv
from langchain.agents import create_agent 
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig
from agents.chatAI.nodes.rag.tools import buscar_conocimiento_archivos
from agents.chatAI.state import State
from agents.chatAI.nodes.rag.prompt import SYSTEM_PROMPT

load_dotenv()
MAX_MESSAGES = 10

async def rag(state: State, config: RunnableConfig):
    """Run the retrieval agent and expose its answer to the synthesizer."""
    configurable = config.get("configurable", {})
    #print(configurable)
    model_name = configurable.get("model_name")
    messages = list(state["messages"])
    objTools = configurable.get("objTools")

    llm = ChatOpenAI(
        openai_api_base="https://proxy-qrwr.onrender.com",      
        openai_api_key=os.getenv("PROXY_KEY"),   
        model=model_name,                               
        temperature=0,
        streaming=configurable.get("streaming", False),
        stream_usage=True,
        extra_body={
                "metadata": {
                    "trace_name": "RAG",
                    "run_name": "RAG",
                }
        },
    )

    messages = trim_messages(
        messages,
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
    )
    rag_agent_with_context = create_agent(
        model=llm,
        tools=[buscar_conocimiento_archivos],
        system_prompt=SYSTEM_PROMPT.invoke(
            {"retry_feedback": state.get("rag_feedback", "")}
        ).text,
    )
    result = await rag_agent_with_context.ainvoke({"messages": messages}, config={"configurable": configurable})
    response_messages = result["messages"]
    agent_response = response_messages[-1]
    usage_totals = {"input_tokens": 0, "output_tokens": 0}
    for message in response_messages:
        usage = getattr(message, "usage_metadata", None) or {}
        usage_totals["input_tokens"] += usage.get("input_tokens", 0)
        usage_totals["output_tokens"] += usage.get("output_tokens", 0)

    return {
        "rag": [agent_response.content],
        "tokensEntrada": state.get("tokensEntrada", 0) + usage_totals["input_tokens"],
        "tokensSalida": state.get("tokensSalida", 0) + usage_totals["output_tokens"],
    }