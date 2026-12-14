import os  # noqa: I001
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages.utils import trim_messages
from langchain_core.runnables import RunnableConfig
from agents.chatAI.nodes.rag.tools import buscar_conocimiento_archivos
from agents.chatAI.state import State
from agents.chatAI.nodes.rag.prompt import SYSTEM_PROMPT
from agents.chatAI.node_config import (
    get_model_name,
    get_system_instruction,
    get_token_budget,
)
from agents.chatAI.errors import capture_node_error
from functions.cost_aware_chat_openai import CostAwareChatOpenAI
from functions.embed import EmbeddingUsage

load_dotenv()

async def _rag(state: State, config: RunnableConfig):
    """Run the retrieval agent and expose its answer to the synthesizer."""
    configurable = config.get("configurable", {})
    model_name = get_model_name(configurable, "rag")
    max_tokens, token_counter = get_token_budget(configurable, "rag", 6000)
    retry_feedback = state.get("rag_feedback", "")
    default_system_prompt = SYSTEM_PROMPT.invoke(
        {"retry_feedback": retry_feedback}
    ).text
    system_instruction = get_system_instruction(
        configurable,
        "rag",
        default_system_prompt,
    )
    if retry_feedback and system_instruction != default_system_prompt:
        system_instruction = (
            f"{system_instruction}\n\n"
            "La respuesta anterior fue insuficiente. Corrígela usando este "
            f"feedback, sin inventar datos: {retry_feedback}"
        )
    messages = list(state["messages"])
    messages = trim_messages(
            messages,
            max_tokens=max_tokens,
            strategy="last",
            token_counter=token_counter,
            include_system=True,
            start_on="human",
        )

    llm = CostAwareChatOpenAI(
        openai_api_base="https://proxy-qrwr.onrender.com",
        openai_api_key=os.getenv("PROXY_KEY"),
        model=model_name,
        temperature=0,
        streaming=configurable.get("streaming", False),
        stream_usage=True,
        include_response_headers=True,
        extra_body={
                "metadata": {
                    "trace_name": "RAG",
                    "run_name": "RAG",
                }
        },
    )

    rag_agent_with_context = create_agent(
        model=llm,
        tools=[buscar_conocimiento_archivos],
        system_prompt=system_instruction,
    )

    embedding_usage: list[EmbeddingUsage] = []
    tool_configurable = {**configurable, "embedding_usage": embedding_usage}
    result = await rag_agent_with_context.ainvoke(
        {"messages": messages},
        config={"configurable": tool_configurable},
    )
    response_messages = result["messages"]
    agent_response = response_messages[-1]
    usage_totals = {"input_tokens": 0, "output_tokens": 0}
    costo_rag = 0.0

    for message in response_messages:
        usage = getattr(message, "usage_metadata", None) or {}
        usage_totals["input_tokens"] += usage.get("input_tokens", 0)
        usage_totals["output_tokens"] += usage.get("output_tokens", 0)
        message_metadata = getattr(message, "response_metadata", None) or {}
        message_cost = message_metadata.get("litellm_cost_usd")
        if message_cost is not None:
            costo_rag += message_cost
        elif usage:
            costo_rag += 0.0
    usage_totals["input_tokens"] += sum(
        usage.input_tokens for usage in embedding_usage
    )
    costo_rag += sum(usage.cost_usd for usage in embedding_usage)
    print('Costo rag:', costo_rag)
    return {
        "messages": response_messages,
        "rag": [agent_response.content],
        "tokensEntrada": state.get("tokensEntrada", 0) + usage_totals["input_tokens"],
        "tokensSalida": state.get("tokensSalida", 0) + usage_totals["output_tokens"],
        "costoUSD": costo_rag
    }


async def rag(state: State, config: RunnableConfig):
    try:
        return await _rag(state, config)
    except Exception as error:
        return capture_node_error("rag", error)