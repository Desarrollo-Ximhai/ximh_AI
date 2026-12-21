import os
from collections.abc import Mapping

from langchain_core.messages import SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig

from agents.chatAI.nodes.titulo.prompt import SYSTEM_PROMPT
from agents.chatAI.node_config import (
    get_model_name,
    get_system_instruction,
    get_token_budget,
)
from agents.chatAI.state import LeadUpdate, State
from agents.chatAI.errors import capture_node_error
from functions.cost_aware_chat_openai import CostAwareChatOpenAI


async def _lead(state: State, config: RunnableConfig) -> dict[str, object]:
    configurable = config.get("configurable", {})
    lead_data = state.get("lead")
    if lead_data is None:
        lead_data = configurable.get("lead")
    if isinstance(lead_data, LeadUpdate):
        lead_arguments = lead_data.dict()
        lead_state = lead_data
    elif isinstance(lead_data, Mapping):
        lead_arguments = dict(lead_data)
        lead_state = LeadUpdate(**lead_arguments)
    else:
        return {
                "lead": {},
                "tokensLeadEntrada": 0,
                "tokensLeadSalida": 0,
                "costoUSD": 0,
            }

    php_tools = configurable.get("objPHP")
    if php_tools is None:
        raise ValueError("Falta objPHP en la configuración.")
    tool_result = await php_tools.ejecutar_herramienta_personalizada_php(
        "actualizar_lead",
        {"lead": lead_arguments},
    )
    if tool_result.startswith("ERROR_"):
        raise RuntimeError(tool_result)

    max_tokens, token_counter = get_token_budget(configurable, "lead", 2000)
    model_name = get_model_name(configurable, "lead")
    system_instruction = get_system_instruction(
        configurable,
        "lead",
        SYSTEM_PROMPT,
    )
    recent_messages = trim_messages(
            state["messages"],
            max_tokens=max_tokens,
            strategy="last",
            token_counter=token_counter,
            include_system=True,
            start_on="human",
            end_on="human",
        )
    llm = CostAwareChatOpenAI(
            openai_api_base="https://proxy-qrwr.onrender.com",      
            openai_api_key=os.getenv("PROXY_KEY"),   
            model=model_name,                               
            temperature=0,
            streaming=False,
            stream_usage=True,
            include_response_headers=True,
            extra_body={
                "metadata": {
                    "trace_name": "Lead",
                    "run_name": "Lead",
                }
            },
        )
    response = await llm.ainvoke(
        [SystemMessage(content=system_instruction), *recent_messages]
    )

    usage = response.usage_metadata
    if usage is None or "input_tokens" not in usage or "output_tokens" not in usage:
        usage = {"input_tokens": 0, "output_tokens": 0}

    costo_lead = response.response_metadata.get("litellm_cost_usd")
    print('costo_lead')
    print(costo_lead)
    return {
        "lead": lead_state,
        "tokensLeadEntrada": usage["input_tokens"],
        "tokensLeadSalida": usage["output_tokens"],
        "costoUSD": costo_lead,
    }


async def lead(state: State, config: RunnableConfig) -> dict[str, object]:
    try:
        return await _lead(state, config)
    except Exception as error:
        return capture_node_error("lead", error)
