import os  # noqa: I001
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from agents.chatAI.nodes.evaluator.prompt import SYSTEM_PROMPT
from agents.chatAI.state import State


load_dotenv()
llm = ChatOpenAI(
    openai_api_base="https://proxy-qrwr.onrender.com",
    openai_api_key=os.getenv("PROXY_KEY"),
    model="mercury-ximhai-chat",
    #model="gemini-lite",
    temperature=0,
    model_kwargs={
            "extra_body": {
                "metadata": {
                    "trace_name": "Evaluator", 
                    "run_name": "Evaluator"    
                }
            }
        }
)


class EvaluationDecision(BaseModel):
    """Evaluation of whether the response answers the user's question."""

    answered: bool = Field(
        description="True if the response answers the user's question sufficiently"
    )
    reason: str = Field(description="Brief reason for the evaluation")


MAX_MESSAGES = 10


def evaluator(state: State):
    """Check whether the latest synthesized response answers the user."""
    recent_messages = trim_messages(
        state["messages"],
        max_tokens=MAX_MESSAGES,
        strategy="last",
        token_counter=len,
        include_system=True,
        start_on="human",
    )
    #last_ai_message = state.get("rag", ["Sin respuesta"])[-1]
    last_ai_message = state.get("rag", ["Sin respuesta"])
    print('recent_messages')
    print(recent_messages)
    print('last_ai_message')
    print(last_ai_message)
    evaluator_llm = llm.with_structured_output(EvaluationDecision)
    decision = evaluator_llm.invoke(
        [
            SystemMessage(
                content=(
                    f"{SYSTEM_PROMPT}\n\n"
                    "Evalúa únicamente la respuesta generada que aparece al final."
                )
            ),
            *recent_messages,
            SystemMessage(
                content=(
                    f"Respuesta generada:\n{last_ai_message}"
                )
            ),
        ]
    )
    return {
        "evaluation": decision.model_dump(),
        "evaluation_attempts": state.get("evaluation_attempts", 0) + 1,
        "rag_feedback": "" if decision.answered else decision.reason,
    }


def evaluation_route(state: State) -> Literal["rag", "synthesizer"]:
    """Retry retrieval once when the evaluator finds an incomplete answer."""
    evaluation = state.get("evaluation") or {}
    attempts = state.get("evaluation_attempts", 0)
    if not evaluation.get("answered", False) and attempts < 3:
        return "rag"
    return "synthesizer"

