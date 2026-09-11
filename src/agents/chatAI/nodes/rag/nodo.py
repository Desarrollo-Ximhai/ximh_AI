import os  # noqa: I001
import random

from dotenv import load_dotenv
from langchain.agents import create_agent 
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import trim_messages
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agents.chatAI.state import State
from agents.chatAI.nodes.rag.prompt import SYSTEM_PROMPT
from functions.embed import embed


load_dotenv()
llm = ChatOpenAI(
    openai_api_base="https://proxy-qrwr.onrender.com",      
    openai_api_key=os.getenv("PROXY_KEY"),   
    model="mercury-ximhai-chat",                               
    # model="gemini-lite",                               
    temperature=0,
    model_kwargs={
            "extra_body": {
                "metadata": {
                    "trace_name": "RAG", 
                    "run_name": "RAG"    
                }
            }
        }
)
MAX_MESSAGES = 10


@tool
async def buscarConocimientoArchivos(query: str) -> str:
    """
    Busca información relevante en los manuales de marca, documentos PDF, 
    políticas, servicios e información general del negocio del proyecto actual.
    
    Args:
        query: Términos, preguntas o conceptos a buscar (ej: "uso de logo", "horarios", "garantía", "servicios").
    Returns:
        Un string en formato Markdown con los fragmentos de documentos más relevantes encontrados y su ubicación.
    """

    query_embedding768 = await embed(query, 768, task_type="retrieval_query")
    if query_embedding768 is None:
        return "Error al generar el embedding de la consulta."

    # 2. Búsqueda híbrida en Qdrant
    puntos_ganadores = await self.ObjQdrant.search_in_qdrant(
        user_query=query, 
        query_embedding=query_embedding768, 
        k=30, 
        top_n=5
    )
    
    # 3. Validación si no hubo coincidencias
    if not puntos_ganadores:
        return "No se encontró información relevante sobre este tema en los documentos cargados del negocio."

    # 4. Formatear el contexto inyectando metadatos visibles para la IA
    contexto_para_el_agente = []
    
    for p in puntos_ganadores:
        payload = p.payload
        texto_chunk = payload.get("text", "")
        metadata = payload.get("metadata", {})
        
        # Extraemos la ubicación original que guardamos en la fase de chunking
        pagina = metadata.get("page", "N/A")
        seccion = metadata.get("section", "General")
        archivo = metadata.get("path", "Documento")

        # Inyectamos una cabecera a cada fragmento
        chunk_formateado = (
            f"--- FUENTE: {archivo} (Pág. {pagina} | Sección: {seccion}) ---\n"
            f"{texto_chunk}"
        )
        contexto_para_el_agente.append(chunk_formateado)
        
    return "\n\n".join(contexto_para_el_agente)


rag_agent = create_agent(
    model=llm,
    tools=[search_product_catalog],
    system_prompt=SYSTEM_PROMPT.invoke({"retry_feedback": ""}).text,
)


def rag(state: State):
    """Run the retrieval agent and expose its answer to the synthesizer."""
    messages = list(state["messages"])
    feedback = state.get("rag_feedback", "")
    print('feedback')
    print(feedback)
    if feedback:
        messages.insert(
            0,
            SystemMessage(
                content=(
                    "La respuesta anterior fue evaluada como incompleta. "
                    f"Debes corregirla considerando este feedback: {feedback}"
                )
            ),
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
        tools=[search_product_catalog],
        system_prompt=SYSTEM_PROMPT.invoke({"retry_feedback": feedback}).text,
    )
    result = rag_agent_with_context.invoke({"messages": messages})
    agent_response = result["messages"][-1]
    return {"rag": [agent_response.content], "rag_feedback": ""}