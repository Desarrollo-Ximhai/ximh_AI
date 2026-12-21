import asyncio
import httpx
import json
from langsmith import traceable
import os

from functions.accionesQdrant import Qdrant, conectarQdrant

from functions.debug import debug
from functions.embed import embed_with_usage
from langchain_core.runnables import RunnableConfig


# =================================================================
# Busqueda en QDRANT
# =================================================================
@traceable(run_type="tool", name="Ejecutar_Herramienta_QDFILE")
async def buscar_conocimiento_archivos(query: str, config: RunnableConfig) -> str:
    """
    Busca información relevante en los manuales de marca, documentos PDF, 
    políticas, servicios e información general del negocio del proyecto actual.
    
    Args:
        query: Términos, preguntas o conceptos a buscar (ej: "uso de logo", "horarios", "garantía", "servicios").
    Returns:
        Un string en formato Markdown con los fragmentos de documentos más relevantes encontrados y su ubicación.
    """

    
    debug(f"🔍 Buscando en documentos con tool: '{query}'")
    objFile = config.get("configurable", {}).get("objFile")
    
    if objFile is None:
        raise ValueError("Falta objFile en la configuración")
    objQdrant = objFile.ObjQdrant
    
    # 1. Embedding de la consulta
    embedding_result = await embed_with_usage(query, 768, task_type="retrieval_query")
    query_embedding768 = embedding_result.vector
    embedding_usage = config.get("configurable", {}).get("embedding_usage")
    if not isinstance(embedding_usage, list):
        raise ValueError("Falta embedding_usage en la configuración")
    embedding_usage.append(embedding_result.usage)

    # 2. Búsqueda híbrida en Qdrant
    puntos_ganadores = await objQdrant.search_in_qdrant(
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