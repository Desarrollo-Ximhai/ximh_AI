# accionesQdrant.py
import asyncio
from collections import Counter, defaultdict
from datetime import datetime
import httpx
import json
import math

import os
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple



import fitz  
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue, PointStruct, SparseVector, Prefetch, Fusion, FusionQuery
from qdrant_client.http import models 
from fastembed.sparse import SparseTextEmbedding
from langsmith import traceable


from functions.debug import debug

sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

def conectarQdrant( qdrant_url, qdrant_api_key):
    client = AsyncQdrantClient(
        url= qdrant_url,  
        api_key=qdrant_api_key 
    )
    return client

@traceable(run_type="chain", name="RERANKER")
async def rerank( query_usuario, candidatos, top_n):
        
    RERANK_KEY= os.environ.get('RERANK_KEY') 
    RERANK_URL= os.environ.get('RERANK_URL') 

    if not candidatos:
        return []

    url = f"{RERANK_URL}"
    headers = {
        "Authorization": f"Bearer {RERANK_KEY}", 
        "Content-Type": "application/json"
    }

    documents = []         # Esta lista de strings planos va para la API de Jina
    mapeo_documentos = []  # Esta lista guardará el candidato original de Qdrant correspondiente

    for c in candidatos:
        text = c.payload.get("text", "") if hasattr(c, "payload") else c.get("text", "")
        
        if "# TABLA:" in text:
            sub_chunks = text.split("# TABLA:")
            for sub in sub_chunks:
                texto_limpio = sub.strip()
                if texto_limpio:
                    tabla_formateada = f"# TABLA: {texto_limpio}"
                    
                    # Añadimos el texto plano a la lista de Jina
                    documents.append(tabla_formateada)
                    # Guardamos la referencia al objeto original de Qdrant en la misma posición
                    mapeo_documentos.append(c)
        else:
            if text.strip():
                documents.append(text.strip())
                mapeo_documentos.append(c)

    data = {
        "model": "jina-reranker-v3",
        "query": query_usuario,
        "top_n": top_n,
        "documents": documents,
        "return_documents": True,
    }

   
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(url, headers=headers, data=json.dumps(data), timeout=15.0)
            
            if response.status_code == 200:
                res_data = response.json()
                chunks_finales = []
                
                for hit in res_data.get("results", []):
                    idx = hit.get("index")
                    # Validamos que el índice sea correcto y esté dentro del rango mapeado
                    if idx is not None and idx < len(mapeo_documentos):
                        candidato_original = mapeo_documentos[idx]
                        # Evitamos duplicados por si dos sub-tablas del mismo punto de Qdrant rankearon alto
                        if candidato_original and candidato_original not in chunks_finales:
                            chunks_finales.append(candidato_original)
                            
                return chunks_finales
            else:
                debug(f"⚠️ Reranker respondió con error {response.status_code}, usando fallback.")
                try:
                    debug(response.json())
                except Exception:
                    debug(response.text)
                return candidatos[:top_n]
                
        except Exception as e:
            debug(f"🚨 Error en la petición asíncrona de Rerank: {str(e)}")
            return candidatos[:top_n]

class Qdrant:
    def __init__(self, client, collection, proyecto):
        self.client = client
        self.collection = collection
        self.proyecto = proyecto
   
    @traceable(run_type="chain", name="Search_in_QDRANT")
    async def search_in_qdrant(self, user_query, query_embedding, k, top_n):
        global sparse_model
        filtros = []

        if self.proyecto:
            filtros.append(
                FieldCondition(
                    key="project",
                    match=MatchValue(value=self.proyecto)
                )
            )
        
        #sparse_emb = list(sparse_model.embed(user_query))[0]
        sparse_emb_list = await asyncio.to_thread(lambda: list(sparse_model.embed(user_query)))
        sparse_emb = sparse_emb_list[0]
        qdrant_sparse_vector = SparseVector(
            indices=sparse_emb.indices.tolist(),
            values=sparse_emb.values.tolist()
        )
        results = await self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                # Sub-petición 1: Búsqueda Semántica (Densa)
                Prefetch(query=query_embedding, limit=k),
                # Sub-petición 2: Búsqueda por Palabras Clave (Dispersa)
                Prefetch(query=qdrant_sparse_vector, using="text-sparse", limit=k)
            ],
            # El motor fusiona ambos rankings automáticamente usando RRF
            query=FusionQuery(fusion=Fusion.RRF),
            limit=k,
            query_filter=Filter(
                must=filtros
            )
        )
        debug(f"Busqueda en qdrant con k:{k}" )

        #Reranking
        return await rerank(user_query, results.points, top_n) 

    async def save_to_qdrant(self, embed_fn, user_query, collection_memory, respuesta, chat_id, proyecto="default"):
        
       
        textos = [
            {"role": "user", "text": user_query.strip()},
            {"role": "assistant", "text": respuesta.strip()},
        ]
        # debug('textos')
        # debug(textos)
        points = []
        uuids = []
        for item in textos:
            emb = await embed_fn(item["text"],768)
            if emb is None:
                continue
            # debug('emb')
            # debug(emb)
            unUUUID = str(uuid.uuid4())
            uuids.append(unUUUID)
            points.append(
                PointStruct(
                    id=unUUUID,
                    vector=emb,
                    payload={
                        "text": item["text"],
                        "chat_id": chat_id,
                        "role": item["role"],
                        "project": proyecto,
                        "timestamp": datetime.utcnow().isoformat()
                    }
                )
            )
        
        
        if not points:
            debug("⚠️ No se generaron embeddings para guardar memoria.")
       
        await self.client.upsert(
            collection_name=collection_memory,
            points=points,
            wait=True
        )
        debug(f"✅ Memoria guardada ({len(points)} puntos) para proyecto '{proyecto}'.")
        return uuids


    async def getProjectMemory(self, embed_fn, user_query, collection_memory, chat_id, proyecto="default", limit=5):
        filtros = [
            FieldCondition(
                key="role",
                match=MatchValue(value="assistant")
            ),
            
        ]
        if proyecto:
            filtros.append(
                FieldCondition(
                    key="project",
                    match=MatchValue(value=proyecto)
                )
            )

        if chat_id:
            filtros.append(
                FieldCondition(
                    key="chat_id",
                    match=MatchValue(value=chat_id)
                )
            )
        query_emb = await embed_fn(user_query,768)
        res = await self.client.query_points(
            collection_name=collection_memory,
            query=query_emb,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            query_filter=Filter(
                must=filtros
            )
        )
        puntos = res.points

        return puntos
