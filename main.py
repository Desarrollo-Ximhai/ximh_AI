from datetime import datetime
import asyncio
import json
import os
from pathlib import Path
import pprint
import sys
import time
from typing import Any, Optional
from urllib.parse import urlencode
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dotenv import load_dotenv
from fastapi import FastAPI, Request, UploadFile, Depends, HTTPException, Header
from fastapi.responses import StreamingResponse
from langsmith import traceable
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue, PointStruct
import tiktoken
import uvicorn

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


from functions.accionesQdrant import Qdrant, conectarQdrant
from functions.tools import sqlTools, codigoTools, systemTools, shotsTools, fileTools
from agents.chatAI.agent import agent
from functions.historial import optimizar_y_aplanar_historial
from functions.debug import debug

# ADMIN_KEY = os.environ.get("ADMIN_API_KEY")
# def verificar_clave(api_key: str = Header(...)):
#     if api_key != ADMIN_KEY:
#         raise HTTPException(status_code=403, detail="No autorizado: Clave inválida")

# LITELLM_PROXY_KEY = os.environ["LITELLM_PROXY_KEY"]
# LITELLM_PROXY_URL = os.environ["LITELLM_PROXY_URL"]
# QDRANT_URL = os.environ["QDRANT_URL"]
# QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY") 
# GOOGLE_API_KEY= os.environ.get('KEY-FREE') 
# CHUTES_API_KEY= os.environ.get('CHUTES_API_KEY') 


# result = agent.invoke({
#     "messages": [
#         {"role": "user", "content": "Hola, ¿qué servicios ofrecen?"}
#     ]
# })

# print(result["final_response"])

app = FastAPI()

@app.get("/health")
async def health():
    return {
        "status": "ok"
    }


async def ejecutar_devai(request: Request, *, streaming: bool):
    if not QDRANT_URL:
        raise RuntimeError("QDRANT_URL debe estar configurada en el entorno.")

    client = conectarQdrant(QDRANT_URL, QDRANT_API_KEY)

    

    #Primero, los datos del request. Todos con sus propios defaults
    form_data = await request.form()
    memoria = form_data.get("memoria", "DevAI-Memory")
    chat_id = int(form_data.get("chat_id", 0))
    codigo = form_data.get("codigo", "DEVAI-embeddings")
    bd = form_data.get("basedatos", form_data.get("bd", "DevAI-DB"))
    archivo = form_data.get("analisis", form_data.get("archivo", "DevAI-Analisis"))
    proyecto = form_data.get("proyecto", "default")
    # proveedor = form_data.get("proveedor", "gemini")
    system_instruction = form_data.get("system_instruction")
    url = form_data.get("url", "https://ximhai.com")
    conCodigo = form_data.get("conCodigo", False)
    conArchivos = form_data.get("conArchivos", False)
    
    model_name = form_data.get("model_name", "mercury-ximhai-chat") 
    historial = form_data.get("historial", "")
    max_tokens = int(form_data.get("max_tokens", 6000))
    guardarFewShot = form_data.get("fewShot", False)

    query = form_data.get("query", "Hola! que servicios ofrecen?")

    archivos_procesados = []
    for key, value in form_data.items():
        if key.startswith("files[") and hasattr(value, "filename"):
            contenido_bytes = await value.read()
            archivos_procesados.append({
                "mime_type": value.content_type,   
                "data": contenido_bytes          
            })

    
    #El historial lo aplanamos al numero de tokens que traemos por defecto
    historialModificado = optimizar_y_aplanar_historial(historial, max_tokens)
    
    objQdrant = Qdrant(
        client=client,  
        collection=bd,
        proyecto=proyecto
    )
    objMemoria = Qdrant(
        client=client,
        collection=memoria,
        proyecto=proyecto
    )
    objShotsQ = Qdrant(
        client=client,
        collection='DevAI-FewShots',
        proyecto=proyecto
    )
    
    objQdrantCodigo = Qdrant(
        client=client,  
        collection=codigo,
        proyecto=None
    )

    objQdrantFile = Qdrant(
        client=client,  
        collection=archivo,
        proyecto=proyecto
    )


    #Objetos de tools, ya con el objeto de Qdrant para el tema de la collection y url para ejecutar la consulta en php.
    objTools = sqlTools(objQdrant=objQdrant, url=url)
    objShots = shotsTools(objQdrant=objShotsQ)
    objCodigo = codigoTools(objQdrant=objQdrantCodigo)
    objFile = fileTools(objQdrant=objQdrantFile)
    objSystem = systemTools(url=url)

    if(conCodigo == False):
        objCodigo = None
    if(conArchivos == False):
        objFile = None

    queryAux = query
    query = f"<mainQuery>{query}</mainQuery"
    
  
    extraInfo = {
        "name": f"agenteLiteLLM{proyecto}" ,
        "metadata": {
            "chat_id": chat_id,
            "modelo": model_name

        }
    }
    #streamingTexto = agenteLitellm(historialModificado, objTools , objShots , objCodigo, objFile, objSystem, query, model_name, archivos_procesados, system_instruction, langsmith_extra= extraInfo)
    datosRequest = {
        "configurable": {
            "objTools": objTools,
            "objFile": objFile,
            "objShots": objShots,
            "objCodigo": objCodigo,
            "objSystem": objSystem,
            "model_name": model_name,
            "system_instruction": system_instruction,
            "max_tokens": max_tokens,
            "guardarFewShot": guardarFewShot,
            "streaming": streaming
        }
    }
    mensajes = historialModificado + [{"role": "user", "content": query}]
    if streaming:
        async def event_generator():
            async for event in agent.astream_events(
                {"messages": mensajes},
                config={"configurable": datosRequest["configurable"]},
                version="v2",
            ):
                node_name = event.get("metadata", {}).get("langgraph_node")
                if node_name and event["event"] in {
                    "on_chain_start",
                    "on_chain_end",
                    "on_chain_error",
                }:
                    print(f"{node_name}: {event['event']}", flush=True)

                if event["event"] != "on_chat_model_stream":
                    continue

                content = event["data"]["chunk"].content
                if isinstance(content, str) and content:
                    payload = json.dumps(
                        {"type": "token", "content": content},
                        ensure_ascii=False,
                    )
                    yield f"data: {payload}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")
    
    result = await agent.ainvoke({
        "messages": mensajes },
        config={"configurable": datosRequest["configurable"]})
    
    print('STATE FINAL')
    pprint.pprint(result)
    print('STATE FINAL Mensajes')

    for msg in result.get("messages", []):
        msg.pretty_print()  


async def _ejecutar_request_de_prueba():
    test_data = {
        "chat_id": "0",
        "model_name": "mercury-ximhai-chat",
        "historial": "[]",
        "proyecto": "XIMHAISitio",
        "query": "Hola!  ",
        "conArchivos": True,
        "system_instruction": "Responde brevemente a este saludo de prueba.",
    }
    body = urlencode(test_data).encode("utf-8")
    received = False

    async def receive():
        nonlocal received
        if received:
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/test",
            "raw_path": b"/test",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/x-www-form-urlencoded"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        },
        receive,
    )
    response = await ejecutar_devai(request, streaming=True)
    if isinstance(response, StreamingResponse):
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                print(chunk.decode("utf-8"), end="", flush=True)
            else:
                print(chunk, end="", flush=True)


if __name__ == "__main__":
    asyncio.run(_ejecutar_request_de_prueba())