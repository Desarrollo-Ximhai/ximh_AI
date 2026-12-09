import os
from functools import lru_cache
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langsmith import traceable


load_dotenv()


@lru_cache(maxsize=16)
def _get_embeddings(dimension: int, task_type: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        openai_api_base="https://proxy-qrwr.onrender.com",
        openai_api_key=os.getenv("PROXY_KEY"),
        model="gemini-embedding",
        dimensions=dimension,
        model_kwargs={
            "encoding_format": "float",
            "extra_body": {
                "task_type": task_type,
                "metadata": {
                    "trace_name": "Embedding",
                    "run_name": "Embedding",
                },
            }
        },
    )


@traceable(run_type="chain", name="Embedding")
async def embed(text: str,dimension: int = 3072,task_type: str = "retrieval_document",) -> list[float]:
    """Genera el embedding para el texto proporcionado."""
    if not isinstance(text, str):
        raise TypeError("Texto debe ser una cadena de caracteres")
    if not text.strip():
        raise ValueError("El texto no puede estar vacío")
    if dimension <= 0:
        raise ValueError("La dimensión debe ser un número positivo")

    embeddings = _get_embeddings(dimension, task_type)
    return await embeddings.aembed_query(text)




