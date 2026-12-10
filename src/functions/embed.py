import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langsmith import traceable

from functions.litellm_usage import as_mapping, extract_litellm_cost

EMBEDDING_BASE_URL = "https://proxy-qrwr.onrender.com"
EMBEDDING_MODEL = "gemini-embedding"

load_dotenv()


@dataclass(frozen=True)
class EmbeddingUsage:
    input_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class EmbeddingResult:
    vector: list[float]
    usage: EmbeddingUsage


@lru_cache(maxsize=16)
def _get_embeddings(dimension: int, task_type: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        openai_api_base=EMBEDDING_BASE_URL,
        openai_api_key=os.getenv("PROXY_KEY"),
        model=EMBEDDING_MODEL,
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


class _EmbeddingUsageClient:
    def __init__(self, client: Any, usage_records: list[EmbeddingUsage]) -> None:
        self._client = client
        self._usage_records = usage_records

    async def create(self, **kwargs: Any) -> Any:
        raw_response = await self._client.with_raw_response.create(**kwargs)
        response = raw_response.parse()
        usage_data = as_mapping(response.usage)
        input_tokens = usage_data.get("prompt_tokens", usage_data.get("total_tokens"))
        if (
            isinstance(input_tokens, bool)
            or not isinstance(input_tokens, int)
            or input_tokens < 0
        ):
            raise RuntimeError(
                "LiteLLM no devolvió un conteo válido de tokens para el embedding."
            )

        cost_usd = extract_litellm_cost(usage_data, raw_response.headers)
        if cost_usd is None:
            raise RuntimeError("LiteLLM no devolvió el costo del embedding.")
        self._usage_records.append(
            EmbeddingUsage(input_tokens=input_tokens, cost_usd=cost_usd)
        )
        return response


def _validate_embedding_input(text: str, dimension: int) -> None:
    if not isinstance(text, str):
        raise TypeError("Texto debe ser una cadena de caracteres")
    if not text.strip():
        raise ValueError("El texto no puede estar vacío")
    if dimension <= 0:
        raise ValueError("La dimensión debe ser un número positivo")


@traceable(run_type="llm", name="EmbeddingWithUsage")
async def embed_with_usage(
    text: str,
    dimension: int = 3072,
    task_type: str = "retrieval_document",
) -> EmbeddingResult:
    """Genera un embedding y devuelve los tokens y el costo reportados por LiteLLM."""
    _validate_embedding_input(text, dimension)
    embeddings = _get_embeddings(dimension, task_type)
    usage_records: list[EmbeddingUsage] = []
    tracked_embeddings = embeddings.model_copy(
        update={
            "async_client": _EmbeddingUsageClient(
                embeddings.async_client,
                usage_records,
            )
        }
    )
    vector = await tracked_embeddings.aembed_query(text)
    if not usage_records:
        raise RuntimeError("LiteLLM no devolvió usage para el embedding.")
    print('costo embedding')
    print(sum(usage.cost_usd for usage in usage_records))
    return EmbeddingResult(
        vector=vector,
        usage=EmbeddingUsage(
            input_tokens=sum(usage.input_tokens for usage in usage_records),
            cost_usd=sum(usage.cost_usd for usage in usage_records),
        ),
    )


@traceable(run_type="chain", name="Embedding")
async def embed(text: str,dimension: int = 3072,task_type: str = "retrieval_document",) -> list[float]:
    """Genera el embedding para el texto proporcionado."""
    _validate_embedding_input(text, dimension)
    embeddings = _get_embeddings(dimension, task_type)
    return await embeddings.aembed_query(text)




