from typing import Any

from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from functions.litellm_usage import as_mapping, extract_litellm_cost


class CostAwareChatOpenAI(ChatOpenAI):
    def _create_chat_result(
        self,
        response: Any,
        generation_info: dict[str, Any] | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        response_data = as_mapping(response)
        cost = extract_litellm_cost(
            response_data.get("usage"),
            (generation_info or {}).get("headers"),
        )
        if cost is not None:
            for generation in result.generations:
                generation.message.response_metadata["litellm_cost_usd"] = cost
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict[str, Any],
        default_chunk_class: type,
        base_generation_info: dict[str, Any] | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk,
            default_chunk_class,
            base_generation_info,
        )
        if generation is not None:
            cost = extract_litellm_cost(
                chunk.get("usage"),
                (base_generation_info or {}).get("headers"),
            )
            if cost is not None:
                generation.message.response_metadata["litellm_cost_usd"] = cost
        return generation
