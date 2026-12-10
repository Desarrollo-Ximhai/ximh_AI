import math
from collections.abc import Mapping
from typing import Any


def as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    return {}


def extract_litellm_cost(
    usage: Any,
    headers: Any,
) -> float | None:
    usage_data = as_mapping(usage)
    header_data = as_mapping(headers)
    cost = usage_data.get("cost")
    if cost is None:
        cost = next(
            (
                value
                for key, value in header_data.items()
                if isinstance(key, str) and key.lower() == "x-litellm-response-cost"
            ),
            None,
        )
    if cost is None:
        return None
    if isinstance(cost, bool):
        raise TypeError("LiteLLM devolvió un costo con formato booleano.")
    try:
        parsed_cost = float(cost)
    except (TypeError, ValueError) as error:
        raise ValueError("LiteLLM devolvió un costo no numérico.") from error
    if not math.isfinite(parsed_cost) or parsed_cost < 0:
        raise ValueError("LiteLLM devolvió un costo inválido.")
    return parsed_cost
