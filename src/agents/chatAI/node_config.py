from collections.abc import Mapping
from typing import Any


def get_model_name(configurable: Mapping[str, Any], node_name: str) -> str:
    model_names = configurable.get("model_names")
    if model_names is not None:
        if not isinstance(model_names, Mapping):
            raise TypeError("model_names debe ser un diccionario por nodo.")
        model_name = model_names.get(node_name)
        if model_name is not None:
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError(
                    f"El modelo configurado para el nodo {node_name!r} no es válido."
                )
            return model_name

    fallback_model = configurable.get("model_name")
    if isinstance(fallback_model, str) and fallback_model.strip():
        return fallback_model

    raise ValueError(f"No se configuró un modelo para el nodo {node_name!r}.")


def get_system_instruction(
    configurable: Mapping[str, Any],
    node_name: str,
    default_instruction: str,
) -> str:
    system_instructions = configurable.get("system_instructions")
    if system_instructions is None:
        return default_instruction
    if not isinstance(system_instructions, Mapping):
        raise TypeError("system_instructions debe ser un diccionario por nodo.")

    instruction = system_instructions.get(node_name)
    if instruction is None:
        return default_instruction
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(
            f"La instrucción configurada para el nodo {node_name!r} no es válida."
        )
    return instruction
