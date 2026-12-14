import json
from typing import Any


def optimizar_y_aplanar_historial(historial: Any):
    """
    Parsea, limpia y aplana el historial sin importar si viene como 
    String JSON o como lista de diccionarios desde PHP.
    """
    if isinstance(historial, str):
        try:
            historial = json.loads(historial)
        except Exception:
            return []
            
    if not isinstance(historial, list):
        return []

    historial_plano_final = []

    for turno in historial:
        if isinstance(turno, dict):
            u_text = turno.get("user", "")
            a_text = turno.get("assistant", "")
        else:
            continue

        historial_plano_final.extend(
            [
                {"role": "user", "content": u_text},
                {"role": "assistant", "content": a_text},
            ]
        )
    return historial_plano_final