import json
from typing import Any, Optional

import tiktoken

def optimizar_y_aplanar_historial(historial: Any, max_tokens: int):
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

    encoding = tiktoken.get_encoding("cl100k_base")
    historial_plano_final = []
    tokens_acumulados = 0
    
    for turno in reversed(historial):
        
        if isinstance(turno, dict):
            u_text = turno.get("user", "")
            a_text = turno.get("assistant", "")
        else:
            continue
            
        tokens_user = len(encoding.encode(str(u_text))) + 4
        tokens_assistant = len(encoding.encode(str(a_text))) + 4
        tokens_turno = tokens_user + tokens_assistant
        
        if tokens_acumulados + tokens_turno > max_tokens:
            break
            
        componentes_turno = [
            {"role": "user", "content": u_text},
            {"role": "assistant", "content": a_text}
        ]
        
        historial_plano_final = componentes_turno + historial_plano_final
        tokens_acumulados += tokens_turno
    return historial_plano_final