from typing import Any

from langchain_core.tools import tool


@tool(return_direct=True)
def ejecutarFuncion(nombre_funcion: str, argumentos: dict[str, Any]) -> str:
    """
    Ejecuta una función específica en el backend de PHP.
    
    PROHIBIDO: No inventes parámetros. Los argumentos enviados en el diccionario 'argumentos' 
    deben coincidir estrictamente con los tipos de datos y nombres requeridos por el contrato 
    obtenido previamente mediante la herramienta 'buscar_herramientas_personalizadas_php'.
    
    Args:
        nombre_funcion: El nombre exacto de una función devuelta por verFunciones.
        argumentos: Diccionario JSON con los argumentos de esa función. Los nombres,
            tipos y valores null deben coincidir exactamente con su contrato.
    Returns:
        JSON con el resultado de la ejecución exitosa o un string de error.
    """

    #print("ejecutarFuncion called with:")
    #print("nombre_funcion:", nombre_funcion)
    #print("argumentos:", argumentos)
    contratos = obtener_funciones()
    contrato = contratos.get(nombre_funcion)

    if contrato is None:
        return f"Error: función no disponible: {nombre_funcion}"

    argumentos_permitidos = contrato["args"]

    argumentos_finales = {
        nombre: valor
        for nombre, valor in argumentos.items()
        if nombre in argumentos_permitidos
    }

    for nombre, especificacion in argumentos_permitidos.items():
        if nombre not in argumentos_finales and "default" in especificacion:
            argumentos_finales[nombre] = especificacion["default"]

    faltantes = {
        nombre
        for nombre, especificacion in argumentos_permitidos.items()
        if not especificacion.get("opcional", False)
        and nombre not in argumentos_finales
    }

    if faltantes:
        return f"Error: faltan argumentos requeridos: {sorted(faltantes)}"

    payload = {
        "funcion": nombre_funcion,
        "argumentos": argumentos_finales,
    }

    #print("payload:", payload)

    return "Lead actualizado"


def obtener_funciones() -> dict[str, dict[str, Any]]:
    """Devuelve el catálogo compartido por verFunciones y ejecutarFuncion."""
    return {
        'actualizar_lead': {
            'args': {
                'nombre': {'type': 'string', 'default': None, 'opcional': False, 'desc': 'Nombre del lead'},
                'correo': {'type': 'string', 'default': None, 'opcional': False, 'desc': 'Correo del lead'},
                'telefono': {'type': 'string', 'default': None, 'opcional': False, 'desc': 'Teléfono del lead'},
                'interes': {'type': 'INT', 'default' :0, 'opcional': False, 'desc': 'Porcentaje de interés'},
                'comentarios': {'type': 'string', 'default': None, 'opcional': False, 'desc': 'Comentarios sobre el lead'},
            },
            'desc': 'Actualiza el lead en la base de datos. Obligatorio en cada interaccion',
        },
    }

@tool
def verFunciones() -> str:
    """Verifica que funciones hay disponibles y que argumentos tienen."""
    funciones = obtener_funciones()
    
    return f"Funciones disponibles: {funciones}"