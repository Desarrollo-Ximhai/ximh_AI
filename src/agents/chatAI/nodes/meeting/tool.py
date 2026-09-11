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

    # payload = {
    #     "funcion": nombre_funcion,
    #     "argumentos": argumentos_finales,
    # }

    #print("payload:", payload)
    if(nombre_funcion == "apartar_cita"):
        return "Liga de meet: https://meet.google.com/abc-defg-hijk"
    if(nombre_funcion == "obtener_espacios_disponibles_citas"):
        return { "slots": [
            {"fecha": "2024-06-10", "hora": "10:00 AM"},
            {"fecha": "2024-06-10", "hora": "02:00 PM"},
            {"fecha": "2024-06-11", "hora": "11:00 AM"},
            {"fecha": "2024-06-11", "hora": "03:00 PM"},
        ]}


def obtener_funciones() -> dict[str, dict[str, Any]]:
    """Devuelve el catálogo compartido por verFunciones y ejecutarFuncion."""
    return {
        'obtener_espacios_disponibles_citas' : 
        { 
            'args' : 
            { 
                'fecha_YYYY_MM_DD' : { 'type' : 'date', 'opcional' : False, 'desc' : 'Fecha del dia en formato YYYY-MM-DD'}, 
                
            }, 
        },
        'apartar_cita' : 
        {
            'args' :
            {
                'fecha' : 	{ 'type' : 'date', 'opcional' : False, 'desc' : 'Fecha del dia en formato YYYY-MM-DD'}, 
                'hora_inicio' : { 'type' : 'string', 'opcional' : False, 'desc' : 'Hora de inicio en formato hh:ss'}, 
                'hora_fin' : { 'type' : 'string', 'opcional' : False, 'desc' : 'Hora fin en formato hh:ss (1 hora exacta despues de la de inicio)'}, 
                'nombre' : { 'type' : 'string', 'opcional' : False, 'desc' : 'Nombre del cliente de la conversación'}, 
                'correo' : { 'type' : 'date', 'opcional' : False, 'desc' : 'Correo del cliente de la cnversación'}, 
            }
        }
    }

@tool
def verFunciones() -> str:
    """Verifica que funciones hay disponibles y que argumentos tienen."""
    funciones = obtener_funciones()
    
    return f"Funciones disponibles: {funciones}"