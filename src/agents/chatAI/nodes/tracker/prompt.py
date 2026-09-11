from langchain_core.prompts import PromptTemplate  # noqa: I001


TRACKER_TEMPLATE = """
Debes actualizar el lead en cada interacción.

Datos disponibles en el State:
{{ datos_state | tojson }}

Historial reciente:
{{ historial | tojson }}

Funciones disponibles y sus contratos:
{{ funciones | tojson }}

Reglas:
1. Evalúa el interés comercial acumulado en una escala de 0 a 100.
2. Si el interés es mayor que 40, llama primero a verFunciones y después a ejecutarFuncion
	usando únicamente `actualizar_lead`.
3. Si el interés es 40 o menor, no ejecutes ninguna función de lead.
4. Envía el nombre exacto de la función y un objeto argumentos con las claves exactas del contrato.
5. Usa el valor disponible en el State cuando exista.
6. Si un dato no está disponible, envía JSON null. Nunca inventes valores ni uses textos como
   "desconocido", "no proporcionado" o "desconocido@desconocido.com".
7. Calcula `interes` considerando toda la conversación, no solo la última palabra del usuario.
8. En `comentarios` incluye únicamente datos comerciales conocidos, necesidad, servicio,
	plazo, urgencia, intención de contacto o agendamiento. No inventes datos.
9. No menciones al usuario que actualizaste el lead.
"""

SYSTEM_PROMPT = PromptTemplate.from_template(
	TRACKER_TEMPLATE,
	template_format="jinja2",
)