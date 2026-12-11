import logging

logger = logging.getLogger(__name__)


def capture_node_error(node_name: str, error: Exception) -> dict[str, str]:
    logger.exception("Error en el nodo %s.", node_name)
    return {"error": str(error) or type(error).__name__}
