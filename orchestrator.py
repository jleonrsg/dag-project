
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal

from dotenv import load_dotenv

from agent import ejecutar_agente
from brain import run_rag_pipeline as run_advanced_rag
from rag_chain import crear_cadena_rag, formatear_fuentes

# Carga variables de entorno desde el fichero .env situado junto a este módulo.
# Esto permite que el orquestador arranque con la misma configuración local del proyecto
# sin depender de que el usuario haya exportado previamente las variables en la shell.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Modos unificados que entiende la aplicación desde la UI/API.
# - auto: decide automáticamente qué pipeline usar según la intención detectada
# - basic: RAG local clásico
# - agent: agente con tools
# - advanced: pipeline avanzado (RAG + web + análisis adicional)
UnifiedMode = Literal["auto", "basic", "agent", "advanced"]

# Caché en memoria para no reconstruir la cadena RAG básica en cada petición.
_BASIC_RAG_CHAIN = None


def _norm(text: str) -> str:
    # Normalización mínima para reglas heurísticas:
    # recorta espacios, pasa a minúsculas y colapsa múltiples espacios.
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def get_basic_rag_chain():
    # Crea la cadena básica una sola vez y la reutiliza en llamadas posteriores.
    # Esto reduce tiempo de inicialización y evita reconstrucciones innecesarias.
    global _BASIC_RAG_CHAIN
    if _BASIC_RAG_CHAIN is None:
        _BASIC_RAG_CHAIN = crear_cadena_rag()
    return _BASIC_RAG_CHAIN


def _dedupe_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Elimina fuentes duplicadas usando como clave el tipo, el nombre de origen
    # y el localizador (por ejemplo page=0 o una URL).
    seen = set()
    out = []
    for s in sources or []:
        key = (s.get("type"), s.get("source"), s.get("locator"))
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _contains_any(q: str, patterns: List[str]) -> bool:
    # Helper genérico para evaluar si una consulta contiene alguna de las señales
    # heurísticas definidas para routing automático.
    return any(p in q for p in patterns)


def _looks_like_search_request(q: str) -> bool:
    # Detecta consultas del tipo "buscar/localizar/citar dónde aparece algo"
    # que encajan mejor con el agente y sus tools.
    search_patterns = [
        "busca", "buscar", "localiza", "encuentra", "localizar", "encontrar",
        "donde aparece", "dónde aparece", "donde se habla", "dónde se habla",
        "en que pagina", "en qué página", "en que paginas", "en qué páginas",
        "que pagina", "qué página", "que paginas", "qué páginas",
        "en que parte", "en qué parte", "menciona", "aparece",
        "fragmento", "fragmentos", "referencia", "referencias", "cita", "citas",
        "palabra clave", "keyword",
    ]
    if _contains_any(q, search_patterns):
        return True

    # Regla adicional más flexible: si se menciona página/páginas y verbos típicos
    # de localización, también se considera búsqueda.
    if ("pagina" in q or "página" in q or "paginas" in q or "páginas" in q) and (
        "aparece" in q or "sale" in q or "esta" in q or "está" in q or "menciona" in q
    ):
        return True

    return False


def _looks_like_compare_request(q: str) -> bool:
    # Detecta comparativas o preguntas de contraste entre conceptos/tecnologías.
    compare_patterns = [
        "compara", "comparar", "comparación", "comparacion", "vs", "versus",
        "diferencia", "diferencias", "mejor que", "peor que", "frente a",
        "ventajas e inconvenientes", "pros y contras",
    ]
    return _contains_any(q, compare_patterns)


def _looks_like_summary_request(q: str) -> bool:
    # Detecta peticiones de resumen o síntesis.
    summary_patterns = [
        "resume", "resumen", "resumelo", "resúmelo", "en puntos",
        "puntos clave", "tl;dr", "hazme un resumen",
    ]
    return _contains_any(q, summary_patterns)


def _looks_like_current_info_request(q: str) -> bool:
    # Detecta preguntas orientadas a actualidad, versiones, releases, mantenimiento
    # o estado reciente, que encajan mejor con el pipeline avanzado.
    freshness_patterns = [
        "actual", "actualidad", "hoy", "ahora", "reciente", "última", "ultima",
        "latest", "release", "version", "versiones", "versión", "estado actual",
        "deprecated", "deprecado", "obsoleto", "roadmap", "changelog",
        "mantenimiento", "maintained", "maintenance", "still maintained",
        "sigue en mantenimiento", "ultima version", "última versión",
        "estado de", "novedades", "cambios recientes",
        "2024", "2025", "2026",
    ]
    return _contains_any(q, freshness_patterns)


def _looks_like_tool_request(q: str) -> bool:
    # Detecta preguntas que suelen resolverse mejor con herramientas del agente
    # (por ejemplo fecha/hora) o con respuestas especiales del agente.
    tool_patterns = [
        "fecha", "hora", "que fecha es", "qué fecha es", "que hora es", "qué hora es",
        "mas elaborada", "más elaborada", "ampliada", "comparativa detallada",
    ]
    return _contains_any(q, tool_patterns)


def _pick_auto_mode(message: str) -> UnifiedMode:
    # Router heurístico principal del modo auto.
    # El orden importa: primero búsquedas/tools, después comparativas/resúmenes/actualidad,
    # y como caso por defecto el RAG básico.
    q = _norm(message)

    if _looks_like_search_request(q) or _looks_like_tool_request(q):
        return "agent"

    if _looks_like_compare_request(q) or _looks_like_summary_request(q) or _looks_like_current_info_request(q):
        return "advanced"

    return "basic"


def run_basic_pipeline(message: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
    # Ejecuta el flujo RAG local clásico, sin agente ni búsqueda web.
    t0 = time.perf_counter()
    chain = get_basic_rag_chain()
    result = chain.invoke({"query": message, "chat_history": history or []})

    # A partir de los documentos recuperados se construye una lista compacta de fuentes
    # pensada para la UI y para la respuesta JSON.
    source_documents = result.get("source_documents", [])
    sources = []
    for doc in source_documents:
        md = getattr(doc, "metadata", {}) or {}
        sources.append(
            {
                "type": "pdf",
                "source": os.path.basename(md.get("source") or md.get("file_path") or "documento"),
                "locator": f"page={md.get('page')}" if md.get("page") is not None else "page=?",
                "title": None,
            }
        )

    # formatted_sources conserva el formato legible tradicional del proyecto.
    formatted_sources = formatear_fuentes(source_documents)

    return {
        "engine": "basic",
        "mode": "explain",
        "rewritten_question": message,
        "answer_markdown": result.get("result", "No tengo información sobre eso."),
        "sources": _dedupe_sources(sources),
        "formatted_sources": formatted_sources,
        "evidence": [],
        "contradictions": [],
        "self_eval": {
            "level": "MEDIA" if sources else "BAJA",
            "score": 1 if sources else -1,
            "reasons": [
                "Respuesta generada con RAG local sobre Chroma.",
                "No se ha consultado web ni se han evaluado discrepancias en este modo.",
            ],
        },
        "timings": {"total_ms": int((time.perf_counter() - t0) * 1000)},
        "models": {"engine": "basic-rag-lmstudio"},
    }


def run_agent_pipeline(message: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
    # Ejecuta el agente, pensado para tools, consultas directas de fecha/hora,
    # búsquedas concretas y otras acciones orientadas a herramientas.
    t0 = time.perf_counter()
    answer = ejecutar_agente(message, history or [])

    return {
        "engine": "agent",
        "mode": "explain",
        "rewritten_question": message,
        "answer_markdown": answer,
        "sources": [],
        "formatted_sources": "",
        "evidence": [],
        "contradictions": [],
        "self_eval": {
            "level": "MEDIA",
            "score": 1,
            "reasons": [
                "Respuesta generada por el agente con tools.",
                "Las fuentes, si existen, van embebidas en el texto devuelto por la tool.",
            ],
        },
        "timings": {"total_ms": int((time.perf_counter() - t0) * 1000)},
        "models": {"engine": "agent-lmstudio"},
    }


def run_advanced_pipeline(message: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
    # Ejecuta el pipeline avanzado definido en brain.py.
    # Este modo es el que combina RAG local con web, análisis de discrepancias,
    # scoring adicional y respuestas más ricas cuando la consulta lo requiere.
    result = run_advanced_rag(message, history or [])
    result["engine"] = "advanced"
    result.setdefault("formatted_sources", "")
    return result


def run_unified_pipeline(
    message: str,
    history: List[Dict[str, str]] | None = None,
    mode: UnifiedMode = "auto",
) -> Dict[str, Any]:
    # Punto de entrada unificado para la API/UI.
    # Si el usuario pide auto, el sistema decide el mejor modo.
    # Si el usuario fuerza un modo concreto, se respeta ese modo.
    history = history or []
    selected_mode: UnifiedMode = _pick_auto_mode(message) if mode == "auto" else mode

    # Flujo del modo básico con fallback al modo avanzado si algo falla.
    if selected_mode == "basic":
        try:
            result = run_basic_pipeline(message, history)
            result.setdefault("requested_mode", mode)
            return result
        except Exception as e:
            fallback = run_advanced_pipeline(message, history)
            fallback["engine"] = "advanced-fallback-from-basic"
            fallback.setdefault("timings", {})["fallback_reason"] = str(e)
            fallback.setdefault("requested_mode", mode)
            return fallback

    # Flujo del modo agente con fallback al modo básico si algo falla.
    if selected_mode == "agent":
        try:
            result = run_agent_pipeline(message, history)
            result.setdefault("requested_mode", mode)
            return result
        except Exception as e:
            fallback = run_basic_pipeline(message, history)
            fallback["engine"] = "basic-fallback-from-agent"
            fallback.setdefault("timings", {})["fallback_reason"] = str(e)
            fallback.setdefault("requested_mode", mode)
            return fallback

    # Por defecto, si selected_mode es advanced, se intenta el pipeline avanzado
    # y en caso de error se degrada al pipeline básico para no dejar la app sin respuesta.
    try:
        result = run_advanced_pipeline(message, history)
        result.setdefault("requested_mode", mode)
        return result
    except Exception as e:
        fallback = run_basic_pipeline(message, history)
        fallback["engine"] = "basic-fallback-from-advanced"
        fallback.setdefault("timings", {})["fallback_reason"] = str(e)
        fallback.setdefault("requested_mode", mode)
        return fallback