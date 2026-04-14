
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_openai import ChatOpenAI

from rag_chain import crear_cadena_rag, formatear_fuentes

# Carga las variables de entorno del proyecto desde el fichero .env situado junto a este script.
# Esto permite configurar el modelo local, temperatura, número máximo de iteraciones, etc.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Configuración principal del agente documental.
# Se usan valores por defecto para que el script pueda ejecutarse incluso si alguna variable no está definida.
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "mistral-7b-instruct-v0.3")
AGENT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.1"))
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "3"))

# Caché interna de la cadena RAG.
# Se inicializa perezosamente la primera vez que se necesita para no recrearla en cada llamada.
_RAG_CHAIN = None


# Construye el LLM que usa el agente para planificar acciones.
# En este proyecto se conecta a LM Studio mediante la interfaz compatible con OpenAI.
def crear_llm_agente() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=LM_STUDIO_URL,
        api_key="lm-studio",
        model=LM_STUDIO_MODEL,
        temperature=AGENT_TEMPERATURE,
    )


# Devuelve la cadena RAG compartida por las herramientas del agente.
# Se reutiliza una sola instancia para evitar coste extra de inicialización.
def get_rag_chain():
    global _RAG_CHAIN
    if _RAG_CHAIN is None:
        _RAG_CHAIN = crear_cadena_rag()
    return _RAG_CHAIN


# Elimina documentos fuente duplicados según (ruta, página).
# Esto evita repetir varias veces la misma fuente en la respuesta al usuario.
def _dedupe_source_documents(source_documents: List[Any]) -> List[Any]:
    seen = set()
    deduped = []
    for doc in source_documents or []:
        md = getattr(doc, "metadata", {}) or {}
        source = md.get("source") or md.get("file_path") or "documento"
        page = md.get("page")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(doc)
    return deduped


# Convierte el resultado bruto de la cadena RAG en una respuesta de texto final
# acompañada de las fuentes formateadas para mostrarlas al usuario.
def _respuesta_con_fuentes(resultado: Dict[str, Any]) -> str:
    respuesta = (resultado.get("result") or "No tengo información sobre eso.").strip()
    docs = _dedupe_source_documents(resultado.get("source_documents", []))
    fuentes = formatear_fuentes(docs)
    return f"{respuesta}\n\nFuentes:\n{fuentes}"


# Heurística sencilla para decidir si una observación/herramienta ha producido
# una salida mínimamente útil y no un error o una respuesta vacía.
def _es_respuesta_util(texto: str) -> bool:
    t = (texto or "").strip().lower()
    if not t:
        return False
    if "error ejecutando la herramienta" in t:
        return False
    if "no se obtuvo respuesta" in t:
        return False
    if len(t) < 25:
        return False
    return True


@tool
# Tool básica del agente: consulta únicamente la base documental local indexada.
# Es la opción apropiada cuando se quiere responder con el corpus cargado en Chroma.
def consultar_documentos(pregunta: str) -> str:
    """Consulta la base documental local indexada en Chroma y responde solo con información de esos documentos."""
    cadena = get_rag_chain()
    resultado = cadena.invoke({"query": pregunta, "chat_history": []})
    return _respuesta_con_fuentes(resultado)


@tool
# Tool utilitaria para devolver la fecha y hora local del sistema en español.
# Se usa mapeo manual de días y meses para no depender de la locale del sistema operativo.
def obtener_fecha_actual(dummy: str = "") -> str:
    """Devuelve la fecha y hora actual del sistema local en español."""
    now = datetime.now()

    dias = [
        "lunes",
        "martes",
        "miércoles",
        "jueves",
        "viernes",
        "sábado",
        "domingo",
    ]
    meses = {
        1: "enero",
        2: "febrero",
        3: "marzo",
        4: "abril",
        5: "mayo",
        6: "junio",
        7: "julio",
        8: "agosto",
        9: "septiembre",
        10: "octubre",
        11: "noviembre",
        12: "diciembre",
    }

    dia_semana = dias[now.weekday()]
    mes = meses[now.month]

    return f"{dia_semana}, {now.day:02d} de {mes} de {now.year} - {now:%H:%M}"


@tool
# Tool enfocada a búsquedas de términos concretos dentro de los fragmentos recuperados.
# No intenta responder de forma elaborada; devuelve documentos candidatos y un pequeño fragmento orientativo.
def buscar_palabra_clave(termino: str) -> str:
    """Busca una palabra o expresión dentro de los fragmentos recuperados y devuelve qué documentos parecen relevantes."""
    cadena = get_rag_chain()
    resultado = cadena.invoke({"query": termino, "chat_history": []})
    docs = _dedupe_source_documents(resultado.get("source_documents", []))
    if not docs:
        return "No se han recuperado documentos relacionados con ese término."

    hits = []
    termino_norm = termino.lower().strip()
    for doc in docs:
        md = doc.metadata or {}
        source = os.path.basename(md.get("source") or md.get("file_path") or "documento")
        page = md.get("page")
        text = (doc.page_content or "").strip().replace("\n", " ")
        snippet = text[:220] + ("..." if len(text) > 220 else "")
        score = "contiene el término" if termino_norm and termino_norm in text.lower() else "relacionado con el término"
        page_txt = f", página {page}" if page is not None else ""
        hits.append(f"- {source}{page_txt}: {score}. Fragmento: {snippet}")

    return "\n".join(hits)


@tool
# Tool avanzada opcional que delega en brain.py cuando esa capa está disponible.
# Permite reutilizar el pipeline ampliado sin romper el agente simple si el módulo avanzado falla o no existe.
def consultar_documentos_avanzado(pregunta: str) -> str:
    """Usa la versión ampliada del proyecto si brain.py está disponible; útil para respuestas con más orquestación interna."""
    try:
        from brain import run_rag_pipeline
    except Exception:
        return "La versión avanzada no está disponible en este entorno. Usa consultar_documentos."

    result = run_rag_pipeline(pregunta, history=[])
    answer = (
        result.get("answer_markdown")
        or result.get("answer_md")
        or result.get("answer")
        or "No se obtuvo respuesta."
    ).strip()
    return answer


# Registro centralizado de herramientas disponibles para el planificador.
# La clave del diccionario es el nombre que el modelo debe devolver como acción.
TOOLS = {
    "consultar_documentos": consultar_documentos,
    "obtener_fecha_actual": obtener_fecha_actual,
    "buscar_palabra_clave": buscar_palabra_clave,
    "consultar_documentos_avanzado": consultar_documentos_avanzado,
}

# Descripción textual que se inserta en el prompt del planificador para explicarle
# qué herramientas existen y en qué situaciones conviene usar cada una.
TOOLS_DESC = """
Herramientas disponibles:
- consultar_documentos(pregunta): para responder usando solo los documentos indexados.
- buscar_palabra_clave(termino): para localizar términos concretos o listar fragmentos relevantes.
- obtener_fecha_actual(dummy): para fecha y hora actual.
- consultar_documentos_avanzado(pregunta): para una respuesta más elaborada usando la versión avanzada.
""".strip()


# Convierte el historial reciente en un bloque compacto de texto legible para el LLM.
# Solo conserva los últimos turnos relevantes para no inflar innecesariamente el prompt.
def _format_history(chat_history: List[Dict[str, Any]]) -> str:
    if not chat_history:
        return "Sin historial previo."

    lines: List[str] = []
    for item in chat_history[-6:]:
        role = str(item.get("role", "user")).strip().lower()
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        prefix = "Usuario" if role == "user" else "Asistente"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines) if lines else "Sin historial previo."


# Intenta extraer un JSON válido de la salida del modelo.
# Soporta tanto JSON puro como salidas envueltas en bloques ```json ... ```.
def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        import json
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            import json
            return json.loads(candidate)
        except Exception:
            pass

    raise ValueError(f"No se pudo extraer JSON válido del modelo: {text[:500]}")


# Prompt del planificador del agente.
# Su misión es obligar al modelo a decidir el siguiente paso como una acción estructurada en JSON,
# evitando texto libre para facilitar el parseo y la ejecución automática.
def _planner_prompt(question: str, history_text: str, scratchpad: str) -> str:
    return f"""
Eres un agente documental que responde en español.
Debes decidir la siguiente acción usando SOLO un JSON válido, sin markdown y sin texto adicional.

{TOOLS_DESC}

Reglas:
- Para preguntas sobre el contenido de documentos, usa "consultar_documentos".
- Para buscar términos concretos, usa "buscar_palabra_clave".
- Para fecha y hora, usa "obtener_fecha_actual".
- Usa "consultar_documentos_avanzado" solo si el usuario pide una respuesta más elaborada, comparativa o ampliada.
- Si ya tienes suficiente información para contestar, usa action="final".
- Si la respuesta no está en los documentos, indícalo claramente.
- No inventes información.
- No repitas la misma acción más de una vez si la observación ya responde a la pregunta.
- Devuelve SIEMPRE un JSON con estas claves exactas:
  - thought: string corto
  - action: una de ["consultar_documentos","buscar_palabra_clave","obtener_fecha_actual","consultar_documentos_avanzado","final"]
  - action_input: string
  - final_answer: string

Historial reciente:
{history_text}

Traza de trabajo anterior:
{scratchpad if scratchpad.strip() else "Sin pasos previos."}

Pregunta del usuario:
{question}

Ejemplos válidos:
{{"thought":"Necesito consultar los documentos","action":"consultar_documentos","action_input":"¿Qué es Flume?","final_answer":""}}
{{"thought":"Ya tengo la información necesaria","action":"final","action_input":"","final_answer":"Apache Flume es ..."}}

Responde ahora SOLO con el JSON.
""".strip()


# Estrategia de respaldo cuando el LLM no devuelve un JSON válido o propone una acción incorrecta.
# Utiliza reglas sencillas por palabras clave para mantener el agente operativo.
def _fallback_action(question: str) -> tuple[str, str]:
    q = question.lower()
    if any(x in q for x in ["fecha", "hora", "today", "date", "time", "hoy"]):
        return "obtener_fecha_actual", ""
    if any(x in q for x in ["busca", "buscar", "palabra", "keyword", "término", "termino"]):
        return "buscar_palabra_clave", question
    if any(x in q for x in ["más elaborada", "mas elaborada", "compar", "ampliad", "detallad"]):
        return "consultar_documentos_avanzado", question
    return "consultar_documentos", question


# Bucle principal del agente.
# 1) Pide al LLM un plan en JSON.
# 2) Ejecuta la herramienta indicada.
# 3) Decide si ya puede devolver la observación o si necesita otro paso.
# 4) Si algo falla, aplica heurísticas de fallback para no bloquear la ejecución.
def ejecutar_agente(question: str, history: List[Dict[str, Any]]) -> str:
    llm = crear_llm_agente()
    history_text = _format_history(history)
    scratchpad = ""
    last_action: Optional[str] = None
    last_action_input: Optional[str] = None
    last_observation: Optional[str] = None

    print("\n> Iniciando agente...\n")

    for step in range(1, AGENT_MAX_ITERATIONS + 1):
        prompt = _planner_prompt(question, history_text, scratchpad)
        raw = llm.invoke(prompt)
        content = getattr(raw, "content", str(raw))

        print(f"[Paso {step}] Salida bruta del planificador:\n{content}\n")

        try:
            plan = _extract_json(content)
            action = str(plan.get("action", "")).strip()
            action_input = str(plan.get("action_input", "")).strip()
            final_answer = str(plan.get("final_answer", "")).strip()
            thought = str(plan.get("thought", "")).strip()
        except Exception as e:
            print(f"[Paso {step}] No se pudo parsear JSON. Se aplica fallback. Motivo: {e}")
            action, action_input = _fallback_action(question)
            final_answer = ""
            thought = "Fallback por parseo"

        # Si el planificador decide que ya tiene respuesta final, se devuelve directamente.
        # Si no trae texto final útil, se intenta reutilizar la última observación válida.
        if action == "final":
            return final_answer or (last_observation if _es_respuesta_util(last_observation or "") else "No tengo información sobre eso.")

        # Protección frente a nombres de acción no contemplados en el registro de tools.
        if action not in TOOLS:
            print(f"[Paso {step}] Acción inválida '{action}'. Se aplica fallback.")
            action, action_input = _fallback_action(question)

        # Evita bucles triviales del estilo "misma acción + misma entrada" si la última observación ya era válida.
        if action == last_action and action_input == last_action_input and _es_respuesta_util(last_observation or ""):
            print(f"[Paso {step}] Acción repetida detectada. Se devuelve la última observación útil.\n")
            return last_observation or "No tengo información sobre eso."

        print(f"[Paso {step}] Thought: {thought}")
        print(f"[Paso {step}] Action: {action}")
        print(f"[Paso {step}] Action Input: {action_input}\n")

        try:
            observation = TOOLS[action].invoke(action_input)
        except Exception as e:
            observation = f"Error ejecutando la herramienta {action}: {e}"

        print(f"[Paso {step}] Observation:\n{observation}\n")

        # Atajo pragmático: si una herramienta ya devuelve algo suficientemente útil,
        # el agente no fuerza más iteraciones y responde directamente.
        if _es_respuesta_util(observation):
            if action in {"consultar_documentos", "consultar_documentos_avanzado", "obtener_fecha_actual"}:
                return observation
            if action == "buscar_palabra_clave" and step >= 1:
                return observation

        # Scratchpad acumulado con la traza de razonamiento operacional del agente.
        # Se inyecta en el siguiente prompt para que el modelo sepa qué pasos se han intentado ya.
        scratchpad += (
            f"Paso {step}\n"
            f"Thought: {thought}\n"
            f"Action: {action}\n"
            f"Action Input: {action_input}\n"
            f"Observation: {observation}\n\n"
        )
        last_action = action
        last_action_input = action_input
        last_observation = observation

    # Si se agotan las iteraciones, se intenta devolver la mejor observación acumulada.
    # Como último recurso, se hace una consulta documental simple.
    if _es_respuesta_util(last_observation or ""):
        return last_observation or "No tengo información sobre eso."
    return consultar_documentos.invoke(question)


# Modo interactivo de terminal para pruebas manuales del agente.
# Mantiene un historial local simple para simular conversación multi-turno.
if __name__ == "__main__":
    history: List[Dict[str, Any]] = []

    while True:
        pregunta = input("\nTú: ").strip()
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break

        output = ejecutar_agente(pregunta, history)
        print(f"\nAsistente: {output}")

        history.append({"role": "user", "content": pregunta})
        history.append({"role": "assistant", "content": output})