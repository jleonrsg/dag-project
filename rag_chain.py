import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI

from device_utils import pick_embed_device

# Cargamos variables de entorno desde el fichero .env situado junto a este script.
# Esto permite parametrizar el modelo, la base vectorial y otros ajustes sin tocar código.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Ruta de la base Chroma persistida en disco.
# Se intenta leer primero DB_PATH y, si no existe, CHROMA_DIR.
DB_PATH = os.getenv("DB_PATH", os.getenv("CHROMA_DIR", "./chroma_db"))

# Configuración del endpoint local de LM Studio.
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1")
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL", "mistral-7b-instruct-v0.3")

# Modelo de embeddings utilizado para indexación y recuperación semántica.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Temperatura baja para mantener respuestas más estables y menos creativas en RAG.
RAG_TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.2"))

# Número de fragmentos recuperados desde Chroma en cada consulta.
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))

# Prompt principal de respuesta.
# Obliga a:
# - responder en español
# - usar solo el contexto recuperado
# - devolver literalmente el fallback cuando no haya base suficiente
PROMPT_TEMPLATE = """
Eres un asistente experto en documentación técnica.
Responde siempre en español.
Usa ÚNICAMENTE el siguiente contexto para responder.
Si la respuesta no está en el contexto, di exactamente: "No tengo información sobre eso."

Historial reciente:
{chat_history}

Contexto:
{context}

Pregunta: {input}
Respuesta:
""".strip()

# Prompt auxiliar para reescribir preguntas dependientes del historial.
# Su función es convertir follow-ups del tipo "¿y para qué sirve?" en preguntas
# autosuficientes antes de lanzar el retrieval.
REWRITE_PROMPT_TEMPLATE = """
Dada una conversación previa y una nueva pregunta del usuario, reescribe la nueva pregunta
para que sea autosuficiente y explícita, manteniendo exactamente la intención original.

Reglas:
- Responde SIEMPRE en español.
- NO contestes la pregunta.
- SOLO devuelve la pregunta reescrita.
- Si la pregunta ya es autosuficiente, devuélvela tal cual.
- Si la nueva pregunta depende del historial, incorpora la entidad o tema principal.
- No inventes información que no esté en el historial.

Historial reciente:
{chat_history}

Pregunta actual:
{input}

Pregunta reescrita:
""".strip()


class RetrievalQAWithHistory:
    # Esta clase encapsula el flujo completo del RAG con soporte para historial:
    # 1) decide si la pregunta actual necesita reescritura contextual
    # 2) recupera documentos relevantes con la pregunta final
    # 3) genera la respuesta con el prompt principal
    # 4) devuelve también los documentos fuente y la pregunta reescrita
    def __init__(self, retriever, answer_chain, llm):
        self.retriever = retriever
        self.answer_chain = answer_chain
        self.llm = llm
        self.rewrite_prompt = PromptTemplate(
            input_variables=["chat_history", "input"],
            template=REWRITE_PROMPT_TEMPLATE,
        )

    @staticmethod
    def _format_history(chat_history: List[Dict[str, str]] | None) -> str:
        # Convierte el historial estructurado en texto plano corto para incluirlo
        # tanto en la reescritura como en el prompt de respuesta.
        if not chat_history:
            return "Sin historial previo."

        lines: List[str] = []
        for item in chat_history[-6:]:
            role = (item.get("role") or "user").strip().lower()
            content = (item.get("content") or "").strip()
            if not content:
                continue
            prefix = "Usuario" if role == "user" else "Asistente"
            lines.append(f"{prefix}: {content}")

        return "\n".join(lines) if lines else "Sin historial previo."

    @staticmethod
    def _looks_like_followup(question: str) -> bool:
        # Heurística ligera para detectar preguntas dependientes del turno anterior.
        # Se usa para evitar reescribir todas las preguntas indiscriminadamente.
        q = (question or "").strip().lower()
        if not q:
            return False

        followup_starts = [
            "y ",
            "e ",
            "and ",
            "tambien ",
            "también ",
            "entonces ",
            "ahora ",
            "pero ",
        ]
        followup_contains = [
            "y para qué",
            "y para que",
            "y cómo",
            "y como",
            "y cuál",
            "y cual",
            "y dónde",
            "y donde",
            "y cuándo",
            "y cuando",
            "y qué",
            "y que",
            "¿y ",
            "? y ",
        ]

        short_question = len(q) <= 60
        return short_question and (
            any(q.startswith(x) for x in followup_starts)
            or any(x in q for x in followup_contains)
            or q in {"y?", "¿y?", "y ahora?", "¿y ahora?"}
        )

    def _rewrite_question(self, question: str, chat_history: List[Dict[str, str]] | None) -> str:
        # Si la pregunta actual depende del contexto previo, aquí se genera una
        # versión autosuficiente para mejorar la recuperación documental.
        history_text = self._format_history(chat_history)

        # Si no hay historial, o la pregunta ya parece autosuficiente, no tocamos nada.
        if not chat_history or not self._looks_like_followup(question):
            return question

        try:
            prompt_value = self.rewrite_prompt.format(
                chat_history=history_text,
                input=question,
            )
            rewritten = self.llm.invoke(prompt_value)
            rewritten_text = getattr(rewritten, "content", str(rewritten)).strip()

            if not rewritten_text:
                return question

            # Saneado mínimo por si el modelo devuelve comillas o prefijos raros.
            rewritten_text = rewritten_text.strip().strip('"').strip("'")
            rewritten_text = rewritten_text.replace("\n", " ").strip()

            # Evitar casos en los que el modelo responda con algo demasiado largo o claramente no sea una pregunta reescrita.
            if len(rewritten_text) > 300:
                return question

            return rewritten_text or question
        except Exception:
            # Ante cualquier fallo, se preserva la pregunta original para no romper el flujo.
            return question

    def invoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        # Punto de entrada principal de la cadena:
        # - lee la consulta y el historial
        # - reescribe si procede
        # - recupera documentos
        # - ejecuta la cadena de respuesta
        question = (inputs.get("query") or inputs.get("question") or inputs.get("input") or "").strip()
        chat_history = inputs.get("chat_history") or []

        if not question:
            return {"result": "No tengo información sobre eso.", "source_documents": []}

        rewritten_question = self._rewrite_question(question, chat_history)
        history_text = self._format_history(chat_history)

        try:
            source_documents = self.retriever.invoke(rewritten_question)
        except Exception:
            # Si falla la recuperación, devolvemos lista vacía para que el sistema
            # siga respondiendo de forma controlada en lugar de romperse.
            source_documents = []

        payload = {
            "input": rewritten_question,
            "chat_history": history_text,
            "context": source_documents,
        }

        raw = self.answer_chain.invoke(payload)
        answer = raw if isinstance(raw, str) else str(raw)

        return {
            "result": answer or "No tengo información sobre eso.",
            "source_documents": source_documents,
            "rewritten_question": rewritten_question,
        }


def crear_embeddings() -> HuggingFaceEmbeddings:
    # Crea el modelo de embeddings usando el dispositivo detectado dinámicamente
    # (CPU / CUDA) por la utilidad compartida del proyecto.
    device = pick_embed_device()
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": False},
    )


def crear_llm() -> ChatOpenAI:
    # Cliente LangChain conectado a LM Studio mediante su API compatible con OpenAI.
    return ChatOpenAI(
        base_url=LM_STUDIO_URL,
        api_key="lm-studio",
        model=LM_STUDIO_MODEL,
        temperature=RAG_TEMPERATURE,
    )


def crear_prompt() -> PromptTemplate:
    # Construye el prompt principal que usa la cadena de respuesta.
    return PromptTemplate(
        input_variables=["context", "input", "chat_history"],
        template=PROMPT_TEMPLATE,
    )


def crear_cadena_rag() -> RetrievalQAWithHistory:
    # Ensambla todos los componentes del RAG:
    # embeddings -> vectorstore Chroma -> retriever -> LLM -> prompt -> cadena final
    embeddings = crear_embeddings()
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": RETRIEVER_K})
    llm = crear_llm()
    prompt = crear_prompt()

    answer_chain = create_stuff_documents_chain(llm, prompt)

    return RetrievalQAWithHistory(
        retriever=retriever,
        answer_chain=answer_chain,
        llm=llm,
    )


def formatear_fuentes(source_documents: List[Any]) -> str:
    # Función utilitaria para representar de forma legible las fuentes recuperadas
    # en pruebas por terminal o depuración local.
    if not source_documents:
        return "Sin fuentes recuperadas."

    partes = []
    vistos = set()
    for i, doc in enumerate(source_documents, start=1):
        md = getattr(doc, "metadata", {}) or {}
        source = os.path.basename(md.get("source") or md.get("file_path") or "documento")
        page = md.get("page")
        key = (source, page)
        if key in vistos:
            continue
        vistos.add(key)
        page_txt = f", página {page}" if page is not None else ""
        partes.append(f"[{len(partes)+1}] {source}{page_txt}")
    return "\n".join(partes)


if __name__ == "__main__":
    # Bloque de prueba manual por terminal para validar rápidamente el comportamiento
    # del RAG sin necesidad de levantar toda la interfaz web.
    cadena = crear_cadena_rag()
    historial: List[Dict[str, str]] = []

    while True:
        pregunta = input("\nPregunta (o 'salir'): ").strip()
        if pregunta.lower() in {"salir", "exit", "quit"}:
            break

        resultado = cadena.invoke({"query": pregunta, "chat_history": historial})

        print("\nPregunta reescrita:\n")
        print(resultado.get("rewritten_question", pregunta))
        print("\nRespuesta:\n")
        print(resultado["result"])
        print("\nFuentes:\n")
        print(formatear_fuentes(resultado.get("source_documents", [])))

        historial.append({"role": "user", "content": pregunta})
        historial.append({"role": "assistant", "content": resultado["result"]})