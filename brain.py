"""Core RAG pipeline (directed) for a Technical Big Data / IA Assistant."""

from __future__ import annotations

import datetime as _dt
import os
import re
import time
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from device_utils import pick_embed_device

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Modos funcionales internos del pipeline RAG.
# - compare: comparación estructurada
# - explain: explicación/definición
# - summary: resumen breve
Mode = Literal["compare", "explain", "summary"]


@dataclass
# Representa una evidencia normalizada que luego viaja hasta la UI y el bloque
# final de respuesta. Se usa tanto para documentos locales como para web.
class EvidenceItem:
    source_type: Literal["pdf", "web"]
    source_id: str
    locator: str
    snippet: str
    retrieved_at: str
    extra: Dict[str, Any]


@dataclass
# Estructura común para reflejar discrepancias detectadas entre fuentes locales
# y fuentes web, especialmente en temas de versiones o estado actual.
class ContradictionItem:
    topic: str
    pdf_claim: str
    pdf_citation: str
    web_claim: str
    web_citation: str
    assessment: str
    recommendation: str


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().replace(microsecond=0).isoformat()


def _safe_trim(text: str, max_chars: int = 700) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1] + "…"


def _norm(s: str) -> str:
    s = (s or "").lower()
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9][a-z0-9._+-]{1,}", _norm(text))


def _content_words(text: str) -> List[str]:
    stop = {
        "que", "qué", "como", "cómo", "cual", "cuál", "de", "del", "la", "el", "los", "las",
        "y", "o", "en", "con", "por", "para", "sobre", "from", "what", "how", "latest",
        "release", "version", "actual", "current", "official", "documentation", "documentacion",
        "estado", "ultima", "última", "sigue", "mantenimiento", "deprecated", "deprecado",
    }
    toks = _tokenize(text)
    return [t for t in toks if t not in stop and len(t) > 2]


def _entity_token_hits(text: str, entity_tokens: List[str], *, limit: int = 4) -> int:
    hay = _norm(text)
    hits = 0
    for t in entity_tokens[:limit]:
        if t and t in hay:
            hits += 1
    return hits


def _is_entity_coherent_text(text: str, entity: str, entity_tokens: List[str]) -> bool:
    hay = _norm(text)
    clean_tokens = [t for t in entity_tokens if len(t) > 2]
    if not entity and not clean_tokens:
        return True
    if entity and entity in hay:
        return True
    token_hits = _entity_token_hits(hay, clean_tokens, limit=max(4, len(clean_tokens)))
    return token_hits >= min(2, len(clean_tokens)) if clean_tokens else False


# Configuración centralizada de modelos y almacenamiento.
# Se carga desde .env para mantener el proyecto portable y fácil de revisar.
LM_STUDIO_URL = (os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1") or "").strip()
LM_STUDIO_MODEL = (os.getenv("LM_STUDIO_MODEL", "mistral-7b-instruct-v0.3") or "").strip()
EMBED_MODEL = (os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2") or "").strip()
CHROMA_DIR = (os.getenv("CHROMA_DIR", "./chroma_db") or "").strip()

# Cliente LLM apuntando a LM Studio mediante interfaz compatible con OpenAI.
llm = ChatOpenAI(
    base_url=LM_STUDIO_URL,
    api_key="lm-studio",
    model=LM_STUDIO_MODEL,
    temperature=float((os.getenv("RAG_TEMPERATURE", "0.2") or "0.2").strip()),
)
# Modelo de embeddings local para indexación/recuperación semántica.
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": pick_embed_device()},
    encode_kwargs={"normalize_embeddings": False},
)
# Vectorstore persistente donde ya está cargado el corpus documental.
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


# Recuperador semántico base sobre Chroma.
def _get_retriever(k: int = 6):
    return vectorstore.as_retriever(search_kwargs={"k": k})


# Reescribe preguntas dependientes del contexto conversacional para mejorar
# la recuperación documental. No pretende ser memoria universal, sino ayudar
# a resolver referencias del tipo "y eso", "y en ese caso", etc.
def rewrite_question(history: List[Dict[str, str]], user_question: str) -> Tuple[str, Dict[str, Any]]:
    t0 = time.perf_counter()
    q = (user_question or "").strip()
    if len(q) < 3:
        return q, {"rewrite_ms": int((time.perf_counter() - t0) * 1000), "used_llm": False}

    needs = bool(
        re.search(
            r"\b(eso|esto|aquello|lo anterior|lo de antes|y eso|y esto|en ese caso|ahi|ahí|alli|allí)\b",
            q,
            re.I,
        )
    )
    if (not needs) or (not history):
        return q, {"rewrite_ms": int((time.perf_counter() - t0) * 1000), "used_llm": False}

    last_turns = history[-8:]
    chat = []
    for m in last_turns:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        chat.append(HumanMessage(content=content) if role == "user" else AIMessage(content=content))

    sys = (
        "Eres un asistente que reescribe preguntas en español. "
        "Convierte una pregunta dependiente del contexto en una pregunta autocontenida y clara. "
        "NO inventes información; usa SOLO lo dicho en el historial."
    )
    prompt = (
        f"{sys}\n\n"
        "Historial (últimos mensajes):\n"
        + "\n".join([f"- {m.type.upper()}: {m.content}" for m in chat])
        + "\n\n"
        f"Pregunta original: {q}\n"
        "Devuelve SOLO la pregunta reescrita, sin comillas ni explicaciones."
    )

    rewritten = (llm.invoke(prompt).content or "").strip()
    rewritten = re.sub(r"^\s*['\"]|['\"]\s*$", "", rewritten)

    if re.search(r"\bejemplo\b", q, re.I) and not re.search(r"\bejemplo\b", rewritten, re.I):
        rewritten = rewritten.rstrip(" .?") + ". Pon un ejemplo."

    return rewritten, {"rewrite_ms": int((time.perf_counter() - t0) * 1000), "used_llm": True}


_VERSION_RE = re.compile(r"\b(v?\d+\.\d+(?:\.\d+)?(?:-(?:alpha|beta|rc)\d*)?)\b", re.I)
_VERSION_CONTEXT_HINTS = [
    "version", "versión", "release", "releases", "release notes", "latest",
    "current", "stable", "ga", "download", "tag", "tagged", "product-version",
]
_VERSION_NEGATIVE_HINTS = [
    "ubuntu", "debian", "centos", "fedora", "redhat", "red hat", "windows",
    "macos", "os x", "kernel", "docker", "kubernetes", "helm", "python", "java",
    "node", "npm", "maven", "gradle", "hadoop", "spark", "scala", "airflow",
]


# Extrae versiones con regex simple. Esta función sirve como apoyo rápido,
# mientras que la selección final de versiones se hace de forma más contextual.
def _extract_versions(text: str) -> List[str]:
    if not text:
        return []
    t = text.lower()
    out: List[str] = []
    seen = set()
    for raw in _VERSION_RE.findall(t):
        v = raw.lower().lstrip("v")
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _version_key(v: str):
    v = (v or "").lower().strip()
    base, suffix = (v.split("-", 1) + [""])[:2]
    parts = base.split(".")
    nums = []
    for p in parts:
        try:
            nums.append(int(p))
        except Exception:
            nums.append(0)
    while len(nums) < 3:
        nums.append(0)
    rank = 3
    if suffix.startswith("alpha"):
        rank = 0
    elif suffix.startswith("beta"):
        rank = 1
    elif suffix.startswith("rc"):
        rank = 2
    return (nums[0], nums[1], nums[2], rank)


def _best_version(versions: List[str]) -> str:
    if not versions:
        return ""
    return sorted(versions, key=_version_key, reverse=True)[0]


def _extract_iso_like_dates(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", text)


def _url_domain(url: str) -> str:
    u = re.sub(r"^https?://", "", (url or "").lower()).strip()
    return u.split("/")[0] if u else ""


def _domain_labels(domain: str) -> List[str]:
    return [p for p in domain.split(".") if p]


def _source_trust_tier(url: str, entity: str = "", entity_tokens: List[str] | None = None) -> str:
    entity_tokens = entity_tokens or []
    domain = _url_domain(url)
    if not domain:
        return "other"

    labels = _domain_labels(domain)
    entity_norm = _norm(entity)
    token_hits = sum(1 for t in entity_tokens if t and t in domain)

    if "readthedocs" in domain or "docs." in domain or "documentation" in domain:
        return "reputable"

    if "github.com" in domain:
        if entity_norm and entity_norm.replace(" ", "/") in domain:
            return "official"
        if token_hits >= 1:
            return "reputable"
        return "other"

    if token_hits >= 1:
        if any(lbl in {"org", "io", "dev", "ai", "com", "net"} for lbl in labels):
            return "official"

    if "apache.org" in domain or "downloads.apache.org" in domain:
        return "official"

    if any(x in domain for x in ["medium.com", "substack.com", "wordpress.com", "blogspot.", "hashnode.", "dev.to"]):
        return "reputable"

    if any(x in domain for x in ["wikipedia.org", "stackoverflow.com", "digitalocean.com", "redhat.com", "ibm.com", "aws.amazon.com", "cloud.google.com", "microsoft.com"]):
        return "reputable"

    return "other"


def _entity_display_name(question: str, evidences: List[EvidenceItem]) -> str:
    info = _guess_entity(question)
    entity = (info.get("entity") or "").strip()
    if entity:
        return entity
    for ev in evidences:
        title = str((ev.extra or {}).get("title") or "").strip()
        if title:
            return title
    return "la tecnología consultada"


# Busca candidatos de versión evaluando también el contexto cercano para
# evitar falsos positivos (por ejemplo, versiones de Ubuntu u otras tecnologías).
def _extract_version_candidates(text: str, *, entity: str = "", entity_tokens: List[str] | None = None) -> List[Dict[str, Any]]:
    if not text:
        return []

    entity_tokens = entity_tokens or []
    hay_raw = text or ""
    hay = _norm(hay_raw)
    candidates: List[Dict[str, Any]] = []
    seen = set()

    for m in _VERSION_RE.finditer(hay):
        raw = m.group(1)
        version = raw.lower().lstrip("v")
        start, end = m.span()
        left = hay[max(0, start - 90):start]
        right = hay[end:min(len(hay), end + 90)]
        window = f"{left} {raw} {right}".strip()

        score = 0
        reasons: List[str] = []

        if entity and entity in window:
            score += 5
            reasons.append("entity_near")
        else:
            hits = _entity_token_hits(window, entity_tokens, limit=max(4, len(entity_tokens)))
            if hits:
                score += min(hits, 3) * 2
                reasons.append(f"entity_token_hits={hits}")

        hint_hits = sum(1 for h in _VERSION_CONTEXT_HINTS if h in window)
        if hint_hits:
            score += hint_hits * 3
            reasons.append(f"version_hints={hint_hits}")

        if raw.startswith("v"):
            score += 2
            reasons.append("prefixed_v")

        if re.search(rf"(version|release|latest|current|stable|download)\s+{re.escape(raw)}", window):
            score += 6
            reasons.append("direct_version_phrase")

        neg_hits = [n for n in _VERSION_NEGATIVE_HINTS if n in window]
        if neg_hits:
            score -= len(neg_hits) * 5
            reasons.append(f"negative_context={','.join(neg_hits[:3])}")

        if version.count(".") == 1:
            major, minor = version.split(".", 1)
            if major == "14" and minor == "04":
                score -= 8
                reasons.append("looks_like_os_version")

        key = (version, start)
        if key in seen:
            continue
        seen.add(key)
        candidates.append({
            "version": version,
            "score": score,
            "context": _safe_trim(window, 220),
            "reasons": reasons,
        })

    candidates.sort(key=lambda x: (x["score"], _version_key(x["version"])), reverse=True)
    return candidates


def _best_contextual_version(text: str, *, entity: str = "", entity_tokens: List[str] | None = None) -> str:
    cands = _extract_version_candidates(text, entity=entity, entity_tokens=entity_tokens or [])
    if not cands:
        return ""
    best = cands[0]
    if int(best.get("score", 0)) < 2:
        return ""
    return str(best.get("version") or "")


# Reordena evidencias pensando en preguntas de actualidad/versión:
# prioriza web, calidad de fuente y señales claras de release/version.
def _best_freshness_evidences(
    evidences: List[EvidenceItem],
    *,
    entity: str = "",
    entity_tokens: List[str] | None = None,
    max_items: int = 4,
) -> List[EvidenceItem]:
    entity_tokens = entity_tokens or []
    ranked: List[Tuple[int, EvidenceItem]] = []
    for ev in evidences:
        score = 0
        hay = _norm(" ".join([
            ev.source_id or "",
            ev.locator or "",
            ev.snippet or "",
            str((ev.extra or {}).get("title", "")),
        ]))
        if ev.source_type == "web":
            score += 5
            tier = _source_trust_tier(ev.locator or "", entity=entity, entity_tokens=entity_tokens)
            if tier == "official":
                score += 8
            elif tier == "reputable":
                score += 4
            else:
                score += 1
        if any(k in hay for k in ["version", "release", "releases", "download", "release notes", "latest", "current"]):
            score += 4

        version_candidates = _extract_version_candidates(
            " ".join([
                ev.source_id or "",
                ev.locator or "",
                ev.snippet or "",
                str((ev.extra or {}).get("title", "")),
            ]),
            entity=entity,
            entity_tokens=entity_tokens,
        )
        if version_candidates:
            score += 6 + max(0, int(version_candidates[0]["score"]))
        if "dormant" in hay or "not maintained" in hay or "not maintained anymore" in hay:
            score += 4
        ranked.append((score, ev))

    ranked.sort(key=lambda x: x[0], reverse=True)
    out: List[EvidenceItem] = []
    seen = set()
    for _, ev in ranked:
        key = (ev.source_type, ev.locator, ev.source_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(ev)
        if len(out) >= max_items:
            break
    return out


# Resume el estado de actualidad a partir de las evidencias recuperadas:
# mejor versión detectada, evidencia principal y posible estado "dormant".
def _freshness_status_from_evidences(question: str, evidences: List[EvidenceItem]) -> Dict[str, Any]:
    entity_info = _guess_entity(question)
    entity = _norm(entity_info.get("entity", ""))
    entity_tokens = [t for t in entity_info.get("tokens", []) if len(t) > 2]

    web_evs = [ev for ev in evidences if ev.source_type == "web"]
    preferred = _best_freshness_evidences(
        web_evs,
        entity=entity,
        entity_tokens=entity_tokens,
        max_items=6,
    ) if web_evs else []
    pool = preferred if preferred else evidences

    all_versions: List[str] = []
    best_version_ev: EvidenceItem | None = None
    best_version = ""
    best_version_score = -999
    dormant_ev: EvidenceItem | None = None
    dormant_date = ""

    for ev in pool:
        hay = " ".join([
            ev.source_id or "",
            ev.locator or "",
            ev.snippet or "",
            str((ev.extra or {}).get("title", "")),
        ])
        candidates = _extract_version_candidates(hay, entity=entity, entity_tokens=entity_tokens)
        if candidates:
            all_versions.extend([str(c["version"]) for c in candidates])
            ev_best = str(candidates[0]["version"])
            ev_score = int(candidates[0]["score"])
            if ev_best and (ev_score > best_version_score or (ev_score == best_version_score and _version_key(ev_best) > _version_key(best_version))):
                best_version = ev_best
                best_version_score = ev_score
                best_version_ev = ev

        hay_norm = _norm(hay)
        if ("dormant" in hay_norm or "not maintained" in hay_norm or "not maintained anymore" in hay_norm) and dormant_ev is None:
            dormant_ev = ev
            dates = _extract_iso_like_dates(hay)
            dormant_date = dates[0] if dates else ""

    return {
        "entity": entity_info.get("entity"),
        "entity_tokens": entity_tokens,
        "best_version": best_version,
        "best_version_ev": best_version_ev,
        "best_version_score": best_version_score,
        "all_versions": list(dict.fromkeys(all_versions)),
        "dormant_ev": dormant_ev,
        "dormant_date": dormant_date,
        "preferred": preferred,
    }


# Generador específico para preguntas de tipo "última versión", "estado actual",
# "sigue mantenido", etc. Aquí se evita responder con una explicación genérica.
def _generate_freshness_answer(question: str, evidences: List[EvidenceItem], web_dbg: Dict[str, Any] | None = None) -> str:
    web_dbg = web_dbg or {}
    sources_md = _format_sources_md(evidences)
    status = _freshness_status_from_evidences(question, evidences)

    entity_name = _entity_display_name(question, evidences)
    best_version = status.get("best_version") or ""
    best_version_ev = status.get("best_version_ev")
    best_version_score = int(status.get("best_version_score", -999) or -999)
    dormant_ev = status.get("dormant_ev")
    dormant_date = status.get("dormant_date") or ""
    preferred = status.get("preferred") or []

    lines: List[str] = []

    lines.append("1) **Respuesta directa**")
    if best_version and best_version_score >= 2:
        first = f"La versión más reciente localizada en las evidencias recuperadas para **{entity_name}** es **{best_version}**."
        if best_version_ev and best_version_ev.locator:
            title = (best_version_ev.extra or {}).get("title") or best_version_ev.source_id
            tier = _source_trust_tier(
                best_version_ev.locator or "",
                entity=_norm(status.get("entity") or ""),
                entity_tokens=status.get("entity_tokens") or [],
            )
            if tier == "official":
                first += f" Fuente principal oficial: [{title}]({best_version_ev.locator})."
            elif tier == "reputable":
                first += f" Fuente principal técnica: [{title}]({best_version_ev.locator})."
            else:
                first += f" Fuente principal recuperada: [{title}]({best_version_ev.locator})."
        lines.append(first)
    else:
        if web_dbg.get("web_enabled") and int(web_dbg.get("web_results", 0) or 0) == 0:
            lines.append("No he podido confirmar de forma fiable la versión más reciente en esta ejecución porque no se recuperaron resultados web válidos.")
        else:
            lines.append("No puedo afirmar con seguridad cuál es la versión más reciente solo con las evidencias recuperadas.")

    lines.append("")
    lines.append("2) **Evidencia encontrada**")
    if preferred:
        for ev in preferred[:3]:
            title = (ev.extra or {}).get("title") or ev.source_id
            tier = _source_trust_tier(
                ev.locator or "",
                entity=_norm(status.get("entity") or ""),
                entity_tokens=status.get("entity_tokens") or [],
            )
            tier_label = "oficial" if tier == "official" else "técnica" if tier == "reputable" else "adicional"
            if ev.source_type == "web" and (ev.locator or "").startswith("http"):
                lines.append(f"- [{title}]({ev.locator}) [{tier_label}]: {_safe_trim(ev.snippet, 220)}")
            else:
                lines.append(f"- {title} ({ev.locator}) [{tier_label}]: {_safe_trim(ev.snippet, 220)}")
    else:
        lines.append("- No hay evidencias web priorizadas para este caso.")

    lines.append("")
    lines.append("3) **Observaciones**")
    if dormant_ev:
        obs = "Una de las fuentes recuperadas indica que el proyecto fue marcado como **dormant / no mantenido activamente**"
        if dormant_date:
            obs += f" el **{dormant_date}**"
        obs += "."
        if dormant_ev.locator:
            title = (dormant_ev.extra or {}).get("title") or dormant_ev.source_id
            obs += f" Véase [{title}]({dormant_ev.locator})."
        lines.append(obs)
    else:
        lines.append("No he encontrado en estas evidencias una nota explícita sobre estado de mantenimiento más allá de la versión localizada.")

    local_pdf_versions: List[str] = []
    entity = _norm(status.get("entity") or "")
    entity_tokens = status.get("entity_tokens") or []
    for ev in evidences:
        if ev.source_type == "pdf":
            hay = " ".join([ev.snippet or "", ev.source_id or ""])
            local_best = _best_contextual_version(hay, entity=entity, entity_tokens=entity_tokens)
            if local_best:
                local_pdf_versions.append(local_best)

    local_best = _best_version(local_pdf_versions)
    if local_best and best_version and local_best != best_version:
        lines.append(f"- La documentación local parece referirse a otra versión ({local_best}); para preguntas de actualidad conviene priorizar la evidencia web mejor posicionada.")
    elif any(ev.source_type == "pdf" for ev in evidences):
        lines.append("- La documentación local sirve como contexto general, pero no es la mejor fuente para confirmar una versión reciente.")

    lines.append("")
    lines.append("4) **Fuentes**")
    lines.append(sources_md)

    return "\n".join(lines)


# Reordenación ligera por palabras clave para favorecer chunks más útiles en
# preguntas prácticas sobre configuración o componentes concretos.
def _rerank_by_keywords(docs, keywords):
    if not docs or not keywords:
        return docs
    kws = [k.lower() for k in keywords if k]
    scored = []
    for d in docs:
        text = (getattr(d, "page_content", "") or "").lower()
        score = sum(1 for k in kws if k in text)
        scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored]


# Clasificación de intención a nivel de respuesta final. El modo resultante
# se usa después para elegir la plantilla/prompts de generación.
def detect_mode(question: str) -> Tuple[Mode, Dict[str, Any]]:
    t0 = time.perf_counter()
    q = _norm(question)

    freshness_patterns = [
        "ultima version", "última versión", "ultima release", "latest release",
        "version actual", "versión actual", "latest version", "estado actual",
        "sigue en mantenimiento", "deprecated", "deprecado", "obsoleto",
        "changelog", "roadmap", "novedades", "cambios recientes", "release",
    ]
    if any(k in q for k in freshness_patterns):
        return "explain", {"mode_ms": int((time.perf_counter() - t0) * 1000), "method": "rules"}

    if any(k in q for k in ["compara", "comparar", "comparalo", "comparacion", "vs", "versus", "diferencia", "diferencias", "mejor que", "pros y contras"]):
        return "compare", {"mode_ms": int((time.perf_counter() - t0) * 1000), "method": "rules"}
    if any(k in q for k in ["como se conecta", "conecta", "conexion", "relacion", "relaciona", "relacionan", "como encaja", "flujo", "ejemplo", "explica", "que es", "qué es", "como funciona", "cómo funciona", "definicion", "definición"]):
        return "explain", {"mode_ms": int((time.perf_counter() - t0) * 1000), "method": "rules"}
    if any(k in q for k in ["resume", "resumen", "en puntos", "bullets", "puntos clave", "tl;dr"]):
        return "summary", {"mode_ms": int((time.perf_counter() - t0) * 1000), "method": "rules"}

    prompt = (
        "Clasifica la intención de la pregunta en UNO de estos modos: compare, explain, summary.\n"
        "Responde SOLO con una palabra: compare o explain o summary.\n\n"
        f"Pregunta: {question.strip()}"
    )
    ans = ((llm.invoke(prompt).content or "").strip().lower())
    mode: Mode = "explain"
    if "compare" in ans:
        mode = "compare"
    elif "summary" in ans:
        mode = "summary"

    return mode, {"mode_ms": int((time.perf_counter() - t0) * 1000), "method": "llm"}


# Recuperación local desde Chroma. Aplica filtros/reordenación ligeros para
# aumentar la relevancia sin romper la simplicidad del flujo principal.
def retrieve_local(question: str, k: int = 6) -> Tuple[List[EvidenceItem], Dict[str, Any]]:
    t0 = time.perf_counter()
    retriever = _get_retriever(k=k)
    docs = retriever.invoke(question)

    qnorm = _norm(question)
    topics = [
        "kafka", "spark", "hadoop", "hdfs", "yarn", "airflow", "nifi", "flume",
        "docker", "kubernetes", "zookeeper", "kraft", "hive", "cassandra"
    ]
    topic = next((t for t in topics if t in qnorm), None)

    if topic:
        def _doc_matches_topic(d) -> bool:
            md = d.metadata or {}
            src = (md.get("source") or md.get("file_path") or "")
            src_id = os.path.basename(src).lower()
            content = (d.page_content or "")
            hay = _norm(src_id + " " + content)
            return (topic in hay)

        filtered = [d for d in docs if _doc_matches_topic(d)]
        docs = filtered if len(filtered) >= min(3, len(docs)) else docs

    if any(k in qnorm for k in ["source", "channel", "sink", "agent", "sources", "channels", "sinks", "config", "configuracion"]):
        keywords = [
            "source", "channel", "sink", "agent",
            ".sources", ".channels", ".sinks",
            "a1.sources", "a1.channels", "a1.sinks",
            "selector.type", "type ="
        ]
        docs = _rerank_by_keywords(docs, keywords)

    evidences: List[EvidenceItem] = []
    for d in docs:
        md = d.metadata or {}
        src = md.get("source") or md.get("file_path") or "documento"
        src_id = os.path.basename(src)
        page = md.get("page")
        locator = f"page={page}" if page is not None else "page=?"

        evidences.append(
            EvidenceItem(
                source_type="pdf",
                source_id=src_id,
                locator=locator,
                snippet=_safe_trim(d.page_content, 700),
                retrieved_at=_now_iso(),
                extra={"metadata": md},
            )
        )

    return evidences, {"local_ms": int((time.perf_counter() - t0) * 1000), "local_docs": len(evidences), "topic": topic}


# Intenta inferir la entidad/tecnología principal de la pregunta para usarla
# en queries web, scoring y comprobaciones de coherencia de resultados.
def _guess_entity(question: str) -> Dict[str, Any]:
    q = (question or "").strip()

    quoted = re.findall(r"\"([^\"]+)\"|'([^']+)'", q)
    quoted_texts = [a or b for a, b in quoted if (a or b)]
    if quoted_texts:
        entity = quoted_texts[0].strip()
        tokens = _content_words(entity)
        return {"entity": entity, "tokens": tokens, "topic_hint": tokens[0] if tokens else None}

    m_apache = re.search(r"\b(Apache\s+[A-Z][A-Za-z0-9_.+-]*(?:\s+[A-Z][A-Za-z0-9_.+-]*){0,3})\b", q)
    if m_apache:
        entity = m_apache.group(1).strip()
        tokens = _content_words(entity)
        return {"entity": entity, "tokens": tokens, "topic_hint": tokens[-1] if tokens else None}

    candidate_chunks = re.findall(r"\b[A-Z][A-Za-z0-9_.+-]*(?:\s+[A-Z][A-Za-z0-9_.+-]*){0,3}\b", q)
    for chunk in candidate_chunks:
        chunk = chunk.strip()
        tokens = _content_words(chunk)
        if tokens:
            return {"entity": chunk, "tokens": tokens, "topic_hint": tokens[-1] if tokens else None}

    tokens = _content_words(q)
    best = " ".join(tokens[:3]).strip() if tokens else q.strip()
    return {"entity": best, "tokens": tokens[:4], "topic_hint": tokens[0] if tokens else None}


# Intención auxiliar para la rama web: general, docs, compare o freshness.
# Esto permite adaptar las búsquedas y el ranking sin acotar el sistema a una tecnología fija.
def _infer_intent(question: str) -> str:
    q = _norm(question)
    if any(x in q for x in [
        "version", "versiones", "release", "releases", "changelog", "roadmap",
        "deprecated", "deprecado", "estado actual", "latest", "actualizado",
        "actualizada", "actualizacion", "actualización", "ultima version",
        "última versión", "current version", "download", "release notes",
    ]):
        return "freshness"
    if any(x in q for x in ["documentacion oficial", "documentación oficial", "official docs", "official documentation"]):
        return "docs"
    if any(x in q for x in ["compar", "vs", "versus", "diferencia"]):
        return "compare"
    return "general"


# Genera dominios candidatos "oficiales" o cercanos al proyecto consultado.
# Se usa solo como priorización, no como restricción absoluta.
def _official_domain_candidates(entity: str, tokens: List[str]) -> List[str]:
    parts = [t for t in tokens if len(t) > 2]
    domains = []
    if "apache" in _norm(entity):
        domains.extend(["apache.org", "downloads.apache.org", "github.com"])
    for t in parts[:3]:
        domains.extend([
            f"{t}.apache.org",
            f"www.{t}.apache.org",
            f"{t}.org",
            f"www.{t}.org",
            "apache.org",
            "downloads.apache.org",
            "github.com",
        ])
    return list(dict.fromkeys(domains))


# Construye consultas web dinámicas a partir de la entidad e intención
# detectadas. La lógica es genérica y no está hardcodeada para una tecnología concreta.
def _web_queries(question: str) -> Tuple[List[str], Dict[str, Any]]:
    info = _guess_entity(question)
    entity = info["entity"]
    tokens = info["tokens"]
    intent = _infer_intent(question)

    queries: List[str] = []
    if intent == "freshness":
        queries.extend([
            f"{entity} latest release",
            f"{entity} current version",
            f"{entity} latest version",
            f"{entity} release notes",
            f"{entity} changelog",
            f"{entity} download",
            f"{entity} official documentation",
        ])
        for d in _official_domain_candidates(entity, tokens):
            queries.extend([
                f"site:{d} {entity} release",
                f"site:{d} {entity} version",
                f"site:{d} {entity} download",
                f"site:{d} {entity} release notes",
            ])
    elif intent == "docs":
        queries.extend([
            f"{entity} official documentation",
            f"{entity} docs",
        ])
        for d in _official_domain_candidates(entity, tokens):
            queries.append(f"site:{d} {entity}")
    else:
        queries.extend([
            question,
            f"{entity} official documentation",
        ])
        for d in _official_domain_candidates(entity, tokens):
            queries.append(f"site:{d} {entity}")

    queries = [q.strip() for q in queries if q and len(q.strip()) > 3]
    queries = list(dict.fromkeys(queries))
    return queries, {"entity": entity, "entity_tokens": tokens, "intent": intent}


# Capa de búsqueda web. Primero intenta DDGS y, si falla, hace fallback al
# paquete duckduckgo_search para mantener robustez en entornos locales.
def _duckduckgo_results(query: str, max_results: int = 8) -> Tuple[List[Dict[str, str]], str]:
    out: List[Dict[str, str]] = []
    ddgs_error = ""

    try:
        from ddgs import DDGS  # type: ignore
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                out.append({
                    "title": r.get("title", "") or "",
                    "href": r.get("href", "") or r.get("url", "") or "",
                    "body": r.get("body", "") or r.get("snippet", "") or "",
                })
        return out, "ddgs"
    except Exception as e:
        ddgs_error = f"ddgs_error={e}"

    try:
        from duckduckgo_search import DDGS  # type: ignore
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                out.append({
                    "title": r.get("title") or "",
                    "href": r.get("href") or r.get("link") or "",
                    "body": r.get("body") or r.get("snippet") or "",
                })
        return out, "duckduckgo_search"
    except Exception as e:
        return [], f"{ddgs_error}; duckduckgo_search_error={e}"


def _is_trusted_web_url(url: str) -> bool:
    return _source_trust_tier(url) in {"official", "reputable"}


def _looks_like_freshness_result(result: Dict[str, str]) -> bool:
    hay = " ".join([
        result.get("title") or "",
        result.get("body") or "",
        result.get("href") or "",
    ]).lower()
    return any(kw in hay for kw in ["release", "version", "download", "changelog", "release notes", "news", "latest", "current"])


def _build_web_evidences(results: List[Dict[str, Any]], k: int) -> List[EvidenceItem]:
    evidences: List[EvidenceItem] = []
    now = _now_iso()
    for r in results[:k]:
        url = r.get("href") or ""
        title = r.get("title") or ""
        body = r.get("body") or ""
        src_id = title.strip() or (re.sub(r"^https?://", "", url).split("/")[0] if url else "web")
        evidences.append(
            EvidenceItem(
                source_type="web",
                source_id=_safe_trim(src_id, 80),
                locator=url or "url=?",
                snippet=_safe_trim(body, 700),
                retrieved_at=now,
                extra={
                    "title": title,
                    "score": r.get("_score", 0),
                    "score_reasons": r.get("_score_reasons", []),
                },
            )
        )
    return evidences


# Scoring heurístico de resultados web. Combina coincidencia de entidad,
# calidad del dominio y señales de frescura/versión.
def _score_web_result(result: Dict[str, str], entity_info: Dict[str, Any]) -> Tuple[int, List[str]]:
    url = (result.get("href") or "").lower()
    title = (result.get("title") or "").lower()
    body = (result.get("body") or "").lower()
    hay = f"{url} {title} {body}"

    entity = _norm(entity_info.get("entity", ""))
    tokens = [t for t in entity_info.get("entity_tokens", []) if len(t) > 2]
    intent = entity_info.get("intent", "general")

    score = 0
    reasons: List[str] = []

    entity_exact = bool(entity and entity in hay)
    if entity_exact:
        score += 4
        reasons.append("entity_exact")

    token_hits = _entity_token_hits(hay, tokens, limit=4)
    score += min(token_hits, 4) * 2
    if token_hits:
        reasons.append(f"token_hits={token_hits}")

    tier = _source_trust_tier(url, entity=entity, entity_tokens=tokens)
    if tier == "official":
        score += 8
        reasons.append("tier:official")
    elif tier == "reputable":
        score += 4
        reasons.append("tier:reputable")
    else:
        score += 0
        reasons.append("tier:other")

    if intent == "freshness":
        if entity and (not entity_exact) and token_hits < 2:
            if tier in {"official", "reputable"}:
                score -= 1
                reasons.append("weak_entity_match_but_acceptable_source")
            else:
                score -= 6
                reasons.append("weak_entity_match")

        freshness_hits = sum(1 for kw in ["release", "version", "changelog", "news", "download", "release notes", "latest", "current"] if kw in hay)
        score += freshness_hits * 2
        if freshness_hits:
            reasons.append(f"freshness_hits={freshness_hits}")

        if tier == "other":
            score -= 2
            reasons.append("freshness_penalty_non_reputable")

    if title.startswith("apache ") and entity and entity not in title and token_hits == 0:
        score -= 3
        reasons.append("generic_apache_noise")

    noise_terms = ["exchange", "sql server", "windows", "office", "microsoft", "openoffice"]
    for nt in noise_terms:
        if nt in hay and nt not in entity:
            score -= 8
            reasons.append(f"noise:{nt}")

    return score, reasons


# Filtra y ordena resultados web según el score heurístico. También elimina
# duplicados por URL antes de construir evidencias web finales.
def _filter_rank_web_results(results: List[Dict[str, str]], entity_info: Dict[str, Any], k: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    scored: List[Dict[str, Any]] = []
    threshold = 6 if entity_info.get("intent") == "freshness" else 3

    for r in results:
        score, reasons = _score_web_result(r, entity_info)
        if score >= threshold:
            scored.append({**r, "_score": score, "_score_reasons": reasons})

    scored.sort(key=lambda x: x.get("_score", 0), reverse=True)

    dedup = []
    seen = set()
    for r in scored:
        url = (r.get("href") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        dedup.append(r)
        if len(dedup) >= k:
            break

    dbg = {
        "web_candidates": len(results),
        "web_scored": len(scored),
        "web_selected": len(dedup),
        "web_threshold": threshold,
    }
    return dedup, dbg


# Decide si merece la pena activar web. Está orientado sobre todo a preguntas
# de actualidad, versiones, mantenimiento o cambios recientes.
def should_use_web(mode: Mode, question: str) -> bool:
    q = _norm(question)
    freshness_signals = [
        "actual", "actualidad", "actualizada", "actualizado", "actualizacion", "actualización",
        "actuales", "hoy", "ahora", "reciente", "recientes",
        "ultima", "ultimas", "latest", "release", "releases",
        "version", "versiones", "ultima version", "version mas reciente", "current version",
        "estado", "estado actual",
        "deprec", "deprecated", "obsoleto", "obsoleta",
        "mantenimiento", "maintenance",
        "soporte", "support",
        "roadmap", "changelog", "cambios", "release notes", "download",
        "2024", "2025", "2026",
    ]
    return any(s in q for s in freshness_signals)


# Recuperación web con varias consultas posibles y fallbacks progresivos.
# Para freshness intenta priorizar la mejor combinación de coherencia y calidad de fuente.
def retrieve_web(question: str, k: int = 4) -> Tuple[List[EvidenceItem], Dict[str, Any]]:
    t0 = time.perf_counter()
    queries, entity_info = _web_queries(question)

    tried_queries: List[str] = []
    engine_info = ""
    raw_results: List[Dict[str, str]] = []
    last_rank_dbg: Dict[str, Any] = {
        "web_candidates": 0,
        "web_scored": 0,
        "web_selected": 0,
        "web_threshold": 6 if entity_info.get("intent") == "freshness" else 3,
    }
    last_fallback = "none"

    entity = _norm(entity_info.get("entity", ""))
    entity_tokens = [t for t in entity_info.get("entity_tokens", []) if len(t) > 2]
    intent = entity_info.get("intent")

    best_selected: List[Dict[str, Any]] = []
    best_query = queries[0] if queries else question
    best_coherent = 0
    max_queries = min(len(queries), 5 if intent == "freshness" else 2)

    for shaped in queries[:max_queries]:
        tried_queries.append(shaped)
        raw_results, engine_info = _duckduckgo_results(shaped, max_results=max(12, k * 5))
        ranked, rank_dbg = _filter_rank_web_results(raw_results, entity_info, k=max(k * 3, k))
        last_rank_dbg = rank_dbg

        coherent_ranked: List[Dict[str, Any]] = []
        for r in ranked:
            hay = " ".join([
                r.get("title") or "",
                r.get("body") or "",
                r.get("href") or "",
            ])
            if _is_entity_coherent_text(hay, entity, entity_tokens):
                coherent_ranked.append(r)
            if len(coherent_ranked) >= max(k * 2, k):
                break

        selected = coherent_ranked[:k]
        fallback_used = "strict"

        if not selected:
            fallback_used = "ranked_trusted"
            selected = [
                r for r in ranked
                if _source_trust_tier(r.get("href") or "", entity=entity, entity_tokens=entity_tokens) in {"official", "reputable"}
                and (
                    _looks_like_freshness_result(r)
                    if intent == "freshness"
                    else _is_entity_coherent_text(
                        " ".join([r.get("title") or "", r.get("body") or "", r.get("href") or ""]),
                        entity,
                        entity_tokens,
                    )
                )
            ][:k]

        if not selected:
            fallback_used = "raw_trusted"
            relaxed_scored: List[Dict[str, Any]] = []
            for r in raw_results:
                url = r.get("href") or ""
                tier = _source_trust_tier(url, entity=entity, entity_tokens=entity_tokens)
                if tier not in {"official", "reputable"}:
                    continue
                hay = " ".join([r.get("title") or "", r.get("body") or "", url])
                token_hits = _entity_token_hits(hay, entity_tokens, limit=max(4, len(entity_tokens)))
                exact = bool(entity and entity in _norm(hay))
                freshness_ok = _looks_like_freshness_result(r) if intent == "freshness" else True
                if (exact or token_hits >= 1) and freshness_ok:
                    score, reasons = _score_web_result(r, entity_info)
                    relaxed_scored.append({**r, "_score": score, "_score_reasons": reasons + ["relaxed_fallback"]})

            relaxed_scored.sort(key=lambda x: x.get("_score", 0), reverse=True)
            seen = set()
            dedup_selected: List[Dict[str, Any]] = []
            for r in relaxed_scored:
                url = (r.get("href") or "").strip()
                if not url or url in seen:
                    continue
                seen.add(url)
                dedup_selected.append(r)
                if len(dedup_selected) >= k:
                    break
            selected = dedup_selected

        selected_has_official = any(
            _source_trust_tier(r.get("href") or "", entity=entity, entity_tokens=entity_tokens) == "official"
            for r in selected
        )
        current_quality = sum(int(r.get("_score", 0) or 0) for r in selected)
        best_quality = sum(int(r.get("_score", 0) or 0) for r in best_selected)

        if selected and (selected_has_official or current_quality > best_quality or len(selected) > len(best_selected)):
            best_selected = selected[:k]
            best_query = shaped
            best_coherent = len(coherent_ranked)
            last_fallback = fallback_used

        if intent != "freshness" and selected:
            break
        if intent == "freshness" and selected_has_official and len(best_selected) >= 1:
            break

    if best_selected:
        evidences = _build_web_evidences(best_selected, k=k)
        return evidences, {
            "web_ms": int((time.perf_counter() - t0) * 1000),
            "web_results": len(evidences),
            "query": best_query,
            "queries_tried": tried_queries,
            "entity": entity_info.get("entity"),
            "entity_tokens": entity_info.get("entity_tokens"),
            "intent": intent,
            "urls": [e.locator for e in evidences],
            "web_enabled": True,
            "web_engine": engine_info,
            **last_rank_dbg,
            "web_entity_coherent": best_coherent,
            "web_fallback_used": last_fallback,
        }

    return [], {
        "web_ms": int((time.perf_counter() - t0) * 1000),
        "web_results": 0,
        "query": queries[0] if queries else question,
        "queries_tried": tried_queries,
        "entity": entity_info.get("entity"),
        "entity_tokens": entity_info.get("entity_tokens"),
        "intent": intent,
        "urls": [],
        "web_enabled": True,
        "web_engine": engine_info,
        **last_rank_dbg,
        "web_entity_coherent": 0,
        "web_fallback_used": last_fallback,
        "web_raw_candidates": len(raw_results),
    }


# Convierte evidencias a una lista Markdown homogénea para incluirla al final
# de la respuesta y facilitar la revisión en la UI.
def _format_sources_md(evidences: List[EvidenceItem], max_items: int = 10) -> str:
    lines: List[str] = []
    for ev in evidences[:max_items]:
        if ev.source_type == "pdf":
            lines.append(f"- **PDF** `{ev.source_id}` ({ev.locator})")
        else:
            title = ev.extra.get("title") if isinstance(ev.extra, dict) else None
            url = ev.locator if (ev.locator or "").startswith("http") else None
            if title and url:
                label = f"[{title}]({url})"
            elif url:
                label = f"[{url}]({url})"
            else:
                label = title or ev.locator
            lines.append(f"- **WEB** {label}")
    return "\n".join(lines) if lines else "- (sin fuentes)"


# Bloque compacto de evidencias que se inserta en prompts o respuestas
# regladas. Limita el tamaño total para no desbordar contexto.
def _evidence_block(evidences: List[EvidenceItem], max_chars_total: int = 5000) -> str:
    parts: List[str] = []
    total = 0
    for i, ev in enumerate(evidences, start=1):
        locator_display = ev.locator
        if ev.source_type == "web" and (ev.locator or "").startswith("http"):
            locator_display = f"URL: {ev.locator}"
        block = f"[EVIDENCIA {i}] ({ev.source_type.upper()}) {ev.source_id} {locator_display}\n{ev.snippet}\n"
        if total + len(block) > max_chars_total:
            break
        parts.append(block)
        total += len(block)
    return "\n".join(parts)


# Generación final de respuesta. Usa plantillas distintas para compare,
# explain, summary y una rama dedicada para freshness.
def generate_answer(mode: Mode, question: str, evidences: List[EvidenceItem], web_dbg: Dict[str, Any] | None = None) -> Tuple[str, Dict[str, Any]]:
    t0 = time.perf_counter()
    evidence_ctx = _evidence_block(evidences)
    sources_md = _format_sources_md(evidences)
    web_dbg = web_dbg or {}
    web_results = int(web_dbg.get("web_results", 0) or 0)
    intent = _infer_intent(question)

    if intent == "freshness":
        answer = _generate_freshness_answer(question, evidences, web_dbg=web_dbg)
        return answer, {"gen_ms": int((time.perf_counter() - t0) * 1000)}

    if mode == "compare":
        prompt = (
            "Eres un asistente técnico experto en Big Data/IA. "
            "Responde SIEMPRE en español y SOLO con información respaldada por las evidencias. "
            "Si falta evidencia, dilo claramente.\n\n"
            "TAREA: El usuario quiere una COMPARACIÓN.\n"
            "Devuelve en Markdown con esta estructura estricta:\n"
            "1) **Resumen (2-4 líneas)**\n"
            "2) **Tabla comparativa**\n"
            "3) **Conclusión / recomendación**\n"
            "4) **Fuentes**\n\n"
            f"Pregunta: {question}\n\n"
            f"EVIDENCIAS:\n{evidence_ctx}\n\n"
            "IMPORTANTE: En **Fuentes**, usa exactamente estas entradas (no inventes otras):\n"
            f"{sources_md}\n"
        )
    elif mode == "summary":
        prompt = (
            "Eres un asistente técnico experto en Big Data/IA. Responde en español y solo con evidencias.\n\n"
            "TAREA: RESUMEN.\n"
            "Devuelve en Markdown con esta estructura:\n"
            "1) **Puntos clave**\n"
            "2) **Fuentes**\n\n"
            f"Pregunta: {question}\n\n"
            f"EVIDENCIAS:\n{evidence_ctx}\n\n"
            "Fuentes disponibles (usa solo estas):\n"
            f"{sources_md}\n"
        )
    else:
        extra_rule = ""
        if web_dbg.get("web_enabled") and web_results == 0:
            extra_rule = (
                "\nNOTA: No se han recuperado resultados web fiables en esta ejecución. "
                "Indícalo explícitamente si la pregunta era de actualidad/última versión."
            )

        prompt = (
            "Eres un asistente técnico experto en Big Data/IA. "
            "Responde SIEMPRE en español y SOLO con información respaldada por las evidencias.\n\n"
            "TAREA: EXPLICACIÓN/DEFINICIÓN con ejemplo.\n"
            "Devuelve en Markdown con esta estructura:\n"
            "1) **Definición clara**\n"
            "2) **Cómo funciona (alto nivel)**\n"
            "3) **Ejemplo práctico**\n"
            "4) **Configuración (ejemplo)**\n"
            "5) **Notas / advertencias**\n"
            "6) **Fuentes**\n\n"
            f"Pregunta: {question}\n\n"
            f"EVIDENCIAS:\n{evidence_ctx}\n\n"
            "Fuentes disponibles (usa solo estas):\n"
            f"{sources_md}\n"
            f"{extra_rule}\n"
        )

    answer = (llm.invoke(prompt).content or "").strip()
    return answer, {"gen_ms": int((time.perf_counter() - t0) * 1000)}


# Detección simple de discrepancias entre documentación local y web,
# centrada especialmente en conflictos de versión.
def detect_contradictions(question: str, local_evs: List[EvidenceItem], web_evs: List[EvidenceItem]) -> Tuple[List[ContradictionItem], Dict[str, Any]]:
    t0 = time.perf_counter()
    if not local_evs or not web_evs:
        return [], {"contrad_ms": int((time.perf_counter() - t0) * 1000), "contrad_enabled": False, "found": 0}

    entity_info = _guess_entity(question)
    entity = _norm(entity_info.get("entity", ""))
    entity_tokens = [t for t in entity_info.get("tokens", []) if len(t) > 2]

    coherent_web_evs: List[EvidenceItem] = []
    for ev in web_evs[:6]:
        hay = " ".join([
            ev.snippet or "",
            ev.locator or "",
            ev.source_id or "",
            str((ev.extra or {}).get("title", "")),
        ])
        if _is_entity_coherent_text(hay, entity, entity_tokens):
            coherent_web_evs.append(ev)

    if not coherent_web_evs:
        return [], {
            "contrad_ms": int((time.perf_counter() - t0) * 1000),
            "contrad_enabled": True,
            "found": 0,
            "skipped_reason": "entity_mismatch",
        }

    local_versions = []
    for ev in local_evs[:6]:
        hay = (ev.snippet or "") + " " + (ev.source_id or "")
        best = _best_contextual_version(hay, entity=entity, entity_tokens=entity_tokens)
        if best:
            local_versions.append(best)

    web_versions = []
    for ev in coherent_web_evs[:6]:
        hay = (ev.snippet or "") + " " + (ev.source_id or "") + " " + (ev.locator or "") + " " + str((ev.extra or {}).get("title", ""))
        best = _best_contextual_version(hay, entity=entity, entity_tokens=entity_tokens)
        if best:
            web_versions.append(best)

    pdf_v = _best_version(local_versions)
    web_v = _best_version(web_versions)

    if pdf_v and web_v and pdf_v != web_v:
        pdf_cit = f"PDF {local_evs[0].source_id} ({local_evs[0].locator})"
        web_cit = f"WEB {coherent_web_evs[0].locator}"
        assessment = "likely_outdated" if _version_key(web_v) > _version_key(pdf_v) else "needs_version_context"
        items = [
            ContradictionItem(
                topic="version",
                pdf_claim=f"La documentación local menciona versión {pdf_v}.",
                pdf_citation=pdf_cit,
                web_claim=f"Fuentes web mencionan versión {web_v}.",
                web_citation=web_cit,
                assessment=assessment,
                recommendation=(
                    "Para preguntas de 'estado actual/última versión', prioriza la fuente web mejor posicionada. "
                    "Para reproducibilidad, fija explícitamente la versión objetivo en la respuesta."
                ),
            )
        ]
        return items, {
            "contrad_ms": int((time.perf_counter() - t0) * 1000),
            "contrad_enabled": True,
            "found": len(items),
            "method": "version_rules",
            "entity": entity_info.get("entity"),
        }

    return [], {
        "contrad_ms": int((time.perf_counter() - t0) * 1000),
        "contrad_enabled": True,
        "found": 0,
        "entity": entity_info.get("entity"),
    }


# Autoevaluación heurística para exponer un nivel de confianza interpretable
# en la UI sin depender de una métrica compleja adicional.
def assess_confidence(*, mode: Mode, local_dbg: Dict[str, Any], web_dbg: Dict[str, Any], contradictions: List[Dict[str, Any]], combined: List[EvidenceItem]) -> Dict[str, Any]:
    reasons: List[str] = []
    score = 0

    local_docs = int(local_dbg.get("local_docs", 0) or 0)
    web_results = int(web_dbg.get("web_results", 0) or 0)
    has_web = bool(web_dbg.get("web_enabled", False)) or (web_results > 0)
    pdf_sources = set([ev.source_id for ev in combined if ev.source_type == "pdf"])
    has_pdf = len(pdf_sources) > 0

    if local_docs >= 3:
        score += 1
        reasons.append(f"Hay {local_docs} evidencias locales (PDF).")
    elif local_docs >= 1:
        reasons.append(f"Hay {local_docs} evidencias locales (PDF), pero son pocas.")
    else:
        reasons.append("No hay evidencias locales (PDF).")
        score -= 1

    if has_web:
        if web_results >= 1:
            score += 1
            reasons.append(f"Se consultó web y se obtuvieron {web_results} resultados.")
        else:
            reasons.append("Se intentó consultar web, pero no se obtuvieron resultados fiables.")
            score -= 1
    else:
        reasons.append("No se consultó web (no parecía necesario o no había señales de actualidad).")

    if contradictions and len(contradictions) > 0:
        score -= 2
        reasons.append("Se detectó discrepancia de versión entre documentación local y web.")

    if has_pdf and has_web and web_results > 0:
        score += 1
        reasons.append("Hay evidencia de dos tipos de fuente (PDF + web).")

    total_evs = len(combined)
    if total_evs < 2:
        score -= 2
        reasons.append("Evidencia total insuficiente (menos de 2 fragmentos).")

    if total_evs < 2 or score < 0:
        level = "BAJA"
    elif score >= 2 and not contradictions:
        level = "ALTA"
    else:
        level = "MEDIA"

    if contradictions and level == "ALTA":
        level = "MEDIA"

    return {"level": level, "score": score, "reasons": reasons[:6]}


# Orquestador principal del pipeline dirigido:
# 1) reescritura opcional
# 2) detección de modo
# 3) recuperación local
# 4) recuperación web si aplica
# 5) generación
# 6) contradicciones y autoevaluación
def run_rag_pipeline(user_message: str, history: List[Dict[str, str]], *, local_k: int = 6, web_k: int = 4) -> Dict[str, Any]:
    t_all = time.perf_counter()

    rewritten, rw_dbg = rewrite_question(history, user_message)
    mode, mode_dbg = detect_mode(rewritten)

    local_evs, local_dbg = retrieve_local(rewritten, k=local_k)

    use_web = should_use_web(mode, rewritten)
    if use_web:
        web_evs, web_dbg = retrieve_web(rewritten, k=web_k)
    else:
        web_evs, web_dbg = [], {"web_ms": 0, "web_results": 0, "query": None, "queries_tried": [], "web_enabled": False}

    combined = local_evs[:local_k] + web_evs[:web_k]
    answer_md, gen_dbg = generate_answer(mode, rewritten, combined, web_dbg=web_dbg)

    if use_web:
        contradictions, contr_dbg = detect_contradictions(rewritten, local_evs, web_evs)
    else:
        contradictions, contr_dbg = [], {"contrad_ms": 0, "contrad_enabled": False, "found": 0}

    version_re = re.compile(r"\b\d+\.\d+(?:\.\d+)?(?:-(?:alpha|beta|rc)\d*)?\b", re.I)
    contr_dicts = [asdict(c) for c in contradictions]
    contr_dicts = [
        c for c in contr_dicts
        if version_re.search(str(c.get("pdf_claim", "")))
        or version_re.search(str(c.get("web_claim", "")))
        or ("version" in str(c.get("assessment", "")).lower())
    ]
    for c in contr_dicts:
        c["topic"] = "version"

    contradictions = contr_dicts

    self_eval = assess_confidence(
        mode=mode,
        local_dbg=local_dbg,
        web_dbg=web_dbg,
        contradictions=contradictions,
        combined=combined,
    )

    total_ms = int((time.perf_counter() - t_all) * 1000)

    return {
        "mode": mode,
        "rewritten_question": rewritten,
        "answer_markdown": answer_md,
        "sources": [
            {
                "type": ev.source_type,
                "source": ev.source_id,
                "locator": ev.locator,
                "title": ev.extra.get("title") if ev.source_type == "web" else None,
            }
            for ev in combined
        ],
        "evidence": [asdict(ev) for ev in combined],
        "contradictions": contradictions,
        "self_eval": self_eval,
        "timings": {
            "total_ms": total_ms,
            **rw_dbg,
            **mode_dbg,
            **local_dbg,
            **web_dbg,
            **gen_dbg,
            **contr_dbg,
        },
        "models": {
            "lm_studio_model": LM_STUDIO_MODEL,
            "embedding_model": EMBED_MODEL,
            "embed_device": pick_embed_device(),
            "chroma_dir": CHROMA_DIR,
        },
    }