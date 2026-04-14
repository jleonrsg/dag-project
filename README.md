# Sistema RAG local con LM Studio y LangChain

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)
![LM Studio](https://img.shields.io/badge/LM%20Studio-Local%20LLM-purple)

Sistema RAG local para consultar documentos PDF y TXT con búsqueda semántica y generación de respuestas en español usando LM Studio, LangChain y ChromaDB.

El proyecto incluye un flujo RAG base y una ampliación opcional con selección de modo, evidencias, discrepancias y autoevaluación.

---

## Resumen

El núcleo principal del proyecto se apoya en estos módulos:

- `ingest.py`: carga documentos PDF/TXT, hace chunking y genera el índice vectorial.
- `rag_chain.py`: implementa la cadena RAG base con historial conversacional.
- `agent.py`: añade tools personalizadas y ejecuta un agente sobre LM Studio.
- `main.py`: levanta el backend FastAPI para la demo web.
- `README.md`: instalación, configuración y uso.

Además, el proyecto incorpora una capa opcional más avanzada:

- `orchestrator.py`: selecciona el modo `auto`, `basic`, `agent` o `advanced`.
- `brain.py`: pipeline ampliado con reescritura de consulta, evidencias, autoevaluación y discrepancias.
- Frontend web con chips de intención, badges, paneles desplegables y estados de carga.

## Arquitectura del proyecto

La solución sigue el flujo típico de un sistema RAG local:

1. **Ingesta de documentos**  
   `ingest.py` busca archivos PDF/TXT en `docs/`, los carga y los divide en chunks con `RecursiveCharacterTextSplitter`.

2. **Embeddings y vectorstore**  
   Se usan `HuggingFaceEmbeddings` con el modelo definido en `EMBED_MODEL`. Los embeddings se almacenan en un vectorstore **Chroma** persistido en disco.

3. **Retriever**  
   `rag_chain.py` abre el índice persistido y construye un retriever configurable con `RETRIEVER_K`.

4. **Cadena RAG**  
   La respuesta se genera con `langchain_openai.ChatOpenAI` apuntando a **LM Studio** mediante `LM_STUDIO_URL` y `LM_STUDIO_MODEL`.

5. **Agente y tools**  
   `agent.py` añade tools personalizadas sobre la base documental y una tool auxiliar de fecha/hora.

## Estructura de carpetas

```text
rag_project/
├── docs/                  # Documentos PDF/TXT a indexar
├── chroma_db/             # Vectorstore persistido
├── ingest.py              # Carga e indexación
├── rag_chain.py           # Cadena RAG base
├── agent.py               # Agente y tools
├── brain.py               # Pipeline ampliado (opcional)
├── orchestrator.py        # Selector de modos
├── main.py                # Backend FastAPI
├── index.html             # Interfaz web
├── app.js                 # Lógica de frontend
├── styles.css             # Estilos de frontend
├── device_utils.py        # Selección de dispositivo para embeddings
├── requirements.txt       # Dependencias
└── README.md              # Instrucciones de instalación y uso
```

## Requisitos previos

- Python 3.10 o superior
- LM Studio instalado
- Un modelo descargado en LM Studio
- Espacio suficiente para:
  - el modelo GGUF en LM Studio
  - el vectorstore `chroma_db/`
  - los documentos de `docs/`

## Configuración de LM Studio

### Modelo recomendado

Para este proyecto se ha usado `mistralai/mistral-7b-instruct-v0.3`, por su buen equilibrio entre calidad, coste computacional y capacidad para seguir instrucciones en un entorno RAG local.

### Servidor local

1. Abre **LM Studio**
2. Descarga el modelo que vayas a usar
3. Ve a **Local Server**
4. Pulsa **Start Server**
5. Comprueba que responde en:

```text
http://127.0.0.1:1234/v1/models
```

## Instalación

Crea y activa un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instala dependencias:

```bash
pip install -U pip
pip install -r requirements.txt
```

## Variables de entorno

Crea un fichero `.env` en la raíz del proyecto. Ejemplo mínimo:

```env
LM_STUDIO_URL=http://127.0.0.1:1234/v1
LM_STUDIO_MODEL=mistralai/mistral-7b-instruct-v0.3
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

DOCS_PATH=./docs
CHROMA_DIR=./chroma_db
DB_PATH=./chroma_db

CHUNK_SIZE=500
CHUNK_OVERLAP=50
RETRIEVER_K=4
RAG_TEMPERATURE=0.2
AGENT_TEMPERATURE=0.1
RECREATE_CHROMA=false
```

## Orden de ejecución recomendado

### 1. Añadir documentos

Copia los documentos PDF/TXT a la carpeta `docs/`.

### 2. Indexar

```bash
python ingest.py
```

Esto cargará los documentos, los dividirá en chunks y persistirá el índice en `chroma_db/`.

### 3. Ejecutar la aplicación

```bash
python main.py
```

Después abre:

```text
http://localhost:8000
```

## Modos disponibles

La aplicación expone varios modos:

- `auto`: decide automáticamente el motor según la intención detectada
- `basic`: RAG local puro sobre Chroma + LM Studio
- `agent`: uso de tools mediante el agente
- `advanced`: ampliación opcional con reescritura, recuperación web selectiva, evidencias, discrepancias y autoevaluación

Para una demo sencilla, los modos más representativos son `basic` y `agent`.

## Interfaz web

La interfaz está pensada para ser reutilizable y no depender de un corpus concreto.

Incluye:

- tarjeta principal de respuesta con botón de copia
- badges de motor, modo, latencia, fuentes, evidencias y confianza
- paneles desplegables para **Fuentes**, **Evidencias**, **Discrepancias** y **Autoevaluación**
- manejo específico del caso **"No tengo información sobre eso."**
- chips de intención en el composer para facilitar preguntas como:
  - Definir
  - Resumen
  - Comparar
  - Buscar término
  - Explicar
  - Fecha / hora

## Ejemplos de preguntas

### Consultas documentales

- `Explica qué es [concepto o tecnología].`
- `Compara [tecnología A] vs [tecnología B].`
- `Busca información sobre [término].`
- `Hazme un resumen del contenido más relevante de los documentos cargados.`

### Pregunta fuera de contexto

- `¿Quién fue el creador de PostgreSQL?`

Si esa información no está en los documentos, la respuesta esperada es:

**"No tengo información sobre eso."**

### Preguntas de agente / tools

- `Busca en los documentos dónde se menciona [término].`
- `¿Qué hora es ahora?`
- `¿Qué fecha es hoy?`

## Parámetros principales

### `CHUNK_SIZE=500`

Valor intermedio que conserva suficiente contexto técnico sin generar fragmentos demasiado largos.

### `CHUNK_OVERLAP=50`

Ayuda a no perder información cuando una explicación queda cortada entre dos chunks consecutivos.

### `RETRIEVER_K=4`

Recupera 4 fragmentos por consulta, suficiente para la mayoría de preguntas técnicas sin saturar el prompt.

### `RAG_TEMPERATURE=0.2`

Temperatura baja para favorecer respuestas estables y alineadas con el contexto recuperado.

### `AGENT_TEMPERATURE=0.1`

Valor aún más bajo para reducir decisiones erráticas al seleccionar tools.

## Núcleo base y ampliación opcional

El núcleo principal del proyecto es:

- `ingest.py`
- `rag_chain.py`
- `agent.py`
- `requirements.txt`
- `README.md`

La parte formada por `brain.py`, `orchestrator.py` y la UI enriquecida funciona como ampliación integrada. No sustituye el flujo base, sino que añade:

- selector de modo
- recuperación web controlada
- evidencias enriquecidas
- detección de discrepancias
- autoevaluación de confianza
- una interfaz más completa para la demo

## Limitaciones

- La calidad de las respuestas depende directamente de la calidad del corpus indexado
- El modo `advanced` aporta más información, pero también aumenta la complejidad y el tiempo de respuesta
- La tool de fecha/hora está limitada a la hora local del sistema
- La continuidad conversacional del agente no es el foco principal del proyecto

## Problemas comunes

### LM Studio no responde

- Comprueba que el servidor local está iniciado
- Revisa `LM_STUDIO_URL` en `.env`
- Verifica `http://127.0.0.1:1234/v1/models`

### No aparecen resultados útiles

- Revisa que `docs/` contiene los archivos correctos
- Reindexa con `python ingest.py`
- Comprueba que `CHROMA_DIR` apunta al índice correcto

### La respuesta es demasiado genérica

- Prueba una consulta más concreta
- Aumenta ligeramente `RETRIEVER_K`
- Comprueba que el corpus realmente contiene esa información

## Tecnologías usadas

- Python
- FastAPI
- LangChain
- LM Studio
- ChromaDB
- HuggingFace Embeddings
- HTML
- CSS
- JavaScript

## Notas finales

Este proyecto implementa un asistente RAG local modular y funcional, pensado para consultar documentación técnica sin depender de APIs de pago ni servicios externos.

La base cubre el flujo RAG clásico y deja margen para seguir ampliándolo con nuevas fuentes, mejores estrategias de recuperación o más herramientas de agente.
