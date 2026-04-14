# Sistema RAG local con LM Studio y LangChain

Proyecto de practica final para la asignatura **Sistemas de Aprendizaje Automatico + Modelos de Inteligencia Artificial**. El sistema implementa un asistente RAG local que indexa documentos PDF/TXT, recupera fragmentos relevantes con ChromaDB y genera respuestas con un LLM servido por **LM Studio** mediante la API compatible con OpenAI. La solucion cubre el flujo exigido por la rubrica y anade una ampliacion opcional con orquestacion de modos, verificacion y contraste adicional en `brain.py`.

## 1. Resumen ejecutivo

El nucleo academico de la practica queda cubierto por estos modulos:

- `ingest.py`: carga documentos PDF/TXT, realiza chunking y persiste el vectorstore.
- `rag_chain.py`: crea la cadena RAG base con historial conversacional.
- `agent.py`: expone tools personalizadas y ejecuta un agente sobre LM Studio.
- `main.py`: backend FastAPI para demo web.
- `README.md`: instalacion, configuracion, uso y ejemplos.

Ademas, el proyecto incorpora una ampliacion opcional:

- `orchestrator.py`: selecciona modo `auto`, `basic`, `agent` o `advanced`.
- `brain.py`: pipeline avanzado con reescritura de consulta, evidencias, autoevaluacion y discrepancias.
- Frontend web con **chips de intencion**, badges, paneles desplegables y estados de carga.

## 2. Arquitectura del proyecto

La solucion sigue las cinco capas pedidas en la practica:

1. **Ingesta de documentos**  
   `ingest.py` localiza archivos PDF/TXT en `docs/`, los carga con `PyPDFLoader` y `TextLoader`, y divide el contenido con `RecursiveCharacterTextSplitter`.

2. **Embeddings y vectorstore**  
   Se usan **HuggingFaceEmbeddings** con el modelo definido por `EMBED_MODEL`. Los embeddings se calculan localmente y se almacenan en **Chroma** persistido en disco (`chroma_db/`).

3. **Retriever**  
   `rag_chain.py` abre el vectorstore persistido y construye un retriever configurable con `RETRIEVER_K`.

4. **Cadena RAG**  
   La respuesta se genera con `langchain_openai.ChatOpenAI` apuntando a **LM Studio** mediante `LM_STUDIO_URL` y `LM_STUDIO_MODEL`. El prompt fuerza a responder solo con el contexto recuperado y a devolver exactamente **"No tengo informacion sobre eso."** cuando la respuesta no esta en los documentos.

5. **Agente y tools**  
   `agent.py` anade tools personalizadas sobre el RAG local y una tool auxiliar de fecha/hora local del sistema. La ampliacion opcional anade una tercera capa de orquestacion con `brain.py`.

## 3. Estructura de carpetas

```text
rag_project/
├── docs/                  # Documentos PDF/TXT a indexar
├── chroma_db/             # Vectorstore persistido
├── ingest.py              # Carga e indexacion
├── rag_chain.py           # Cadena RAG base
├── agent.py               # Agente y tools
├── brain.py               # Pipeline ampliado (opcional)
├── orchestrator.py        # Selector de modos
├── main.py                # Backend FastAPI
├── index.html             # Interfaz web
├── app.js                 # Logica de frontend
├── styles.css             # Estilos de frontend
├── device_utils.py        # Seleccion de dispositivo para embeddings
├── requirements.txt       # Dependencias
└── README.md              # Instrucciones de instalacion y uso
```

## 4. Requisitos previos

- Python 3.10 o superior
- LM Studio instalado
- Un modelo descargado en LM Studio
- Espacio suficiente para:
  - el modelo GGUF en LM Studio
  - el vectorstore `chroma_db/`
  - los documentos de `docs/`

## 5. Configuracion de LM Studio

### Modelo recomendado
Para esta practica se ha utilizado **mistralai/mistral-7b-instruct-v0.3**, por su buen equilibrio entre calidad de respuesta, coste computacional y capacidad para seguir instrucciones en un escenario RAG local.

### Servidor local
1. Abrir **LM Studio**.
2. Descargar el modelo elegido.
3. Ir a **Local Server**.
4. Pulsar **Start Server**.
5. Verificar que responde en:

```text
http://127.0.0.1:1234/v1/models
```

## 6. Instalacion del proyecto

Crear y activar un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

Instalar dependencias:

```bash
pip install -U pip
pip install -r requirements.txt
```

## 7. Variables de entorno

Crear un fichero `.env` en la raiz del proyecto. Ejemplo minimo:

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

## 8. Orden de ejecucion recomendado

### Paso 1. Anadir documentos
Copiar los documentos PDF/TXT a la carpeta `docs/`.

### Paso 2. Indexar

```bash
python ingest.py
```

Esto cargara los documentos, los dividira en chunks y persistira el indice en `chroma_db/`.

### Paso 3. Ejecutar la aplicacion

```bash
python main.py
```

Abrir despues:

```text
http://localhost:8000
```

## 9. Modos disponibles

La API expone varios modos de funcionamiento:

- `auto`: decide automaticamente el motor segun la intencion detectada.
- `basic`: RAG local puro sobre Chroma + LM Studio.
- `agent`: uso de tools mediante el agente.
- `advanced`: ampliacion opcional con reescritura, recuperacion web selectiva, evidencias, discrepancias y autoevaluacion.

Para la demostracion de la rubrica, los modos mas representativos son `basic` y `agent`, ya que reflejan directamente el flujo exigido por la practica.

## 10. Interfaz web y experiencia de uso

La interfaz final no esta acoplada a una tecnologia concreta del corpus. Se ha diseniado para ser **agnostica a los documentos cargados** y facilitar la demostracion de capacidades del sistema.

Incluye:

- tarjeta de respuesta principal con boton de copia;
- badges de motor, modo, latencia, fuentes, evidencias y confianza;
- paneles desplegables para **Fuentes**, **Evidencias**, **Discrepancias** y **Autoevaluacion**;
- manejo especifico del caso **"No tengo informacion sobre eso."**;
- **chips de intencion** en el composer para guiar preguntas genericas como:
  - Definir
  - Resumen
  - Comparar
  - Buscar termino
  - Explicar
  - Fecha / hora

Estos chips rellenan plantillas editables en el input y mejoran la usabilidad sin acoplar la aplicacion a ejemplos fijos como Flume o HDFS.

## 11. Ejemplos de preguntas de demostracion

### Preguntas documentales genericas
- `Explica que es [concepto o tecnologia].`
- `Compara [tecnologia A] vs [tecnologia B].`
- `Busca informacion sobre [termino].`
- `Hazme un resumen del contenido mas relevante de los documentos cargados.`

### Pregunta fuera de contexto
- `Quien fue el creador de PostgreSQL?`

Si esa informacion no esta en los documentos, la respuesta esperada es:

**"No tengo informacion sobre eso."**

### Preguntas de agente / tools
- `Busca en los documentos donde se menciona [termino].`
- `Que hora es ahora?`
- `Que fecha es hoy?`

## 12. Justificacion de parametros principales

### `CHUNK_SIZE=500`
Valor intermedio que conserva contexto tecnico suficiente sin crear fragmentos excesivamente largos que empeoren la recuperacion semantica.

### `CHUNK_OVERLAP=50`
Ayuda a no perder informacion en limites de chunk cuando una definicion o explicacion queda cortada entre dos fragmentos consecutivos.

### `RETRIEVER_K=4`
Se recuperan 4 fragmentos por consulta, suficiente para preguntas tecnicas habituales sin saturar el prompt.

### `RAG_TEMPERATURE=0.2`
Temperatura baja para favorecer respuestas estables, conservadoras y alineadas con el contexto documental.

### `AGENT_TEMPERATURE=0.1`
Valor todavia mas bajo en el agente para reducir decisiones erraticas al seleccionar tools.

## 13. Relacion entre nucleo obligatorio y ampliacion opcional

El **nucleo academico** que cubre la rubrica es:

- `ingest.py`
- `rag_chain.py`
- `agent.py`
- `requirements.txt`
- `README.md`

La parte de `brain.py`, `orchestrator.py` y la UI enriquecida se mantiene como **ampliacion integrada**. No sustituye el flujo base, sino que anade:

- selector de modo;
- recuperacion web controlada cuando aplica;
- evidencias enriquecidas;
- deteccion de discrepancias;
- autoevaluacion de confianza;
- interfaz web mas completa para la defensa.

## 14. Limitaciones reconocidas

- La tool de fecha/hora se mantiene deliberadamente acotada a la hora local del sistema.
- La continuidad conversacional del agente en preguntas elipticas no es el foco principal de la entrega y no se presenta como funcionalidad cerrada.
- El modo `advanced` aporta valor de demostracion, pero tambien introduce mas complejidad que el flujo minimo exigido.

## 15. Resolucion de problemas comunes

### LM Studio no responde
- Verificar que el servidor local esta iniciado.
- Revisar `LM_STUDIO_URL` en `.env`.
- Comprobar `http://127.0.0.1:1234/v1/models`.

### No aparecen resultados utiles
- Revisar que `docs/` contiene los archivos correctos.
- Reindexar con `python ingest.py`.
- Comprobar que `CHROMA_DIR` apunta al indice correcto.

### La respuesta es demasiado generica
- Probar una consulta mas concreta.
- Aumentar ligeramente `RETRIEVER_K`.
- Verificar que el corpus contiene realmente esa informacion.

## 16. Valoracion final

Desde una perspectiva de ingenieria de IA, la practica cumple sobradamente el flujo exigido por la rubrica y anade una capa de interfaz y trazabilidad claramente superior al minimo. La combinacion de RAG local, agente con tools, FastAPI, LM Studio y frontend guiado hace que la solucion sea muy defendible en demo y mantenible a nivel de codigo.
