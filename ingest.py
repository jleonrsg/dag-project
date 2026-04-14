import os
import shutil
from pathlib import Path
from typing import List

# Carga variables de entorno desde el fichero .env del proyecto.
# Esto permite parametrizar rutas y ajustes sin tocar el código.
from dotenv import load_dotenv

# Loaders y utilidades de LangChain para:
# - leer PDFs y textos planos
# - generar embeddings
# - persistir un vectorstore Chroma
# - fragmentar los documentos en chunks
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Helper propio para decidir automáticamente si los embeddings se calculan
# en CPU o GPU según el entorno disponible.
from device_utils import pick_embed_device

# Se cargan las variables del .env tomando como referencia la carpeta donde
# está este script, evitando depender del directorio desde el que se lanza.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Parámetros de configuración del proceso de ingesta.
# Todos admiten override desde variables de entorno para facilitar pruebas.
DOCS_PATH = os.getenv("DOCS_PATH", "./docs")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
RECREATE_CHROMA = os.getenv("RECREATE_CHROMA", "false").strip().lower() in {"1", "true", "yes", "si", "sí"}

def discover_files(base_path: str) -> List[Path]:
    # Descubre recursivamente todos los archivos soportados dentro de la carpeta
    # documental. Actualmente se indexan PDFs y TXT.
    base = Path(base_path)
    if not base.exists():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {base.resolve()}")

    files: List[Path] = []
    for ext in ("*.pdf", "*.txt"):
        files.extend(base.rglob(ext))
    return sorted(files)

def load_documents(files: List[Path]):
    # Carga el contenido documental en memoria usando el loader adecuado
    # según el tipo de fichero.
    docs = []
    for file_path in files:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            # PyPDFLoader devuelve una lista de documentos, normalmente una
            # entrada por página con su metadata asociada.
            loader = PyPDFLoader(str(file_path))
            docs.extend(loader.load())
        elif suffix == ".txt":
            # TextLoader carga el contenido completo del TXT manteniendo
            # metadatos básicos como la ruta de origen.
            loader = TextLoader(str(file_path), encoding="utf-8")
            docs.extend(loader.load())
    return docs

def build_embeddings():
    # Construye el modelo de embeddings que se utilizará para vectorizar
    # los chunks antes de persistirlos en Chroma.
    device = pick_embed_device()
    print(f"Embedding device seleccionado: {device}")
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": False},
    )

def main():
    # Punto de entrada del script de ingesta.
    # Su responsabilidad es:
    # 1) descubrir archivos
    # 2) cargarlos
    # 3) fragmentarlos en chunks
    # 4) generar embeddings
    # 5) persistir el vectorstore Chroma
    files = discover_files(DOCS_PATH)
    if not files:
        raise RuntimeError(
            f"No se encontraron archivos PDF/TXT en {Path(DOCS_PATH).resolve()}"
        )

    print("Archivos detectados:")
    for f in files:
        print(f" - {f}")

    documents = load_documents(files)
    print(f"Documentos cargados: {len(documents)}")

    # El splitter divide cada documento en fragmentos manejables para mejorar
    # la recuperación semántica posterior en el sistema RAG.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    print(f"Chunks generados: {len(chunks)}")

    db_dir = Path(CHROMA_DIR)
    if RECREATE_CHROMA and db_dir.exists():
        # Opción útil cuando se quiere reconstruir la base vectorial desde cero
        # tras cambiar el corpus o la estrategia de chunking.
        print(f"Eliminando vectorstore existente en: {db_dir}")
        shutil.rmtree(db_dir, ignore_errors=True)

    embeddings = build_embeddings()

    # Persistencia del vectorstore en disco.
    # A partir de este momento el backend podrá reutilizar ./chroma_db
    # sin tener que reindexar en cada ejecución.
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_dir),
    )

    print(f"Vectorstore persistido en: {CHROMA_DIR}")
    print(f"Modelo de embeddings: {EMBED_MODEL}")
    print(f"chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")

    if chunks:
        # Muestra una metadata real como referencia rápida para depuración
        # y para verificar qué información se conserva por chunk.
        print("Ejemplo de metadata del primer chunk:")
        print(chunks[0].metadata)

if __name__ == "__main__":
    # Permite ejecutar este script directamente con:
    # python ingest.py
    main()