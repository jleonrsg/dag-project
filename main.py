from pathlib import Path
from typing import Any, Dict, List, Literal

# Carga variables de entorno desde el fichero .env situado junto a este script.
# Esto permite configurar el proyecto sin hardcodear valores sensibles o rutas.
from dotenv import load_dotenv

# FastAPI se usa como backend HTTP principal del proyecto.
# Se importan también utilidades para errores, CORS, servir ficheros y estáticos.
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Pydantic valida automáticamente el cuerpo JSON recibido en /chat.
from pydantic import BaseModel

# Uvicorn permite ejecutar la app FastAPI como servidor ASGI.
import uvicorn

# Punto de entrada al pipeline unificado del sistema.
# Desde aquí se delega toda la lógica de decisión y ejecución al orquestador.
from orchestrator import run_unified_pipeline

# Se cargan las variables de entorno usando como referencia la carpeta actual del proyecto.
# Así evitamos depender del directorio desde el que se haya lanzado el proceso.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Modos válidos expuestos por la API y la interfaz.
# "auto" delega la decisión en el orquestador.
# "basic", "agent" y "advanced" fuerzan manualmente el motor.
Mode = Literal["auto", "basic", "agent", "advanced"]


# Modelo de petición esperado por el endpoint /chat.
# - message: texto principal del usuario
# - history: historial conversacional simplificado
# - mode: modo solicitado desde frontend o terminal
class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]] = []
    mode: Mode = "auto"


# Se crea la aplicación FastAPI principal.
# El título es el nombre visible de la API en documentación automática si se usa.
app = FastAPI(title="Asistente RAG Técnico Unificado")

# Configuración CORS abierta para facilitar pruebas locales entre frontend y backend.
# En un entorno productivo esta política debería restringirse más.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rutas base del proyecto:
# - BASE_DIR: carpeta donde vive este main.py
# - ASSETS_DIR: recursos estáticos opcionales (css, js, imágenes, etc.)
# - INDEX_FILE: HTML principal que actúa como frontend
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
INDEX_FILE = BASE_DIR / "index.html"

# Si existe la carpeta de assets, se expone como contenido estático bajo /assets.
# Esto permite servir frontend y backend desde el mismo proceso FastAPI.
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


# Endpoint raíz.
# Si existe index.html, devuelve la interfaz web.
# Si no existe, devuelve una respuesta JSON mínima para indicar que el backend está activo.
@app.get("/")
def root():
    if INDEX_FILE.exists():
        return FileResponse(str(INDEX_FILE))
    return {"ok": True, "message": "Backend unificado activo"}


# Endpoint simple de healthcheck.
# Útil para validar rápidamente desde navegador, curl o scripts que el backend está levantado.
@app.get("/health")
def health():
    return {"ok": True, "service": "rag-unified-backend"}


# Endpoint informativo con los modos disponibles.
# Sirve como ayuda rápida para desarrollo, pruebas manuales o inspección del sistema.
@app.get("/modes")
def modes():
    return {
        "default": "auto",
        "available": ["auto", "basic", "agent", "advanced"],
        "description": {
            "auto": "Selecciona motor automáticamente según la pregunta.",
            "basic": "RAG local sobre Chroma + LM Studio.",
            "agent": "Agente con tools sobre LM Studio.",
            "advanced": "Pipeline ampliado con reescritura, web y discrepancias.",
        },
    }


# Endpoint principal de conversación.
# Recibe el mensaje, historial y modo solicitado.
# Toda la lógica real se delega a run_unified_pipeline() para mantener este fichero limpio.
@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    try:
        return run_unified_pipeline(
            message=req.message,
            history=req.history,
            mode=req.mode,
        )
    except Exception as e:
        # Cualquier error no controlado del pipeline se transforma en HTTP 500
        # para que el frontend pueda detectarlo como fallo de backend.
        raise HTTPException(status_code=500, detail=str(e))


# Permite ejecutar este fichero directamente con "python main.py".
# En ese caso se arranca Uvicorn escuchando en todas las interfaces por el puerto 8000.
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)