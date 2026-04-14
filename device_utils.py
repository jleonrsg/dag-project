import os

# Helper pequeño pero importante del proyecto.
# Su objetivo es decidir de forma robusta si los embeddings deben ejecutarse
# en CPU o en GPU ("cuda"), evitando errores típicos de compatibilidad.
def pick_embed_device(default: str = "auto") -> str:
    """Devuelve 'cpu' o 'cuda' de forma robusta.

    Reglas:
    - EMBED_DEVICE=cpu|cuda|auto tiene prioridad.
    - Si CUDA_VISIBLE_DEVICES="" => cpu.
    - Si torch/cuda no está disponible o falla => cpu.
    - Si la GPU tiene compute capability < 7.0 => cpu.
      Esto evita fallos típicos con GPUs antiguas (p.ej. GTX 970, sm_52)
      y builds modernas de PyTorch.
    """
    # Lee la preferencia desde variable de entorno.
    # Si no existe, usa el valor por defecto recibido por parámetro.
    requested = (os.getenv("EMBED_DEVICE", default) or default).strip().lower()

    # Si el usuario ha fijado explícitamente cpu o cuda, se respeta tal cual.
    if requested in {"cpu", "cuda"}:
        return requested

    # Si CUDA_VISIBLE_DEVICES está vacío, se interpreta que no hay GPU utilizable
    # para este proceso, así que se fuerza CPU.
    if os.getenv("CUDA_VISIBLE_DEVICES", None) == "":
        return "cpu"

    try:
        # Se importa torch de forma dinámica para no romper si no está disponible
        # o si hay un problema puntual en el entorno.
        import torch

        # Si PyTorch no detecta CUDA disponible, se usa CPU.
        if not torch.cuda.is_available():
            return "cpu"

        try:
            # Se consulta la compute capability de la primera GPU visible.
            # Esto permite descartar GPUs demasiado antiguas para ciertos wheels
            # modernos de PyTorch/CUDA.
            major, minor = torch.cuda.get_device_capability(0)
        except Exception:
            # Si incluso esta comprobación falla, se opta por CPU por seguridad.
            return "cpu"

        # PyTorch moderno suele requerir sm_70+ para muchos wheels CUDA.
        # Si la GPU no alcanza ese nivel, se evita usarla para reducir fallos.
        if (major, minor) < (7, 0):
            return "cpu"

        # Si todo lo anterior es correcto, ya se puede usar CUDA.
        return "cuda"
    except Exception:
        # Cualquier error inesperado en importación o detección vuelve a CPU.
        return "cpu"