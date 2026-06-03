# ==========================================
# codigo1 - Prueba de entorno y conexión
# ==========================================
# INSTALACIÓN REQUERIDA:
# pip install requests torch

import requests
import torch

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
HOST_OLLAMA = "localhost"   # Cambiar a IP de Mac si fuera remoto
PUERTO_OLLAMA = "11434"
MODELO_OLLAMA = "tinyllama" # Usamos tinyllama (600MB) para prueba rápida
DISPOSITIVO = "cuda"        # "cuda" para GPU Nvidia, "cpu" para forzar procesador

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo1")
print("="*50)

# 1. Verificar PyTorch y GPU
print(f"\n[1] Verificando hardware (PyTorch)...")
print(f"    Dispositivo solicitado: {DISPOSITIVO}")
if DISPOSITIVO == "cuda" and torch.cuda.is_available():
    print(f"    [✓] GPU DETECTADA: {torch.cuda.get_device_name(0)}")
    print(f"    [✓] Memoria VRAM disponible: {torch.cuda.mem_get_info()[0] / (1024**3):.2f} GB")
elif DISPOSITIVO == "cuda":
    print("    [✗] ADVERTENCIA: Se pidió GPU (cuda) pero NO fue detectada. Se usará CPU.")
    DISPOSITIVO = "cpu"
else:
    print(f"    [✓] Usando CPU según configuración.")

# 2. Verificar conexión con Ollama
url_base = f"http://{HOST_OLLAMA}:{PUERTO_OLLAMA}"
print(f"\n[2] Verificando conexión con Ollama en {url_base}...")
try:
    # Hacemos un ping a la API para ver si responde
    respuesta = requests.get(f"{url_base}/api/tags", timeout=5)
    if respuesta.status_code == 200:
        print("    [✓] Ollama está en línea.")
    else:
        print(f"    [✗] Ollama respondió con código: {respuesta.status_code}")
except requests.exceptions.ConnectionError:
    print("    [✗] ERROR DE CONEXIÓN: No se puede alcanzar Ollama.")
    print("    -> ¿Está ejecutándose Ollama en su Windows?")
    print("    -> Si usa Windows, abra una terminal y escriba 'ollama serve'")
    exit()

# 3. Prueba de inferencia mínima
print(f"\n[3] Enviando prompt de prueba al modelo '{MODELO_OLLAMA}'...")
payload = {"model": MODELO_OLLAMA, "prompt": "Di solo la palabra: exitoso", "stream": False}
try:
    resp = requests.post(f"{url_base}/api/generate", json=payload, timeout=30)
    if resp.status_code == 200:
        resultado = resp.json().get("response", "").strip()
        print(f"    [✓] Respuesta de Ollama: '{resultado}'")
    else:
        print(f"    [✗] Error en la generación: {resp.text}")
except Exception as e:
    print(f"    [✗] Error al generar: {e}")

print("\n" + "="*50)
print("FIN DE codigo1 - Si llegó aquí, el entorno está perfecto.")
print("="*50)