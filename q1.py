# pip install requests
"""
Contexto: Elegir automáticamente el mejor nivel de cuantización según RAM libre.
Nota: Cuando es remoto, la RAM que se mide es la de la máquina que ejecuta Python
      (Windows). Para medir la RAM de la Mac se necesitaría una llamada remota o
      presuponer que la Mac tiene más recursos. En este ejemplo, si es remoto,
      asumimos un mínimo de 8GB (ajustable).
"""
import requests
import psutil

OLLAMA_HOST = "localhost"   # Cambiar a IP de Mac para remoto
BASE_URL = f"http://{OLLAMA_HOST}:11434"
REMOTO = (OLLAMA_HOST != "localhost")   # True si estamos accediendo remotamente

def ram_disponible_gb():
    if REMOTO:
        # Si es remoto, no podemos medir la RAM de la Mac fácilmente.
        # Suponemos que la Mac tiene al menos 8GB libres (ajusta según tu caso)
        return 10.0   # valor fijo conservador
    else:
        return psutil.virtual_memory().available / (1024**3)

def mejor_cuantizacion():
    ram = ram_disponible_gb()
    if ram > 8:
        return "q8_0"
    elif ram > 4:
        return "q5_K_M"
    else:
        return "q4_0"

def asegurar_modelo(modelo):
    r = requests.post(f"{BASE_URL}/api/show", json={"model": modelo})
    if r.status_code != 200:
        print(f"Descargando {modelo} en {OLLAMA_HOST}...")
        requests.post(f"{BASE_URL}/api/pull", json={"model": modelo})

def generar(prompt, modelo):
    payload = {"model": modelo, "prompt": prompt, "stream": False}
    resp = requests.post(f"{BASE_URL}/api/generate", json=payload)
    return resp.json()["response"]

if __name__ == "__main__":
    base = "llama3.2:1b"
    quant = mejor_cuantizacion()
    modelo_final = f"{base}-{quant}"
    print(f"Modo: {'REMOTO (Mac)' if REMOTO else 'LOCAL (Windows)'}")
    print(f"RAM considerada: {ram_disponible_gb():.1f} GB → usando {modelo_final}")
    asegurar_modelo(modelo_final)
    respuesta = generar("Explica la cuantización INT4 en una frase.", modelo_final)
    print("\nRespuesta:", respuesta)