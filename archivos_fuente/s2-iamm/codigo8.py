# ==========================================
# codigo8 - RAG Multimodal: Voz a Voz (Corregido)
# ==========================================
# INSTALACIÓN REQUERIDA:
# pip install openai-whisper
# pip install open_clip_torch
# pip install chromadb
# pip install requests
# pip install pyttsx3

import torch
import whisper
import open_clip
import chromadb
import requests

# IMPORTANTE: No importamos pyttsx3 al inicio para evitar el crash silencioso de Windows
# Se importará dinámicamente más adelante

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
MODELO_CLIP = "ViT-B-32"
MODELO_WHISPER = "base" 
DISPOSITIVO = "cuda"        
MODELO_OLLAMA = "tinyllama" 
HOST_OLLAMA = "localhost"
PUERTO_OLLAMA = "11434"
NOMBRE_BD = "bd_semana2"
UMBRAL_SIMILITUD = 0.20

RUTA_AUDIO_CONSULTA = "./pregunta_p7.mp3" 

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo8 - ASISTENTE DE VOZ")
print("="*50)

# 1. Cargar modelos de IA (Sin tocar el audio todavía)
print(f"\n[1] Cargando modelos (Whisper + CLIP) en {DISPOSITIVO}...")
modelo_whisper = whisper.load_model(MODELO_WHISPER, device=DISPOSITIVO)
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)

cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Sistema de IA listo.")

print("\n[!] Llegué al punto de inicio de la función. Si no imprime lo siguiente, es error de pyttsx3.")

def asistente_voz(ruta_audio):
    # FASE 1: ESCUCHAR
    print(f"\n[2] Escuchando audio del usuario...")
    try:
        resultado = modelo_whisper.transcribe(ruta_audio, language="es", fp16=False)
        pregunta_usuario = resultado["text"].strip()
        print(f"    -> Operario dijo: \"{pregunta_usuario}\"")
    except Exception as e:
        return f"Error al escuchar el audio: {e}"

    # FASE 2: BUSCAR
    print("    -> Buscando en manuales...")
    tokens = tokenizador([pregunta_usuario[:200]]).to(DISPOSITIVO)
    
    with torch.no_grad():
        vector_pregunta = modelo_clip.encode_text(tokens)
        vector_pregunta /= vector_pregunta.norm(dim=-1, keepdim=True)
        vector_pregunta_np = vector_pregunta.cpu().numpy().flatten()
        
    resultados = coleccion.query(query_embeddings=[vector_pregunta_np], n_results=1)
    documento_recuperado = resultados['documents'][0][0]
    distancia = resultados['distances'][0][0]
    similitud = 1.0 - distancia 
    
    print(f"    -> Similitud: {similitud:.2f}")
    
    if similitud < UMBRAL_SIMILITUD:
        texto_respuesta = "Lo siento, escuché su pregunta, pero no tengo información en los manuales."
    else:
        print("    -> Contexto encontrado. Generando respuesta...")
        prompt_rag = f"""
Eres un asistente técnico industrial.
REGLA ABSOLUTA: Debes responder ÚNICAMENTE en español.
Responde ÚNICAMENTE basándote en el siguiente contexto.
CONTEXTO: {documento_recuperado}
PREGUNTA DEL OPERARIO: {pregunta_usuario}
RESPUESTA EN ESPAÑOL:"""
        
        url_ollama = f"http://{HOST_OLLAMA}:{PUERTO_OLLAMA}/api/generate"
        payload = {"model": MODELO_OLLAMA, "prompt": prompt_rag, "stream": False}
        
        try:
            resp = requests.post(url_ollama, json=payload, timeout=60)
            if resp.status_code == 200:
                texto_respuesta = resp.json()["response"].strip()
            else:
                texto_respuesta = "Error de conexión con el servidor de lenguaje."
        except Exception as e:
            texto_respuesta = f"Error de conexión: {e}"

    # FASE 3: RESPONDER (Texto y Voz)
    print("\n" + "="*50)
    print("RESPUESTA DEL SISTEMA:")
    print("-" * 50)
    print(texto_respuesta)
    print("-" * 50)
    
    # ---> INICIALIZACIÓN TARDÍA DEL MOTOR DE VOZ <---
    print("[*] Preparando motor de voz (TTS)...")
    try:
        import pyttsx3
        motor_voz = pyttsx3.init()
        voces = motor_voz.getProperty('voices')
        for v in voces:
            if 'spanish' in v.name.lower() or 'es-' in v.id.lower():
                motor_voz.setProperty('voice', v.id)
                break
        motor_voz.setProperty('rate', 170)
        
        print("[*] Hablando...")
        motor_voz.say(texto_respuesta)
        motor_voz.runAndWait()
        print("[✓] Audio completado.")
    except Exception as e:
        print(f"[✗] Error al intentar hablar: {e}")

# ==========================================
# EJECUCIÓN
# ==========================================
if __name__ == "__main__":
    asistente_voz(RUTA_AUDIO_CONSULTA)
    print("\n" + "="*50)
    print("FIN DE codigo8")
    print("="*50)