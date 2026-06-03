# ==========================================
# codigo9 - Asistente de Voz en Tiempo Real (Estable)
# ==========================================
# INSTALACIÓN REQUERIDA:
# pip install sounddevice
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
import sounddevice as sd
import numpy as np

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

FRECUENCIA_MUESTREO = 16000      
DURACION_GRABACION_SEG = 6       

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo9 - ASISTENTE ESTABLE")
print("="*50)

print(f"\n[1] Cargando modelos (Whisper + CLIP) en {DISPOSITIVO}...")
modelo_whisper = whisper.load_model(MODELO_WHISPER, device=DISPOSITIVO)
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)

cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Sistema de IA listo.")

def escuchar_microfono(duracion_segundos, fs):
    print(f"\n    [🎤] Escuchando {duracion_segundos} segundos...")
    grabacion = sd.rec(int(duracion_segundos * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait() 
    return grabacion.flatten()

# ==========================================
# BUCLE PRINCIPAL
# ==========================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("SISTEMA ACTIVO. Diga 'salir' para terminar.")
    print("="*50)

    while True:
        audio_np = escuchar_microfono(DURACION_GRABACION_SEG, FRECUENCIA_MUESTREO)
        
        resultado = modelo_whisper.transcribe(audio_np, language="es", fp16=False)
        pregunta_usuario = resultado["text"].strip()
        
        # ---> PARCHE ANTIFANTASMAS: Ignorar si no se dijo nada <---
        if not pregunta_usuario:
            print("    [!] Silencio detectado. No se procesa.")
            continue

        print(f"    -> Usted dijo: \"{pregunta_usuario}\"")
        
        if "salir" in pregunta_usuario.lower():
            print("\n[*] Apagando asistente...")
            break
            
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
            texto_respuesta = "Lo siento, no encontré información en los manuales."
        else:
            print("    -> Generando respuesta...")
            prompt_rag = f"""Contexto de ayuda: {documento_recuperado}
Pregunta: {pregunta_usuario}
Respuesta corta en español:"""
            
            url_ollama = f"http://{HOST_OLLAMA}:{PUERTO_OLLAMA}/api/generate"
            payload = {"model": MODELO_OLLAMA, "prompt": prompt_rag, "stream": False}
            
            try:
                resp = requests.post(url_ollama, json=payload, timeout=60)
                if resp.status_code == 200:
                    texto_respuesta = resp.json()["response"].strip()
                else:
                    texto_respuesta = "Error de conexión."
            except Exception as e:
                texto_respuesta = "Error de conexión."

        print(f"    -> Texto: {texto_respuesta}")
        
        # ---> PARCHE DE AUDIO: Reiniciar motor en CADA ciclo para evitar bloqueo de Windows <---
        try:
            import pyttsx3
            motor_voz = pyttsx3.init()
            # Configurar voz rápida
            voces = motor_voz.getProperty('voices')
            for v in voces:
                if 'spanish' in v.name.lower() or 'es-' in v.id.lower():
                    motor_voz.setProperty('voice', v.id)
                    break
            motor_voz.setProperty('rate', 180)
            
            motor_voz.say(texto_respuesta)
            motor_voz.runAndWait()
            del motor_voz # Forzar la liberación de la memoria
            print("    [🔊] Audio reproducido.")
        except Exception as e:
            print(f"    [✗] Error de voz: {e}")
        
        print("-" * 50)

    print("\n" + "="*50)
    print("FIN DE codigo9")
    print("="*50)