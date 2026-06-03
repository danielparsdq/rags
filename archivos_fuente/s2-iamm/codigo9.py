# ==========================================
# codigo9 - Asistente de Voz en Tiempo Real (Micrófono)
# ==========================================
# INSTALACIÓN REQUERIDA (Se añade sounddevice para el micrófono):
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
import sys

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

# Parámetros de grabación de micrófono
FRECUENCIA_MUESTREO = 16000      # Whisper exige 16kHz obligatoriamente
DURACION_GRABACION_SEG = 6       # Segundos que escuchará el micrófono por pregunta

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo9 - ASISTENTE EN TIEMPO REAL")
print("="*50)

# 1. Cargar modelos de IA
print(f"\n[1] Cargando modelos (Whisper + CLIP) en {DISPOSITIVO}...")
modelo_whisper = whisper.load_model(MODELO_WHISPER, device=DISPOSITIVO)
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)

cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Sistema de IA listo.")

# 2. Función para grabar desde el micrófono
def escuchar_microfono(duracion_segundos, fs):
    print(f"\n    [🎤] Grabando durante {duracion_segundos} segundos. Hable ahora...")
    # Grabar audio directamente en un array de NumPy (float32)
    grabacion = sd.rec(int(duracion_segundos * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait() # Bloquea el script hasta que termine la grabación
    print("    [✓] Fin de la grabación. Procesando...")
    return grabacion.flatten()

# 3. Bucle principal de conversación
if __name__ == "__main__":
    # Inicializamos TTS solo si es necesario (evita crashes de Windows)
    import pyttsx3
    motor_voz = pyttsx3.init()
    voces = motor_voz.getProperty('voices')
    for v in voces:
        if 'spanish' in v.name.lower() or 'es-' in v.id.lower():
            motor_voz.setProperty('voice', v.id)
            break
    motor_voz.setProperty('rate', 170)
    
    print("\n" + "="*50)
    print("SISTEMA ACTIVO. Diga 'salir' para terminar.")
    print("="*50)

    while True:
        # FASE 1: ESCUCHAR EN TIEMPO REAL
        audio_np = escuchar_microfono(DURACION_GRABACION_SEG, FRECUENCIA_MUESTREO)
        
        # Transcribir el array de audio (sin guardar en disco)
        resultado = modelo_whisper.transcribe(audio_np, language="es", fp16=False)
        pregunta_usuario = resultado["text"].strip()
        print(f"    -> Usted dijo: \"{pregunta_usuario}\"")
        
        # Palabra de salida
        if "salir" in pregunta_usuario.lower():
            print("\n[*] Palabra clave detectada. Apagando asistente...")
            break
            
        # FASE 2: BUSCAR EN LA BASE DE DATOS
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
            texto_respuesta = "Lo siento, no encontré información relevante en los manuales para esa pregunta."
        else:
            print("    -> Contexto encontrado. Generando respuesta...")
            # Prompt simplificado (el que funcionó en el alterno)
            prompt_rag = f"""Contexto de ayuda: {documento_recuperado}
Pregunta: {pregunta_usuario}
Respuesta en español:"""
            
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

        # FASE 3: RESPONDER POR VOZ
        print(f"    -> Respuesta: {texto_respuesta}")
        motor_voz.say(texto_respuesta)
        motor_voz.runAndWait()
        
        print("-" * 50)

    print("\n" + "="*50)
    print("FIN DE codigo9")
    print("="*50)