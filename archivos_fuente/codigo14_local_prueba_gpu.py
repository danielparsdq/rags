# codigo14_local_prueba_gpu.py
# ==========================================
# PRUEBA LOCAL - VERSION FINAL DE PULIDO
# ==========================================
# REQUISITOS: pip install gradio requests faster-whisper sounddevice numpy scipy Pillow torch open-clip-torch chromadb
# ==========================================

import os
import gc
import torch
import requests
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from scipy.signal import resample
from scipy.io import wavfile
from PIL import Image
import chromadb
import open_clip
import gradio as gr
import io
import base64
import subprocess
import threading

# ==========================================
# CONFIGURACION DE MODELOS Y HARDWARE
# ==========================================
HOST_OLLAMA = "http://localhost:11434"

MODELO_WHISPER = "base" 
MODELO_VISION = "moondream"       
MODELO_RAZONAMIENTO = "tinyllama" 

DURACION_ESCUCHA_SEGUNDOS = 5
DISPOSITIVO_ENTRADA_HEADSET = 28 
DISPOSITIVO_SALIDA_JABRA = None    
FRECUENCIA_HARDWARE = 48000      
FRECUENCIA_PIPER = 22050           

RUTA_DB = "./db_multimodal_s3"
NOMBRE_COLECCION = "manual_tecnico"
ARCHIVO_TEMPORAL_WAV = "temp_audio_fix.wav"

# ==========================================
# INICIALIZACION
# ==========================================
print("="*60)
print("PRUEBA LOCAL - PULIDO FINAL")
print("="*60)

if torch.cuda.is_available():
    DISPOSITIVO = "cuda"
    print("GPU detectada")
else:
    DISPOSITIVO = "cpu"
    print("ADVERTENCIA: Usando CPU.")

print(f"Cargando Whisper ({MODELO_WHISPER})...")
try:
    whisper_model = WhisperModel(MODELO_WHISPER, device="cpu", compute_type="int8")
    print("Whisper listo.")
except Exception as e:
    print(f"ERROR CRITICO Whisper: {e}")
    exit(1)

if not os.path.exists(RUTA_DB):
    print(f"ERROR: No se encuentra {RUTA_DB}")
    exit(1)

print("Cargando OpenCLIP y ChromaDB...")
modelo_clip, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
modelo_clip.to(DISPOSITIVO)
modelo_clip.eval()
tokenizer = open_clip.get_tokenizer('ViT-B-32')

cliente_chroma = chromadb.PersistentClient(path=RUTA_DB)
coleccion = cliente_chroma.get_or_create_collection(name=NOMBRE_COLECCION, metadata={"hnsw:space": "cosine"})
print(f"Base de datos cargada ({coleccion.count()} fragmentos).")
print("="*60)

# ==========================================
# FUNCIONES DE AUDIO
# ==========================================
def _tarea_reproducir_piper(audio_raw):
    try:
        sd.play(np.frombuffer(audio_raw, dtype=np.int16), samplerate=FRECUENCIA_PIPER, device=DISPOSITIVO_SALIDA_JABRA) 
        sd.wait()
    except Exception as e:
        print(f"[ERROR TTS EN HILO] {e}")

def hablar_al_operario(texto):
    if not texto: return
    try:
        comando = [r"C:\piper\piper.exe", '--model', r"C:\piper\es_ES-sharvard-medium.onnx", '--output-raw']
        proceso = subprocess.Popen(comando, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=r"C:\piper")
        audio_raw = proceso.communicate(input=texto.encode())[0]
        
        if audio_raw:
            hilo_audio = threading.Thread(target=_tarea_reproducir_piper, args=(audio_raw,))
            hilo_audio.start()
    except Exception as e:
        print(f"[ERROR TTS] {e}")

def escuchar_operario():
    fs = FRECUENCIA_HARDWARE
    print("\n[AUDIO] Grabando 48kHz...")
    grabacion = sd.rec(int(DURACION_ESCUCHA_SEGUNDOS * fs), samplerate=fs, channels=1, dtype='float32', device=DISPOSITIVO_ENTRADA_HEADSET)
    sd.wait() 
    
    grabacion = grabacion.flatten()
    if np.max(np.abs(grabacion)) < 0.01: 
        return ""

    print("[AUDIO] Convirtiendo a 16kHz con techo de seguridad (0.9)...")
    num_muestras_16k = int(len(grabacion) * 16000 / fs)
    audio_16k = resample(grabacion, num_muestras_16k).astype(np.float32)
    
    pico_maximo = np.max(np.abs(audio_16k))
    if pico_maximo > 0.001:
        audio_16k = (audio_16k / pico_maximo) * 0.9 

    print("[AUDIO] Guardando WAV temporal...")
    audio_int16 = (audio_16k * 32767).astype(np.int16)
    wavfile.write(ARCHIVO_TEMPORAL_WAV, 16000, audio_int16)

    print("[AUDIO] Transcribiendo desde archivo...")
    segments, _ = whisper_model.transcribe(ARCHIVO_TEMPORAL_WAV, beam_size=5, language="es", vad_filter=False)
    texto = "".join([seg.text for seg in segments]).strip()
    print(f"[STT] Escuchado: '{texto}'")
    return texto

# ==========================================
# FUNCIONES DE VISION Y RAG
# ==========================================
def imagen_a_base64(imagen_pil):
    buffer = io.BytesIO()
    imagen_pil.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def buscar_en_manual(texto_consulta):
    tokens = tokenizer([texto_consulta])
    with torch.no_grad():
        v_txt = modelo_clip.encode_text(tokens)
        v_txt /= v_txt.norm(dim=-1, keepdim=True)
    vector_final = v_txt.cpu().numpy().flatten().tolist()

    resultados = coleccion.query(query_embeddings=[vector_final], n_results=1)
    if not resultados['documents'][0]: return "Sin resultados en el manual.", ""
    contexto = resultados['documents'][0][0]
    similitud = 1 - resultados['distances'][0][0]
    return contexto, f"Similitud: {similitud:.2f}"

def llamar_ollama(modelo, prompt, imagen_b64=None, timeout=90):
    payload = {"model": modelo, "prompt": prompt, "stream": False, "options": {"temperature": 0.1}}
    if imagen_b64:
        payload["images"] = [imagen_b64]
    try:
        r = requests.post(f"{HOST_OLLAMA}/api/generate", json=payload, timeout=timeout)
        return r.json().get("response", "Error LLM")
    except Exception as e:
        print(f"\n[ERROR DETALLADO DEL MODELO {MODELO}]: {str(e)[:150]}\n")
        return f"Error: {str(e)[:50]}"

# ==========================================
# FUNCION PRINCIPAL GRADIO
# ==========================================
def flujo_gradio(imagen_entrada):
    logs = "[INICIO] Procesamiento\n"
    
    logs += "1. Escuchando audio...\n"
    texto_operario = escuchar_operario()
    logs += f"   Escuchado: {texto_operario}\n"
    
    if not texto_operario:
        return "No se detecto voz.", "", logs

    logs += "2. Buscando en manual...\n"
    contexto, similitud_txt = buscar_en_manual(texto_operario)
    logs += f"   {similitud_txt}\n"

    logs += "3. Analizando vision...\n"
    descripcion_visual = "No se proporcionó imagen."
    if imagen_entrada is not None:
        logs += "   Imagen recibida en Python. Procesando...\n"
        imagen_b64 = imagen_a_base64(imagen_entrada)
        vision_resp = llamar_ollama(MODELO_VISION, "Describe el equipo en 8 palabras.", imagen_b64, timeout=60)
        # CAMBIO: Revelar el error de visión en los logs en lugar de ocultarlo
        if "Error" in vision_resp:
            logs += f"   FALLO DE VISION: {vision_resp}\n"
        else:
            descripcion_visual = vision_resp
    logs += f"   Vision: {descripcion_visual}\n"

    logs += f"4. Razonamiento final ({MODELO_RAZONAMIENTO})...\n"
    
    # CAMBIO CLAVE: Modificar el final del prompt para evitar que tinyllama lo continúe como una lista
    prompt_final = f"""Eres un asistente técnico de mantenimiento. Basándote en el manual, indica brevemente qué hacer.
    
MANUAL:
{contexto}

OPERARIO: {texto_operario}
CAMARA: {descripcion_visual}

Respuesta directa del asistente:"""
    
    respuesta_final = llamar_ollama(MODELO_RAZONAMIENTO, prompt_final)
    logs += f"   Resultado IA: {respuesta_final}\n"
    logs += "5. Enviando a Piper en segundo plano...\n"

    hablar_al_operario(respuesta_final)
    if DISPOSITIVO == "cuda": torch.cuda.empty_cache()
    gc.collect()

    return texto_operario, respuesta_final, logs

# ==========================================
# INTERFAZ GRADIO
# ==========================================
with gr.Blocks(title="Asistente Multimodal Estable") as interfaz:
    gr.Markdown("""
    ### Asistente Multimodal Local (Pulido Final)
    - La voz suena en segundo plano sin congelar la página.
    - **Camara:** Haz clic en la imagen para capturar.
    - **Subir:** Arrastra la foto y asegúrate de hacer clic en la miniatura.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            imagen_entrada = gr.Image(sources=["webcam", "upload"], label="Camara o Subir Foto", type="pil")
            btn_accion = gr.Button("Escuchar, Ver y Actuar", variant="primary")
        with gr.Column(scale=2):
            txt_escuchado = gr.Textbox(label="Voz Captada", lines=2)
            txt_respuesta = gr.Textbox(label="Respuesta Final", lines=4)
            txt_logs = gr.Textbox(label="Logs Consola", lines=12)

    btn_accion.click(fn=flujo_gradio, inputs=[imagen_entrada], outputs=[txt_escuchado, txt_respuesta, txt_logs])

if __name__ == "__main__":
    print(f"\nINICIANDO INTERFAZ - http://localhost:7864")
    print("="*60)
    interfaz.launch(server_name="0.0.0.0", server_port=7864)