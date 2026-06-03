# ==========================================
# codigo6 - Ingesta de Audio a través de Whisper
# ==========================================
# INSTALACIÓN REQUERIDA (Si no lo tuvo en la Semana 1):
# pip install openai-whisper
# pip install open_clip_torch
# pip install chromadb

import torch
import whisper
import open_clip
import chromadb

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
MODELO_CLIP = "ViT-B-32"
MODELO_WHISPER = "base" # "tiny", "base", "small". Usamos "base" para buena precisión sin saturar la GPU
DISPOSITIVO = "cuda"        
NOMBRE_BD = "bd_semana2" # Misma base de datos unificada

# ---> Ponga aquí una ruta a un archivo de audio suyo (mp3, wav, m4a) <---
RUTA_AUDIO_PRUEBA = "./dialogo.mp3" 

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo6 - PUENTE DE AUDIO")
print("="*50)

# 1. Cargar modelos
print(f"\n[1] Cargando Whisper en {DISPOSITIVO}...")
modelo_whisper = whisper.load_model(MODELO_WHISPER, device=DISPOSITIVO)
print("    [✓] Whisper listo.")

print(f"\n[2] Cargando CLIP en {DISPOSITIVO}...")
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)
print("    [✓] CLIP listo.")

# 2. Transcribir Audio a Texto (Semana 1)
print(f"\n[3] Transcribiendo audio: {RUTA_AUDIO_PRUEBA}...")
try:
    resultado_whisper = modelo_whisper.transcribe(RUTA_AUDIO_PRUEBA, language="es", fp16=False)
    texto_transcrito = resultado_whisper["text"].strip()
    print(f"    [✓] Transcripción exitosa:")
    print(f"    -> \"{texto_transcrito}\"")
except Exception as e:
    print(f"    [✗] Error al transcribir: {e}")
    print("    Asegúrese de que el archivo de audio exista en la ruta especificada.")
    exit()

# 3. Vectorizar el Texto transcrito (Semana 2)
print(f"\n[4] Vectorizando la transcripción con CLIP...")
tokens = tokenizador([texto_transcrito[:200]]).to(DISPOSITIVO) # Cortamos por si es muy largo

with torch.no_grad():
    vector_audio = modelo_clip.encode_text(tokens)
    vector_audio /= vector_audio.norm(dim=-1, keepdim=True)
    vector_np = vector_audio.cpu().numpy().flatten().tolist()

# 4. Guardar en la Base de Datos unificada
print(f"\n[5] Guardando en la Base de Datos Vectorial...")
cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")

id_audio = "audio_001"
coleccion.upsert(
    embeddings=[vector_np],
    documents=[f"Transcripción de audio: {texto_transcrito}"],
    ids=[id_audio]
)

print(f"    [✓] Ingesta completada. El audio ahora es buscable junto a las imágenes y textos.")

print("\n" + "="*50)
print("FIN DE codigo6")
print("="*50)