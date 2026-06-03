# ==========================================
# codigo7 - RAG Multimodal: Audio (Voz) a Texto
# ==========================================
# INSTALACIÓN REQUERIDA: (Requiere Whisper y todo lo anterior)
# pip install openai-whisper
# pip install open_clip_torch
# pip install chromadb
# pip install requests

import torch
import whisper
import open_clip
import chromadb
import requests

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

# ---> ACCIÓN: Grabe un audio con su celular preguntando algo de lo que sabemos (ej. "cómo limpio el filtro de aire")
# ---> Guárdelo en la misma carpeta y ponga el nombre aquí:
RUTA_AUDIO_CONSULTA = "pregunta_p7.mp3" #"./dialogo.mp3" #https://www.online-convert.com/

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo7 - RAG POR VOZ")
print("="*50)

# 1. Cargar modelos
print(f"\n[1] Cargando modelos (Whisper + CLIP) en {DISPOSITIVO}...")
modelo_whisper = whisper.load_model(MODELO_WHISPER, device=DISPOSITIVO)
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)

cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Sistema listo.")

def rag_por_voz(ruta_audio):
    # FASE 1: ESCUCHAR (Whisper)
    print(f"\n[2] Escuchando audio del usuario: {ruta_audio}...")
    try:
        resultado = modelo_whisper.transcribe(ruta_audio, language="es", fp16=False)
        pregunta_usuario = resultado["text"].strip()
        print(f"    -> El usuario dijo: \"{pregunta_usuario}\"")
    except Exception as e:
        return f"Error al escuchar el audio: {e}"

    # FASE 2: COMPRENDER Y BUSCAR (CLIP + ChromaDB)
    print("    -> Buscando en la base de datos vectorial...")
    tokens = tokenizador([pregunta_usuario[:200]]).to(DISPOSITIVO)
    
    with torch.no_grad():
        vector_pregunta = modelo_clip.encode_text(tokens)
        vector_pregunta /= vector_pregunta.norm(dim=-1, keepdim=True)
        vector_pregunta_np = vector_pregunta.cpu().numpy().flatten()
        
    resultados = coleccion.query(query_embeddings=[vector_pregunta_np], n_results=1)
    documento_recuperado = resultados['documents'][0][0]
    distancia = resultados['distances'][0][0]
    similitud = 1.0 - distancia 
    
    print(f"    -> Similitud del Coseno: {similitud:.2f}")
    
    if similitud < UMBRAL_SIMILITUD:
        return "Lo siento, escuché su pregunta, pero no encontré información relevante en los manuales."

    # FASE 3: RESPONDER (Ollama RAG)
    print("    -> Contexto encontrado. Generando respuesta...")
    prompt_rag = f"""
Eres un asistente técnico. Respondiste a una pregunta que te hizo un operario por voz.
Responde ÚNICAMENTE con la información del contexto.
CONTEXTO: {documento_recuperado}
PREGUNTA DEL OPERARIO: {pregunta_usuario}
RESPUESTA:"""
    
    url_ollama = f"http://{HOST_OLLAMA}:{PUERTO_OLLAMA}/api/generate"
    payload = {"model": MODELO_OLLAMA, "prompt": prompt_rag, "stream": False}
    
    try:
        resp = requests.post(url_ollama, json=payload, timeout=60)
        if resp.status_code == 200:
            return resp.json()["response"].strip()
        else:
            return f"Error en Ollama: {resp.status_code}"
    except Exception as e:
        return f"Error de conexión: {e}"

# ==========================================
# EJECUCIÓN
# ==========================================
if __name__ == "__main__":
    respuesta_final = rag_por_voz(RUTA_AUDIO_CONSULTA)
    
    print("\n" + "="*50)
    print("RESPUESTA DEL SISTEMA A LA VOZ:")
    print("-" * 50)
    print(respuesta_final)
    print("="*50)