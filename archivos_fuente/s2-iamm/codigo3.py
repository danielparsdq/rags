# ==========================================
# codigo3 - Motor RAG Texto-a-Texto (Métrica Corregida)
# ==========================================
import torch
import open_clip
import chromadb
import requests

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
MODELO_CLIP = "ViT-B-32"
DISPOSITIVO = "cuda"        
MODELO_OLLAMA = "tinyllama" 
HOST_OLLAMA = "localhost"
PUERTO_OLLAMA = "11434"
NOMBRE_BD = "bd_semana2"
UMBRAL_SIMILITUD = 0.20 #0.15      # Umbral bajo porque nuestros textos de prueba son cortos

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo3")
print("="*50)

print(f"\n[1] Cargando CLIP ({DISPOSITIVO}) y conectando a BD...")
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)

cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Sistema listo.")

def consultar_rag(pregunta_usuario):
    print(f"\n[2] Consulta del usuario: '{pregunta_usuario}'")
    
    # FASE 1: Vectorizar la pregunta
    tokens = tokenizador([pregunta_usuario]).to(DISPOSITIVO)
    with torch.no_grad():
        vector_pregunta = modelo_clip.encode_text(tokens)
        vector_pregunta /= vector_pregunta.norm(dim=-1, keepdim=True)
        vector_pregunta_np = vector_pregunta.cpu().numpy().flatten()
        
    # FASE 2: Buscar en la Base de Datos Vectorial
    resultados = coleccion.query(query_embeddings=[vector_pregunta_np], n_results=1)
    documento_recuperado = resultados['documents'][0][0]
    
    # ---> CAMBIO CLAVE AQUÍ: En ChromaDB con espacio "cosine", distance = 1 - similitud
    distancia = resultados['distances'][0][0]
    similitud = 1.0 - distancia 
    
    print(f"    -> Distancia matemática: {distancia:.2f}")
    print(f"    -> Similitud del Coseno: {similitud:.2f}")
    
    # FASE 3: Evaluar y Generar (RAG)
    if similitud < UMBRAL_SIMILITUD:
        return "Lo siento, no encontré información relevante en los manuales para responder eso."
        
    print(f"    -> Contexto recuperado: {documento_recuperado}")
    
    prompt_rag = f"""
Eres un asistente técnico. Responde ÚNICAMENTE con la información del contexto.
CONTEXTO: {documento_recuperado}
PREGUNTA: {pregunta_usuario}
RESPUESTA:"""
    
    url_ollama = f"http://{HOST_OLLAMA}:{PUERTO_OLLAMA}/api/generate"
    payload = {"model": MODELO_OLLAMA, "prompt": prompt_rag, "stream": False}
    
    try:
        resp = requests.post(url_ollama, json=payload, timeout=30)
        if resp.status_code == 200:
            return resp.json()["response"].strip()
        else:
            return f"Error en Ollama: {resp.status_code}"
    except Exception as e:
        return f"Error de conexión: {e}"

# Ejecutamos dos pruebas para ver la diferencia
print(f"\n[3] Ejecutando pruebas RAG...")

print("\n" + "-"*50)
print("PRUEBA A: Pregunta semánticamente similar")
print("-"*50)
resp_a = consultar_rag("archivo técnico de una imagen") # Semánticamente cercano a lo que guardamos
print("RESPUESTA:", resp_a)

print("\n" + "-"*50)
print("PRUEBA B: Pregunta fuera de dominio")
print("-"*50)
resp_b = consultar_rag("receta de cocina para hacer pastel") # Totalmente fuera de contexto
print("RESPUESTA:", resp_b)

print("\n" + "="*50)
print("FIN DE codigo3")
print("="*50)