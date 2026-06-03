# codigo13_escaner_visual.py
# ==========================================
# ESCANER VISUAL - VLM SIMULADO
# EJECUTAR EN OFICINA (GPU) O MACBOOK (RAM)
# ==========================================
# REQUISITOS: pip install gradio open-clip-torch chromadb requests Pillow numpy
# ==========================================

import torch
import requests
import numpy as np
from PIL import Image
import chromadb
import open_clip
import gradio as gr
import os

# ==========================================
# CONFIGURACION
# ==========================================
if torch.cuda.is_available():
    DISPOSITIVO = "cuda"
    print("Usando GPU CUDA")
elif torch.backends.mps.is_available():
    DISPOSITIVO = "mps"
    print("Usando MPS (Apple)")
else:
    DISPOSITIVO = "cpu"
    print("Usando CPU")

HOST_OLLAMA = "http://localhost:11434"
MODELO_LLM = "tinyllama"
UMBRAL_ROBUSTEZ = 0.25
RUTA_DB = "./db_multimodal_s3"

print("="*60)
print("ESCANER VISUAL - VW GOL 2021")
print("="*60)
print(f"Hardware: {DISPOSITIVO}")
print("="*60)

# ==========================================
# INICIALIZACION
# ==========================================
print("\nCargando OpenCLIP...")
modelo_clip, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)
modelo_clip.to(DISPOSITIVO)
tokenizer = open_clip.get_tokenizer('ViT-B-32')

print("Conectando a ChromaDB...")
cliente = chromadb.PersistentClient(path=RUTA_DB)
coleccion = cliente.get_or_create_collection(
    name="manual_tecnico",
    metadata={"hnsw:space": "cosine"}
)

total_docs = coleccion.count()
print(f"Documentos en BD: {total_docs}")

if total_docs == 0:
    print("BASE DE DATOS VACIA")
    print("Ejecuta codigo00 primero")
    exit(1)

# ==========================================
# FUNCION PRINCIPAL
# ==========================================
def analizar_imagen(imagen):
    if imagen is None:
        return "Suba una imagen", ""
    
    try:
        # Convertir a PIL
        if isinstance(imagen, np.ndarray):
            if imagen.dtype == np.uint8:
                img = Image.fromarray(imagen)
            else:
                img = Image.fromarray((imagen * 255).astype(np.uint8))
        else:
            img = imagen
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Vectorizar imagen
        tensor = preprocess(img).unsqueeze(0).to(DISPOSITIVO)
        with torch.no_grad():
            v = modelo_clip.encode_image(tensor)
            v /= v.norm(dim=-1, keepdim=True)
        
        # Buscar texto similar
        resultados = coleccion.query(
            query_embeddings=[v.cpu().numpy().flatten().tolist()],
            n_results=1
        )
        
        if not resultados['documents'][0]:
            return "No se encontro informacion visual similar", ""
        
        similitud = 1 - resultados['distances'][0][0]
        ctx = resultados['documents'][0][0]
        
        caja = f"Fragmento recuperado:\n{ctx}\n\nSimilitud visual: {similitud:.2f}"
        
        if similitud < UMBRAL_ROBUSTEZ:
            return f"Baja confianza ({similitud:.2%}) - No se puede responder", caja
        
        # Consultar LLM
        prompt = f"Contexto: {ctx}\nPregunta: Que se observa en esta imagen?\nRespuesta:"
        
        r = requests.post(
            f"{HOST_OLLAMA}/api/generate",
            json={"model": MODELO_LLM, "prompt": prompt, "stream": False},
            timeout=60
        )
        
        return r.json().get("response", "Error"), caja
        
    except Exception as e:
        return f"Error: {str(e)}", ""

# ==========================================
# INTERFAZ
# ==========================================
with gr.Blocks(title="Escaner Visual - VW Gol") as interfaz:
    gr.Markdown(f"""
    ### Escaner Visual (VLM Simulado)
    
    Hardware: {DISPOSITIVO.upper()}
    Documentos: {total_docs}
    
    Sube una foto del manual. El sistema busca texto similar y responde.
    """)
    
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(label="Foto del manual", type="pil")
            btn = gr.Button("Analizar Imagen", variant="primary")
            salida = gr.Textbox(label="Respuesta", lines=6)
        with gr.Column():
            caja = gr.Textbox(label="Caja de Cristal", lines=12)
    
    btn.click(fn=analizar_imagen,