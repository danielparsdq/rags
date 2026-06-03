# codigo12b_servidor_local.py
# ==========================================
# SERVIDOR LOCAL - EJECUTAR EN OFICINA (GPU) O MACBOOK (RAM)
# TIENE LLM LOCAL Y BASE DE DATOS LOCAL
# ==========================================
# REQUISITOS: pip install gradio open-clip-torch chromadb requests
# ==========================================

import torch
import requests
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
NOMBRE_COLECCION = "manual_tecnico"

print("="*60)
print("SERVIDOR LOCAL - VW GOL 2021")
print("="*60)
print(f"Hardware: {DISPOSITIVO}")
print(f"LLM: {HOST_OLLAMA}")a
print(f"BD: {RUTA_DB}")
print("="*60)

# ==========================================
# VERIFICAR BD
# ==========================================
if not os.path.exists(RUTA_DB):
    print(f"\nERROR: No se encuentra la BD en {RUTA_DB}")
    print("Ejecuta codigo00_ingerir_gol_oficina.py primero")
    exit(1)

# ==========================================
# INICIALIZACION
# ==========================================
print("\nCargando OpenCLIP...")
modelo_clip, _, _ = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)
modelo_clip.to(DISPOSITIVO)
tokenizer = open_clip.get_tokenizer('ViT-B-32')

print("Conectando a ChromaDB...")
cliente = chromadb.PersistentClient(path=RUTA_DB)
coleccion = cliente.get_or_create_collection(
    name=NOMBRE_COLECCION,
    metadata={"hnsw:space": "cosine"}
)

total_docs = coleccion.count()
print(f"Documentos en BD: {total_docs}")

if total_docs == 0:
    print("BASE DE DATOS VACIA")
    print("Ejecuta codigo00_ingerir_gol_oficina.py primero")
    exit(1)

# ==========================================
# FUNCIONES
# ==========================================
def vectorizar(texto):
    tokens = tokenizer([texto])
    with torch.no_grad():
        v = modelo_clip.encode_text(tokens)
        v /= v.norm(dim=-1, keepdim=True)
    return v.cpu().numpy().flatten().tolist()

def consultar(pregunta):
    if not pregunta.strip():
        return "", ""
    
    # Buscar
    v = vectorizar(pregunta)
    resultados = coleccion.query(query_embeddings=[v], n_results=1)
    
    distancia = resultados['distances'][0][0]
    similitud = 1 - distancia
    ctx = resultados['documents'][0][0]
    
    caja = f"Fragmento recuperado:\n{ctx}\n\nSimilitud: {similitud:.2f}"
    
    if similitud < UMBRAL_ROBUSTEZ:
        return "PROTOCOLO DE ROBUSTEZ: Informacion insuficiente.", caja
    
    # Consultar LLM local
    prompt = f"Informacion: {ctx}\nPregunta: {pregunta}\nRespuesta en espanol:"
    
    try:
        r = requests.post(
            f"{HOST_OLLAMA}/api/generate",
            json={"model": MODELO_LLM, "prompt": prompt, "stream": False},
            timeout=120
        )
        return r.json().get("response", "Error"), caja
    except Exception as e:
        return f"Error LLM: {str(e)}", caja

# ==========================================
# INTERFAZ
# ==========================================
with gr.Blocks(title="Servidor RAG - VW Gol") as interfaz:
    gr.Markdown(f"""
    ### Servidor RAG Multimodal
    
    Hardware: {DISPOSITIVO.upper()}
    Modelo: {MODELO_LLM}
    Documentos: {total_docs}
    
    Este servidor procesa las consultas localmente.
    Otros equipos pueden conectarse via Tailscale.
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            entrada = gr.Textbox(label="Pregunta", lines=3)
            btn = gr.Button("Consultar", variant="primary")
            salida = gr.Textbox(label="Respuesta", lines=6)
        with gr.Column(scale=1):
            caja = gr.Textbox(label="Caja de Cristal", lines=12)
    
    btn.click(fn=consultar, inputs=entrada, outputs=[salida, caja])

if __name__ == "__main__":
    print("\nSERVIDOR INICIADO")
    print(f"URL local: http://localhost:7862")
    print("="*60)
    interfaz.launch(server_name="0.0.0.0", server_port=7862)