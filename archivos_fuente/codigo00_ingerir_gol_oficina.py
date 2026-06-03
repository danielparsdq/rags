# codigo00_ingerir_gol_oficina.py
# ==========================================
# INGESTA DEL MANUAL - EJECUTAR EN PC DE OFICINA (12GB + GPU)
# ESTE SCRIPT SE EJECUTA UNA SOLA VEZ
# ==========================================
# REQUISITOS: pip install pymupdf chromadb open-clip-torch torch
# ==========================================

import gc
import fitz
import chromadb
import torch
import open_clip
import time
import os
import shutil

# ==========================================
# CONFIGURACION
# ==========================================
RUTA_PDF = "manual_gol_2020.pdf"
CHUNK_SIZE = 180
CHUNK_OVERLAP = 40
RUTA_DB = "./db_multimodal_s3"
NOMBRE_COLECCION = "manual_tecnico"

# Detectar GPU
if torch.cuda.is_available():
    DISPOSITIVO = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU detectada: {gpu_name} ({gpu_mem:.1f}GB)")
elif torch.backends.mps.is_available():
    DISPOSITIVO = "mps"
    print("MPS detectado (Apple)")
else:
    DISPOSITIVO = "cpu"
    print("Usando CPU - sera lento")

print("="*60)
print("INGESTA DEL MANUAL VW GOL 2021")
print("="*60)
print(f"PDF: {RUTA_PDF}")
print(f"Fragmentos: {CHUNK_SIZE} chars, overlap: {CHUNK_OVERLAP}")
print("="*60)

start_total = time.time()

# Verificar que el PDF existe
if not os.path.exists(RUTA_PDF):
    print(f"\nERROR: No se encuentra {RUTA_PDF}")
    print("Coloca el archivo manual_gol_2020.pdf en esta carpeta")
    exit(1)

# ==========================================
# PASO 1: EXTRAER TEXTO COMPLETO
# ==========================================
print("\n[1/5] Extrayendo texto del PDF...")
start = time.time()

doc = fitz.open(RUTA_PDF)
texto = ""
for pagina in doc:
    texto += pagina.get_text()
doc.close()

print(f"      {len(texto)} caracteres extraidos")
print(f"      Tiempo: {time.time() - start:.1f} seg")

# ==========================================
# PASO 2: TROCEAR CON SOLAPAMIENTO
# ==========================================
print("\n[2/5] Troceando en fragmentos...")
start = time.time()

chunks = []
inicio = 0
while inicio < len(texto):
    fin = inicio + CHUNK_SIZE
    chunk = texto[inicio:fin].strip()
    if chunk:
        chunks.append(chunk)
    inicio += CHUNK_SIZE - CHUNK_OVERLAP

total_chunks = len(chunks)
print(f"      {total_chunks} fragmentos generados")
print(f"      Tiempo: {time.time() - start:.1f} seg")

# Liberar memoria del texto crudo
del texto
gc.collect()

# ==========================================
# PASO 3: CARGAR OPENCLIP
# ==========================================
print("\n[3/5] Cargando OpenCLIP...")
start = time.time()

modelo_clip, _, _ = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)
modelo_clip.to(DISPOSITIVO)
tokenizer = open_clip.get_tokenizer('ViT-B-32')
modelo_clip.eval()

print(f"      Modelo cargado en: {DISPOSITIVO}")
print(f"      Tiempo: {time.time() - start:.1f} seg")

# ==========================================
# PASO 4: PREPARAR CHROMADB
# ==========================================
print("\n[4/5] Preparando base de datos...")
start = time.time()

# Limpiar BD anterior para empezar fresco
if os.path.exists(RUTA_DB):
    print("      Eliminando base de datos anterior...")
    shutil.rmtree(RUTA_DB)

cliente_chroma = chromadb.PersistentClient(path=RUTA_DB)

coleccion = cliente_chroma.create_collection(
    name=NOMBRE_COLECCION,
    metadata={"hnsw:space": "cosine"}
)
print(f"      Coleccion creada")
print(f"      Tiempo: {time.time() - start:.1f} seg")

# ==========================================
# PASO 5: VECTORIZAR E INYECTAR
# ==========================================
print("\n[5/5] Vectorizando e inyectando...")
start = time.time()

batch_size = 128 if DISPOSITIVO == "cuda" else 32
total_procesados = 0

for i in range(0, total_chunks, batch_size):
    batch_texts = chunks[i:i+batch_size]
    
    # Vectorizar
    tokens = tokenizer(batch_texts)
    with torch.no_grad():
        vector_batch = modelo_clip.encode_text(tokens)
        vector_batch /= vector_batch.norm(dim=-1, keepdim=True)
    
    vector_np = vector_batch.cpu().numpy()
    
    # IDs unicos
    batch_ids = [f"gol_{i+j}" for j in range(len(batch_texts))]
    batch_metas = [{"fuente": "manual_gol_2020", "batch": i//batch_size} 
                   for j in range(len(batch_texts))]
    
    # Guardar
    coleccion.add(
        documents=batch_texts,
        embeddings=vector_np,
        ids=batch_ids,
        metadatas=batch_metas
    )
    
    total_procesados += len(batch_texts)
    
    # Progreso
    if (i + batch_size) % 2000 == 0 or (i + batch_size) >= total_chunks:
        porcentaje = (total_procesados / total_chunks) * 100
        print(f"      Procesados {total_procesados} de {total_chunks} ({porcentaje:.1f}%)")
    
    # Limpiar memoria
    del batch_texts, tokens, vector_batch, vector_np
    gc.collect()
    
    if DISPOSITIVO == "cuda":
        torch.cuda.empty_cache()

# ==========================================
# FINAL
# ==========================================
total_en_bd = coleccion.count()

print("\n" + "="*60)
print("INGESTA COMPLETADA EXITOSAMENTE")
print("="*60)
print(f"Total fragmentos en BD: {total_en_bd}")
print(f"Base de datos: {os.path.abspath(RUTA_DB)}")
print(f"Tiempo total: {(time.time() - start_total)/60:.1f} minutos")
print("="*60)

# Mostrar algunos fragmentos
print("\nEjemplo de fragmentos guardados:")
muestra = coleccion.get(limit=3, include=["documents"])
for i, doc in enumerate(muestra['documents']):
    print(f"  {i+1}. {doc[:100]}...")

print("\nPARA COMPARTIR LA BD CON OTROS:")
print(f"   1. Compartir carpeta: {os.path.abspath(RUTA_DB)}")
print(f"   2. En red: \\{os.environ.get('COMPUTERNAME', 'PC-OFICINA')}\db_multimodal_s3")
print(f"   3. Via Tailscale: La IP de esta PC es accesible")