# ==========================================
# codigo5 - Ingesta de Texto Puro a ChromaDB
# ==========================================
# INSTALACIÓN REQUERIDA: (Mismas de codigo2)
# pip install open_clip_torch
# pip install chromadb

import torch
import open_clip
import chromadb

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
MODELO_CLIP = "ViT-B-32"
DISPOSITIVO = "cuda"        
NOMBRE_BD = "bd_semana2" # Usamos la MISMA base de datos del codigo2

# ==========================================
# DATOS SIMULADOS (En la vida real, esto vendría de leer un PDF)
# ==========================================
MANUAL_TECNICO = [
    {
        "id": "txt_mec_001",
        "texto": "Procedimiento para cambiar la bomba de agua: Desconectar la línea principal de presión. Utilizar una llave de 14mm para aflojar los pernos. Retirar la bomba vieja y instalar la nueva con una junta de goma nueva."
    },
    {
        "id": "txt_mec_002",
        "texto": "Mantenimiento del filtro de aire: El filtro debe limpiarse cada 500 horas de operación. Utilizar aire comprimido a una presión máxima de 30 PSI para no dañar el papel del filtro."
    },
    {
        "id": "txt_seg_001",
        "texto": "Protocolo de seguridad eléctrica: Antes de intervenir el panel de control, asegurar que el interruptor principal esté en posición OFF y colocar candados de seguridad (Lockout/Tagout)."
    }
]

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo5 - INGESTA DE TEXTO")
print("="*50)

# 1. Cargar modelo CLIP (Solo necesitamos el modelo y el tokenizador para texto)
print(f"\n[1] Cargando modelo CLIP ({DISPOSITIVO})...")
modelo_clip, _, _ = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)
tokenizador = open_clip.get_tokenizer(MODELO_CLIP)
print("    [✓] Modelo cargado.")

# 2. Conectar a la Base de Datos YA EXISTENTE
print(f"\n[2] Conectando a Base de Datos existente ({NOMBRE_BD})...")
cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Conectado. (Los vectores nuevos se mezclarán con las imágenes previas)")

# 3. Procesar los textos
print(f"\n[3] Vectorizando {len(MANUAL_TECNICO)} párrafos de texto...")
lista_vectores = []
lista_textos = []
lista_ids = []

for parrafo in MANUAL_TECNICO:
    # CLIP tiene un límite de contexto de 77 tokens. Cortamos si es muy largo (por seguridad)
    texto_a_procesar = parrafo["texto"][:200] 
    
    # Tokenizar el texto
    tokens = tokenizador([texto_a_procesar]).to(DISPOSITIVO)
    
    with torch.no_grad():
        # Extraer el vector de TEXTO (no de imagen)
        vector_texto = modelo_clip.encode_text(tokens)
        vector_texto /= vector_texto.norm(dim=-1, keepdim=True)
        vector_np = vector_texto.cpu().numpy().flatten().tolist()
        
    lista_vectores.append(vector_np)
    lista_textos.append(parrafo["texto"])
    lista_ids.append(parrafo["id"])
    
    print(f"    [✓] Vector extraído: {parrafo['id']}")

# 4. Guardar en ChromaDB
if lista_vectores:
    print(f"\n[4] Guardando vectores de texto en ChromaDB...")
    # Nota: Omitimos "metadatas" aquí porque no son obligatorios y simplificamos
    coleccion.upsert(
        embeddings=lista_vectores,
        documents=lista_textos,
        ids=lista_ids
    )
    print(f"    [✓] Ingesta completada. La BD ahora tiene imágenes y texto real.")

print("\n" + "="*50)
print("FIN DE codigo5")
print("="*50)