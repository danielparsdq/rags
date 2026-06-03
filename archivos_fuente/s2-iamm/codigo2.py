# ==========================================
# codigo2 - Ingesta de imágenes a ChromaDB (Forzando Coseno)
# ==========================================
import torch
import open_clip  
import chromadb
import os
from PIL import Image

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
MODELO_CLIP = "ViT-B-32"  
DISPOSITIVO = "cuda"      
RUTA_IMAGENES = "./imagenes_manual" 
NOMBRE_BD = "bd_semana2"

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo2")
print("="*50)

if not os.path.exists(RUTA_IMAGENES):
    os.makedirs(RUTA_IMAGENES)
    print(f"\n[!] Se creó la carpeta '{RUTA_IMAGENES}'.")
    print("[!] Por favor, ponga 2 o 3 imágenes .jpg allí y vuelva a ejecutar este script.")
    exit()

print(f"\n[1] Cargando modelo CLIP ({MODELO_CLIP}) en dispositivo: {DISPOSITIVO}...")
modelo, _, preprocesador = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo = modelo.to(DISPOSITIVO)
print("    [✓] Modelo CLIP cargado.")

print(f"\n[2] Conectando a Base de Datos Vectorial ({NOMBRE_BD})...")
cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")

# ---> CAMBIO CLAVE AQUÍ: Forzamos la métrica "cosine" <---
coleccion = cliente.get_or_create_collection(
    name="manuales_tecnicos", 
    metadata={"hnsw:space": "cosine"} 
)
print("    [✓] Base de datos lista (Métrica: Coseno).")

archivos = [f for f in os.listdir(RUTA_IMAGENES) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if len(archivos) == 0:
    print(f"\n[!] No se encontraron imágenes en '{RUTA_IMAGENES}'.")
    exit()

print(f"\n[3] Procesando {len(archivos)} imágenes...")
lista_vectores = []
datos_metadatos = []  
lista_ids = []

for archivo in archivos:
    ruta_completa = os.path.join(RUTA_IMAGENES, archivo)
    try:
        imagen = Image.open(ruta_completa).convert("RGB")
        tensor_imagen = preprocesador(imagen).unsqueeze(0).to(DISPOSITIVO)
        
        with torch.no_grad():
            vector = modelo.encode_image(tensor_imagen)
            vector /= vector.norm(dim=-1, keepdim=True)
            vector_np = vector.cpu().numpy().flatten().tolist()
            
        texto_simulado = f"Documento técnico correspondiente a la imagen {archivo}"
        
        lista_vectores.append(vector_np)
        datos_metadatos.append({"archivo": archivo, "texto": texto_simulado}) 
        lista_ids.append(archivo)
        print(f"    [✓] Vector extraído: {archivo} (Dimensiones: {len(vector_np)})")
        
    except Exception as e:
        print(f"    [✗] Error procesando {archivo}: {e}")

if lista_vectores:
    print(f"\n[4] Guardando vectores en ChromaDB...")
    coleccion.upsert(
        embeddings=lista_vectores,
        documents=[m["texto"] for m in datos_metadatos],
        metadatas=datos_metadatos,  
        ids=lista_ids
    )
    print(f"    [✓] Ingesta completada. {len(lista_vectores)} documentos almacenados.")

print("\n" + "="*50)
print("FIN DE codigo2")
print("="*50)