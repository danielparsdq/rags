# ==========================================
# codigo4 - Motor RAG Multimodal (Imagen a Texto)
# ==========================================
# INSTALACIÓN REQUERIDA: (Mismas de codigo3)
# pip install open_clip_torch
# pip install requests

import torch
import open_clip
import chromadb
import requests
from PIL import Image

# ==========================================
# PARÁMETROS DE CONFIGURACIÓN
# ==========================================
MODELO_CLIP = "ViT-B-32"
DISPOSITIVO = "cuda"        
MODELO_OLLAMA = "tinyllama" 
HOST_OLLAMA = "localhost"
PUERTO_OLLAMA = "11434"
NOMBRE_BD = "bd_semana2"
UMBRAL_SIMILITUD = 0.20 # Ajustado a 0.20 tras lo aprendido en codigo3

# ---> ACCIÓN OBLIGATORIA: Ponga aquí el nombre exacto de una de sus imágenes <---
RUTA_IMAGEN_PRUEBA = "./imagenes_manual/gatos1.png" 

# ==========================================
# CÓDIGO EJECUTABLE
# ==========================================
print("="*50)
print("INICIO DE codigo4 - RAG MULTIMODAL")
print("="*50)

# 1. Inicializar componentes
print(f"\n[1] Cargando CLIP ({DISPOSITIVO}) y conectando a BD...")
modelo_clip, _, preprocesador = open_clip.create_model_and_transforms(MODELO_CLIP, pretrained='openai')
modelo_clip = modelo_clip.to(DISPOSITIVO)

cliente = chromadb.PersistentClient(path=f"./{NOMBRE_BD}")
coleccion = cliente.get_collection(name="manuales_tecnicos")
print("    [✓] Sistema listo.")

def analizar_imagen_rag(ruta_imagen):
    print(f"\n[2] Procesando imagen: {ruta_imagen}")
    
    try:
        imagen = Image.open(ruta_imagen).convert("RGB")
    except Exception as e:
        return f"Error al abrir la imagen. ¿Escribió bien el nombre en RUTA_IMAGEN_PRUEBA? Detalle: {e}"

    # FASE 1: Vectorizar la IMAGEN (en lugar de texto)
    # CLIP "mira" la foto y la convierte en un vector de 512 dimensiones
    tensor_imagen = preprocesador(imagen).unsqueeze(0).to(DISPOSITIVO)
    
    with torch.no_grad():
        vector_imagen = modelo_clip.encode_image(tensor_imagen)
        vector_imagen /= vector_imagen.norm(dim=-1, keepdim=True)
        vector_imagen_np = vector_imagen.cpu().numpy().flatten()
        
    # FASE 2: Buscar en la Base de Datos Vectorial usando el vector de la imagen
    print("    -> Calculando similitud visual contra la base de datos...")
    resultados = coleccion.query(query_embeddings=[vector_imagen_np], n_results=1)
    documento_recuperado = resultados['documents'][0][0]
    distancia = resultados['distances'][0][0]
    similitud = 1.0 - distancia 
    
    print(f"    -> Similitud visual encontrada: {similitud:.2f}")
    
    # FASE 3: Freno de seguridad
    if similitud < UMBRAL_SIMILITUD:
        return "La imagen enviada no tiene similitud con ningún documento en la base de datos técnica."
        
    print(f"    -> Contexto recuperado: {documento_recuperado}")
    
    # FASE 4: Generación Multimodal
    # Nota pedagógica: Ollama (TinyLlama) es CIEGO. No ve la imagen.
    # Le pasamos el vector de la imagen solo para buscar, pero le inyectamos el texto recuperado.
    prompt_rag = f"""
Eres un asistente técnico. Un operario acaba de enviar una fotografía.
Basándote ÚNICAMENTE en el siguiente contexto técnico extraído de nuestros manuales, 
indica a qué documento corresponde la foto que acaba de llegar.
Si el contexto no lo explica, indícalo.

CONTEXTO DEL MANUAL:
{documento_recuperado}

RESPUESTA DEL ASISTENTE:"""
    
    url_ollama = f"http://{HOST_OLLAMA}:{PUERTO_OLLAMA}/api/generate"
    payload = {"model": MODELO_OLLAMA, "prompt": prompt_rag, "stream": False}
    
    try:
        print("    -> Enviando contexto al LLM para generar respuesta...")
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
    respuesta_final = analizar_imagen_rag(RUTA_IMAGEN_PRUEBA)
    
    print("\n" + "="*50)
    print("RESPUESTA DEL SISTEMA MULTIMODAL:")
    print("-" * 50)
    print(respuesta_final)
    print("="*50)