# ==============================================================================
# cierre05_agente_fusion_robusto.py
# CIERRE MODULAR: FUSION MULTIMODAL Y FIABILIDAD OPERATIVA
# ==============================================================================
# REQUISITOS RECOMENDADOS PARA EXPERIENCIA COMPLETA:
# pip install chromadb requests pymupdf sentence-transformers pyttsx3 sounddevice openai-whisper
# ==============================================================================

import os
import sys
import json
import requests
import chromadb
import base64
import re

# ==========================================
# CONFIGURACION
# ==========================================
OLLAMA_HOST = "http://localhost:11434" # Cambiar si usas red
MODELO_CEREBRO = "llama3.2:3b"        # Modelo ideal para orquestar (soporta JSON)
MODELO_VISION = "moondream"           # Modelo de vision (S1)
MODELO_RESPUESTA = "tinyllama"        # Modelo para redactar
RUTA_DB = "./db_cierre_s4"            # Base de datos independiente para el cierre
IMAGEN_PRUEBA = "test_imagen.jpg"     # Imagen por defecto
NOMBRE_COLECCION = "documentos_pdf"

ESTADO_AUDIO = {"stt_disponible": False, "tts_disponible": False}

# ==========================================
# S3: LOGICA INTELIGENTE DE PDF Y MEMORIA
# ==========================================

def buscar_pdf_en_directorio():
    """Escanea la carpeta actual y encuentra archivos PDF automaticamente."""
    archivos = [f for f in os.listdir('.') if f.lower().endswith('.pdf')]
    
    if len(archivos) == 1:
        print("[S3 - PDF] Archivo detectado automaticamente: " + archivos[0])
        return archivos[0]
    elif len(archivos) > 1:
        print("[S3 - PDF] Se encontraron multiples PDFs en esta carpeta:")
        for i, nombre in enumerate(archivos):
            print("  " + str(i+1) + ". " + nombre)
        seleccion = input("[S3 - PDF] Seleccione el numero (o pulse ENTER para usar datos de prueba): ").strip()
        if seleccion.isdigit() and 1 <= int(seleccion) <= len(archivos):
            return archivos[int(seleccion)-1]
    return None

def procesar_pdf_usuario(ruta_pdf):
    """Extrae texto de un PDF del usuario."""
    try:
        import fitz 
    except ImportError:
        print("[ERROR] Falta PyMuPDF. Ejecute: pip install PyMuPDF")
        return None
        
    print("[S3 - PDF] Abriendo documento y extrayendo texto...")
    textos_limpios = []
    try:
        doc = fitz.open(ruta_pdf)
        for num_pag in range(len(doc)):
            texto = doc[num_pag].get_text()
            if len(texto.strip()) > 50:
                textos_limpios.append(texto)
        doc.close()
        print("[S3 - PDF] Extraccion completada (" + str(len(textos_limpios)) + " paginas utiles).")
        return textos_limpios
    except Exception as e:
        print("[ERROR] Fallo al leer el PDF: " + str(e))
        return None

def crear_base_vectorial_desde_textos(lista_textos):
    """Vectoriza los textos y los guarda en ChromaDB."""
    print("[S3 - MEMORIA] Preparando base de datos vectorial...")
    cliente = chromadb.PersistentClient(path=RUTA_DB)
    
    try:
        cliente.delete_collection(NOMBRE_COLECCION)
    except:
        pass
        
    embed_fn = None
    try:
        from sentence_transformers import SentenceTransformer
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        print("[S3 - MEMORIA] Usando embeddings locales (all-MiniLM-L6-v2).")
    except ImportError:
        print("[S3 - MEMORIA] ADVERTENCIA: SentenceTransformer no encontrado. Usando defecto de ChromaDB.")
        
    coleccion = cliente.create_collection(name=NOMBRE_COLECCION, embedding_function=embed_fn)
    
    fragmentos, ids, metadatos = [], [], []
    tamano_fragmento = 600
    solapamiento = 50
    
    for i, texto in enumerate(lista_textos):
        inicio = 0
        while inicio < len(texto):
            fin = inicio + tamano_fragmento
            fragmento = texto[inicio:fin].strip()
            if fin < len(texto):
                ultimo_punto = fragmento.rfind('.')
                if ultimo_punto > tamano_fragmento // 2:
                    fragmento = fragmento[:ultimo_punto + 1]
                    fin = inicio + ultimo_punto + 1
            if len(fragmento) > 30:
                fragmentos.append(fragmento)
                ids.append(f"frag_{i}_{len(fragmentos)}")
                metadatos.append({"doc": i})
            inicio = fin - solapamiento
            
    print("[S3 - MEMORIA] Vectorizando " + str(len(fragmentos)) + " fragmentos...")
    
    # FIABILIDAD OPERATIVA: Adaptabilidad a versiones de ChromaDB (metadatas vs metadata)
    if fragmentos:
        try:
            coleccion.add(documents=fragmentos, ids=ids, metadatas=metadatos)
        except TypeError:
            print("[S3 - MEMORIA] Detectada version antigua de ChromaDB. Adaptando sintaxis...")
            coleccion.add(documents=fragmentos, ids=ids, metadata=metadatos)
            
    print("[S3 - MEMORIA] Base de datos lista (" + str(coleccion.count()) + " vectores).")
    return cliente

def asegurar_base_de_datos_fallback():
    """Crea base de datos minima si no hay PDF."""
    cliente = chromadb.PersistentClient(path=RUTA_DB)
    try:
        coleccion = cliente.get_collection(NOMBRE_COLECCION)
        if coleccion.count() > 0: return cliente
    except: pass
        
    print("[S3 - MEMORIA] Creando base de datos de emergencia...")
    datos = [
        "El filtro de aceite hidraulico debe cambiarse cada 500 horas de operacion.",
        "Para apagar el motor de emergencia, jale la palbra roja hacia atras.",
        "El codigo de error E-04 indica sobrecalentamiento del motor.",
    ]
    
    coleccion = cliente.create_collection(name=NOMBRE_COLECCION)
    metadatos_fb = [{"fuente": "fallback"} for _ in datos]
    
    try:
        coleccion.add(ids=[f"d_{i}" for i in range(len(datos))], documents=datos, metadatas=metadatos_fb)
    except TypeError:
        coleccion.add(ids=[f"d_{i}" for i in range(len(datos))], documents=datos, metadata=metadatos_fb)
        
    return cliente

# ==========================================
# S2: GESTION DE AUDIO (INTENTO ACTIVO Y DEGRADACION)
# ==========================================

def inicializar_audio():
    """Intenta cargar el audio. Si falla por cualquier motivo, degrada con seguridad."""
    print("[S2 - AUDIO] Verificando hardware de voz...")
    
    try:
        import pyttsx3
        ESTADO_AUDIO["tts_disponible"] = True
        print("[S2 - AUDIO] TTS (pyttsx3) listo.")
    except Exception as e:
        ESTADO_AUDIO["tts_disponible"] = False
        print("[S2 - AUDIO] TTS deshabilitado: " + str(e)[:50])
        
    try:
        import sounddevice as sd
        import whisper
        ESTADO_AUDIO["stt_disponible"] = True
        print("[S2 - AUDIO] STT (Whisper + sounddevice) listo.")
    except Exception as e:
        ESTADO_AUDIO["stt_disponible"] = False
        print("[S2 - AUDIO] STT deshabilitado (modo teclado activo). Motivo: " + str(e)[:60])

def escuchar_entrada():
    if ESTADO_AUDIO["stt_disponible"]:
        try:
            import sounddevice as sd
            from scipy.io import wavfile
            import whisper
            import numpy as np
            
            print("\n[S2 - STT] Escuchando (5 segundos)...")
            fs = 16000
            grabacion = sd.rec(int(5 * fs), samplerate=fs, channels=1, dtype='float32')
            sd.wait()
            
            if float(np.max(np.abs(grabacion))) < 0.01:
                print("[S2 - STT] Silencio detectado. Cambiando a teclado.")
                return input("[TECLADO] Escriba su consulta: ")
                
            wavfile.write("temp.wav", fs, (grabacion * 32767).astype(np.int16))
            modelo = whisper.load_model("tiny")
            resultado = modelo.transcribe("temp.wav", language="es", fp16=False)
            texto = resultado["text"].strip()
            print("[S2 - STT] Escuchado: " + texto)
            return texto
        except Exception as e:
            print("[S2 - STT] Error de hardware: " + str(e)[:40] + ". Modo teclado.")
            
    return input("\n[TECLADO] Escriba su consulta: ")

def hablar_salida(texto):
    print("\n[RESPUESTA FINAL]: " + texto)
    if ESTADO_AUDIO["tts_disponible"]:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            engine.say(texto)
            engine.runAndWait()
        except: pass

# ==========================================
# S1 Y S3: HERRAMIENTAS DEL AGENTE
# ==========================================

def herramienta_analizar_imagen(ruta_imagen):
    if not os.path.exists(ruta_imagen): return "ERROR: DATO_INCOMPLETO. No hay imagen."
    try:
        with open(ruta_imagen, "rb") as img_file:
            imagen_b64 = base64.b64encode(img_file.read()).decode('utf-8')
        payload = {"model": MODELO_VISION, "prompt": "Describa esta pieza brevemente.", "stream": False, "images": [imagen_b64]}
        r = requests.post(OLLAMA_HOST + "/api/generate", json=payload, timeout=15)
        return r.json().get("response", "No pude procesar.")
    except requests.exceptions.Timeout: return "ERROR: FALLO_DE_TIEMPO en vision."
    except Exception as e: return "ERROR: FALLO_DE_VISION. " + str(e)[:50]

def herramienta_buscar_manual(cliente_db, query):
    try:
        coleccion = cliente_db.get_collection(NOMBRE_COLECCION)
        resultados = coleccion.query(query_texts=[query], n_results=2)
        if not resultados['documents'][0]: return "ERROR: DATO_INCOMPLETO. Sin fragmentos."
        if resultados['distances'][0][0] > 1.5: return "ERROR: DATO_INCOMPLETO. Similitud muy baja."
        return "\n".join(resultados['documents'][0])
    except Exception as e: return "ERROR: FALLO_DE_SISTEMA. " + str(e)[:50]

# ==========================================
# S4: EL CEREBRO ORQUESTADOR
# ==========================================

def cerebro_multimodal(texto_usuario, cliente_db, modelo_cerebro="tinyllama", ruta_imagen="test_imagen.jpg", tiene_imagen=False):
    prompt_sistema = """Eres un cerebro orquestador. Decide que herramienta usar.
1. "buscar_manual": Procedimientos, especificaciones, errores.
2. "analizar_imagen": SOLO si el operario menciona que ve algo o hay imagen.
3. "responder_directo": Saludos o temas fuera de lugar.
Responde SOLO con JSON: {"razonamiento": "motivo", "herramienta": "nombre", "parametro": "texto_o_null"}"""

    try:
        payload = {"model": modelo_cerebro, "prompt": prompt_sistema + "\nOperario: " + texto_usuario, "stream": False, "format": "json", "options": {"temperature": 0.0}}
        r = requests.post(OLLAMA_HOST + "/api/generate", json=payload, timeout=10)
        match = re.search(r'\{.*\}', r.json().get("response", ""), re.DOTALL)
        if not match: raise ValueError("JSON invalido.")
        
        decision = json.loads(match.group(0))
        herramienta = decision.get("herramienta", "responder_directo")
        parametro = decision.get("parametro")
        
        print("[CEREBRO] Razonamiento: " + decision.get("razonamiento", "N/A"))
        print("[CEREBRO] Herramienta: " + herramienta)
        
    except requests.exceptions.Timeout: return "Modulo de razonamiento supero el tiempo limite."
    except Exception as e: 
        print("[CEREBRO] Error de logica: " + str(e)[:40])
        return "Sistema en modo degradado."

    resultado = ""
    if herramienta == "buscar_manual": resultado = herramienta_buscar_manual(cliente_db, parametro)
    elif herramienta == "analizar_imagen":
        if tiene_imagen: resultado = herramienta_analizar_imagen(ruta_imagen)
        else: resultado = "ERROR: Se pidio vision sin imagen."
    elif herramienta == "responder_directo": return "Entendido. Monitoreando sistemas."

    if "ERROR: DATO_INCOMPLETO" in resultado or "ERROR: FALLO" in resultado:
        return "Falta de datos o fallo detectado. Reportando a ingenieria."

    try:
        prompt_final = "Basado en: '" + resultado + "', responde breve a: '" + texto_usuario + "'"
        r2 = requests.post(OLLAMA_HOST + "/api/generate", json={"model": MODELO_RESPUESTA, "prompt": prompt_final, "stream": False}, timeout=30)
        return r2.json().get("response", "Informacion procesada.")
    except: return "Informacion localizada, pero fallo la sintesis."

# ==========================================
# BUCLE PRINCIPAL (CON CHEQUEO PRE-VUELO)
# ==========================================

def main():
    print("="*70)
    print("CIERRE MODULAR: FUSION MULTIMODAL Y FIABILIDAD OPERATIVA")
    print("="*70)
    
    # 1. Verificar conexion con Ollama
    try:
        r = requests.get(OLLAMA_HOST + "/api/tags", timeout=3)
        print("[SISTEMA] Conexion con Ollama establecida.")
    except:
        print("[FALLO CRITICO] No se puede conectar a Ollama en " + OLLAMA_HOST)
        sys.exit(1)

    # 2. Chequeo Pre-vuelo de Modelos (Gestion de Riesgos)
    print("\n[SEGURIDAD] Ejecutando chequeo pre-vuelo de modelos...")
    modelos_instalados = r.json().get("models", [])
    nombres_modelos = [m.get("name", "") for m in modelos_instalados]
    
    if MODELO_VISION not in nombres_modelos and "moondream" not in nombres_modelos:
        print("[ADVERTENCIA] El modelo de vision '" + MODELO_VISION + "' no esta instalado.")
        print("[ADVERTENCIA] La herramienta de vision fallara. Ejecute: ollama pull moondream")
        
    # Usamos tinyllama como cerebro por defecto para garantizar velocidad
    modelo_cerebro_a_usar = "tinyllama" 
    if MODELO_CEREBRO in nombres_modelos:
        modelo_cerebro_a_usar = MODELO_CEREBRO
    else:
        print("[SEGURIDAD] '" + MODELO_CEREBRO + "' no encontrado. Degradando cerebro a 'tinyllama'.")

    # 3. Calentamiento del Modelo (Warm-up)
    print("[SISTEMA] Calentando modelo de razonamiento (puede tardar unos segundos)...")
    try:
        requests.post(
            OLLAMA_HOST + "/api/generate", 
            json={"model": modelo_cerebro_a_usar, "prompt": "ok", "stream": False}, 
            timeout=120
        )
        print("[SISTEMA] Modelo de razonamiento calentado y listo.")
    except Exception as e:
        print("[FALLO CRITICO] No se pudo cargar el modelo de razonamiento: " + str(e))
        sys.exit(1)

    # 4. Proceso de Memoria Vectorial (S3)
    print("\n" + "-"*70)
    print("PASO 1: MEMORIA VECTORIAL (Semana 3)")
    print("-"*70)
    
    pdf_encontrado = buscar_pdf_en_directorio()
    cliente_db = None
    
    if pdf_encontrado:
        textos = procesar_pdf_usuario(pdf_encontrado)
        if textos:
            cliente_db = crear_base_vectorial_desde_textos(textos)
    
    if not cliente_db:
        print("\n[SISTEMA] No se usara PDF. Cargando base de prueba.")
        cliente_db = asegurar_base_de_datos_fallback()

    # 5. Proceso de Audio (S2)
    print("\n" + "-"*70)
    print("PASO 2: SUBSISTEMA DE VOZ (Semana 2)")
    print("-"*70)
    inicializar_audio()
    
    # 6. Loop del Agente (S4)
    print("\n" + "="*70)
    print("SISTEMA LISTO. Escriba 'salir' para terminar.")
    print("Consejo: Escriba 'Mira esta imagen' para activar S1,")
    print("o pregunte algo del documento para activar S3.")
    print("="*70)

    while True:
        entrada = escuchar_entrada()
        if entrada.lower() in ['salir', 'exit']: break
        if not entrada.strip(): continue
            
        usar_imagen = False
        ruta_imagen_actual = IMAGEN_PRUEBA
        
        if any(p in entrada.lower() for p in ["imagen", "foto", "mira", "veo"]):
            print("[S1 - VISION] Flujo visual activado.")
            ruta_imagen_input = input("[S1 - VISION] Ingrese el nombre de la imagen (ej: asiento.jpg) o pulse ENTER para cancelar: ").strip()
            
            if ruta_imagen_input and os.path.exists(ruta_imagen_input):
                usar_imagen = True
                ruta_imagen_actual = ruta_imagen_input
                print("[S1 - VISION] Imagen cargada en memoria: " + ruta_imagen_actual)
            else:
                print("[S1 - VISION] Imagen no encontrada o cancelado. Se procesara sin vision.")
                usar_imagen = False
        
        respuesta = cerebro_multimodal(entrada, cliente_db, modelo_cerebro_a_usar, ruta_imagen_actual, tiene_imagen=usar_imagen)
        hablar_salida(respuesta)

if __name__ == "__main__":
    main()