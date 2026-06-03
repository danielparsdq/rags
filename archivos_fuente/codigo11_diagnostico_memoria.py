# codigo11_diagnostico_memoria.py
# ==========================================
# RADIOGRAFIA DE MEMORIA
# ==========================================
# REQUISITOS: pip install gradio pymupdf chromadb
# ==========================================

import gradio as gr
import fitz
import chromadb
import os

RUTA_PDF = "manual_gol_2020.pdf"
CHUNK_SIZE = 180
CHUNK_OVERLAP = 40
RUTA_DB = "./db_multimodal_s3"
NOMBRE_COLECCION = "manual_tecnico"

def radiografiar_pdf():
    """Lee el PDF y muestra los cortes con solapamiento."""
    try:
        if not os.path.exists(RUTA_PDF):
            return f"ERROR: No se encuentra {RUTA_PDF}"
        
        doc = fitz.open(RUTA_PDF)
        texto = ""
        for pagina in doc[:30]:  # Solo 30 paginas para velocidad
            texto += pagina.get_text()
        doc.close()
    except Exception as e:
        return f"Error al leer PDF: {str(e)}"

    chunks = []
    inicio = 0
    while inicio < len(texto):
        fin = inicio + CHUNK_SIZE
        chunk = texto[inicio:fin].strip()
        if chunk:
            chunks.append(chunk)
        inicio += CHUNK_SIZE - CHUNK_OVERLAP

    resultado = []
    for i, c in enumerate(chunks[:5]):
        inicio_txt = c[:40].replace('\n', ' ')
        resultado.append(
            f"CHUNK {i+1} (Inicio: '{inicio_txt}...')\n"
            f"Longitud: {len(c)} caracteres\n"
            "----------------------------------"
        )
    resultado.append(f"\nTotal fragmentos generados: {len(chunks)}")
    return "\n".join(resultado)

def radiografiar_bd():
    """Lee la base de datos y muestra los fragmentos."""
    try:
        if not os.path.exists(RUTA_DB):
            return f"ERROR: No se encuentra la BD en {RUTA_DB}\nEjecuta codigo00 primero"
        
        cliente = chromadb.PersistentClient(path=RUTA_DB)
        coleccion = cliente.get_or_create_collection(
            name=NOMBRE_COLECCION,
            metadata={"hnsw:space": "cosine"}
        )
        
        total = coleccion.count()
        if total == 0:
            return "BASE DE DATOS VACIA\nEjecuta codigo00 primero"
        
        resultado = coleccion.get(limit=5, include=["documents"])
        lista_documentos = resultado["documents"]
        
        salida = ""
        for idx, doc_text in enumerate(lista_documentos):
            inicio_txt = doc_text[:40].replace('\n', ' ')
            salida += (
                f"CHUNK {idx+1} (Inicio: '{inicio_txt}...')\n"
                f"Longitud: {len(doc_text)} caracteres\n"
                "----------------------------------\n"
            )
        
        salida += f"\nTotal fragmentos en BD: {total}"
        return salida
    except Exception as e:
        return f"Error al leer BD: {str(e)}"

with gr.Blocks(title="Radiografia Motor Memoria") as interfaz:
    gr.Markdown("### Verificacion de Ingesta\nSi la BD muestra 0 fragmentos, ejecuta codigo00 primero")
    
    with gr.Row():
        with gr.Column():
            btn_pdf = gr.Button("Analizar PDF", variant="primary")
            salida_pdf = gr.Textbox(label="Fragmentos del PDF", lines=15)
        with gr.Column():
            btn_bd = gr.Button("Ver Base de Datos", variant="primary")
            salida_bd = gr.Textbox(label="Fragmentos en BD", lines=15)
    
    btn_pdf.click(fn=radiografiar_pdf, inputs=None, outputs=salida_pdf)
    btn_bd.click(fn=radiografiar_bd, inputs=None, outputs=salida_bd)

if __name__ == "__main__":
    print("="*60)
    print("RADIOGRAFIA DE MEMORIA")
    print("="*60)
    print("Verifica que la ingesta haya funcionado")
    print("URL: http://localhost:7861")
    print("="*60)
    interfaz.launch(server_name="0.0.0.0", server_port=7861)