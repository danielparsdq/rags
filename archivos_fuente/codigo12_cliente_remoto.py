# codigo12_cliente_remoto.py
# ==========================================
# CLIENTE REMOTO - EJECUTAR EN PC CASA O ALUMNOS
# SOLO NECESITA GRADIO (NO GPU, NO CLIP, NO OLLAMA)
# ==========================================
# REQUISITOS: pip install gradio requests
# ==========================================

import gradio as gr
import requests
import socket

# ==========================================
# CONFIGURACION - CAMBIAR SEGUN SERVIDOR DISPONIBLE
# ==========================================
IP_OFICINA = "100.64.205.86"
IP_MAC = "100.64.205.87"  # Cambiar por IP real de la Mac

def detectar_servidor():
    for ip in [IP_OFICINA, IP_MAC]:
        try:
            socket.create_connection((ip, 7862), timeout=2)
            return ip
        except:
            continue
    return IP_OFICINA

SERVER_IP = detectar_servidor()
SERVER_URL = f"http://{SERVER_IP}:7862"

print("="*60)
print("CLIENTE REMOTO - VW GOL 2021")
print("="*60)
print(f"Conectando a servidor: {SERVER_URL}")
print("="*60)

def consultar(pregunta):
    if not pregunta.strip():
        return "", ""
    
    try:
        return f"""
        Conectado al servidor: {SERVER_IP}
        
        Para consultar, abre en tu navegador:
        {SERVER_URL}
        
        O instala Tailscale y usa la IP del servidor.
        """, "El cliente remoto redirige al servidor principal"
        
    except Exception as e:
        return f"Error: {str(e)}", ""

with gr.Blocks(title="Cliente RAG - VW Gol") as interfaz:
    gr.Markdown(f"""
    ### Cliente Remoto - VW Gol 2021
    
    Servidor detectado: {SERVER_IP}
    
    Este cliente redirige las consultas al servidor central.
    Abre tu navegador en:
    
    {SERVER_URL}
    
    Para usar el sistema directamente.
    """)
    
    with gr.Row():
        with gr.Column():
            entrada = gr.Textbox(label="Pregunta", lines=3)
            btn = gr.Button("Consultar (via servidor)")
            salida = gr.Textbox(label="Respuesta", lines=6)
        with gr.Column():
            caja = gr.Textbox(label="Info", lines=12)
    
    btn.click(fn=consultar, inputs=entrada, outputs=[salida, caja])

if __name__ == "__main__":
    print(f"\nCLIENTE INICIADO")
    print(f"Servidor: {SERVER_URL}")
    print(f"Abre {SERVER_URL} en tu navegador")
    print("="*60)
    interfaz.launch(server_name="0.0.0.0", server_port=7862)