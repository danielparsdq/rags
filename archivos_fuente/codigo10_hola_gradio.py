# codigo10_hola_gradio.py
# ==========================================
# ICEBREAKER: INTRODUCCION A GRADIO
# ==========================================
# REQUISITOS: pip install gradio
# ==========================================

import gradio as gr

def diagnosticar_sensor(valor_psi):
    """Simula un sensor industrial."""
    if valor_psi is None:
        return "Error: No se recibio valor."
    if valor_psi < 10:
        return "Estado: NORMAL."
    elif valor_psi <= 15:
        return "Estado: PRECAUCION."
    else:
        return "Estado: ALERTA ROJA."

interfaz = gr.Interface(
    fn=diagnosticar_sensor,
    inputs=gr.Number(label="Lectura (PSI)"),
    outputs=gr.Textbox(label="Diagnostico"),
    title="Panel de Control (Semana 3)",
    description="Escriba un valor de presion y observe la transformacion a web."
)

if __name__ == "__main__":
    print("="*60)
    print("ICEBREAKER - Verificando Gradio")
    print("="*60)
    print("URL: http://localhost:7860")
    print("Si ves el formulario, Gradio funciona correctamente")
    print("="*60)
    interfaz.launch(server_name="0.0.0.0", server_port=7860)