# codigo10_hola_gradio.py
# ==========================================
# REQUISITOS: pip install gradio
# ==========================================
import gradio as gr

def diagnosticar_sensor(valor_psi):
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
    description=(
        "Escriba un valor de presion y "
        "observe la transformacion a web."
    )
)

if __name__ == "__main__":
    # 0.0.0.0 permite ver en Tailscale
    interfaz.launch(
        server_name="0.0.0.0",
        server_port=7860
    )