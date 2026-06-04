# codigo_test_audio_jabra.py
# ==========================================
# ESCANER RAPIDO DE MICROFONOS USB
# ==========================================
# REQUISITOS: pip install sounddevice numpy
# ==========================================

import sounddevice as sd
import numpy as np
import time

# ==========================================
# CONFIGURACION
# ==========================================
# Sospechosos de ser el manos libres (Todos los que dicen USB Microphone o USB Audio Device)
SOSPECHOSOS_ENTRADA = [1, 3, 11, 13, 26, 27, 28, 35]
INDICE_SALIDA_JABRA = 30 # El Jabra limpio de la lista

FRECUENCIA_MUESTREO = 48000
DURACION_SEGUNDOS = 2

print("="*60)
print("ESCANER RAPIDO DE MICROFONOS")
print("="*60)
print(f"Objetivo: Encontrar qué índice es tu manos libre de cabeza.")
print(f"Salida de prueba: Jabra en índice {INDICE_SALIDA_JABRA}")
print("="*60)

def escanear_microfonos():
    print(f"\n[ESCANEO] Preparate. Tienes 3 segundos antes de que empiece a grabar.")
    print("[ESCANEO] Habla al manos libre de forma continua durante 20 segundos.")
    
    for i in range(3, 0, -1):
        print(f"{i}...")
        time.sleep(1)
        
    print("\n--- INICIANDO ESCANEO ---")
    
    for indice in SOSPECHOSOS_ENTRADA:
        try:
            # Grabar 2 segundos de este índice
            grabacion = sd.rec(
                int(DURACION_SEGUNDOS * FRECUENCIA_MUESTREO), 
                samplerate=FRECUENCIA_MUESTREO, 
                channels=1, 
                dtype='float32',
                device=indice
            )
            sd.wait() 
            
            # Calcular volumen pico
            volumen = np.max(np.abs(grabacion))
            
            # Diagnóstico visual
            barra = "#" * int(volumen * 100)
            estado = "SILENCIO"
            
            if volumen > 0.10:
                estado = ">>> VOZ DETECTADA AQUI <<<"
            elif volumen > 0.02:
                estado = "Ruido leve"
                
            print(f"Indice [{indice:2d}] | Volumen: {volumen:.4f} | {barra:<50} | {estado}")
            
        except Exception as e:
            print(f"Indice [{indice:2d}] | ERROR: No se pudo abrir (Dispositivo fantasma?)")

    print("\n--- ESCANEO FINALIZADO ---")
    print("Mira la consola. El índice que diga '>>> VOZ DETECTADA AQUI <<<' es tu manos libre.")

# ==========================================
# PRUEBA DE SONIDO FINAL (Una vez encuentres el índice)
# ==========================================
def probar_bucle_final(indice_entrada_encontrado):
    print(f"\n[PRUEBA FINAL] Grabando con el índice {indice_entrada_encontrado}...")
    try:
        grabacion = sd.rec(
            int(4 * FRECUENCIA_MUESTREO), 
            samplerate=FRECUENCIA_MUESTREO, 
            channels=1, 
            dtype='float32',
            device=indice_entrada_encontrado
        )
        sd.wait() 
        
        print(f"   Volumen: {np.max(np.abs(grabacion)):.4f}")
        print(f"   Reproduciendo por el Jabra (Indice {INDICE_SALIDA_JABRA})...")
        sd.play(grabacion, samplerate=FRECUENCIA_MUESTREO, device=INDICE_SALIDA_JABRA)
        sd.wait()
        print("   Escuchaste tu voz clara por el Jabra? (Y/N)")
        
    except Exception as e:
        print(f"   ERROR: {e}")

if __name__ == "__main__":
    escanear_microfonos()
    
    print("\n" + "="*60)
    input("Presiona ENTER para hacer una prueba de bucle de 4 segundos...")
    
    # CÁMBIALO AQUÍ DESPUÉS DEL ESCANEO
    INDICE_MICROFONO_CORRECTO = 35 # <--- Escribe aquí el número que te dio el escáner
    
    probar_bucle_final(INDICE_MICROFONO_CORRECTO)