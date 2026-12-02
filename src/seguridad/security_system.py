"""
Sistema de seguridad: une los dos codigos (detector de patrones + decodificador de secuencias)
Controles:
    r -> resetear la secuencia
    s -> guardar las imágenes intermedias del frame actual (para el informe)
    q -> salir
"""
import cv2
import os
import time

from pattern_detector import detect_pattern, write_image
from sequence_decoder import SequenceDecoder


"""
CONFIGURACIÓN
"""
PASSWORD = ["circulo", "triangulo", "circulo", "lineas"]
ROI_SIZE = 260                         #lado del recuadro central
RESULTS_FOLDER = "results/security"


def sistema_seguridad(frame, canvas, decoder, tecla, t_estado, camara_completa, texto):    

    #recuadro central donde se pone la tarjeta
    h, w = frame.shape[:2]
    alto, ancho = canvas.shape[:2]

    x0 = w // 2 - ROI_SIZE // 2
    y0 = h // 2 - ROI_SIZE // 2
    roi = frame[y0:y0 + ROI_SIZE, x0:x0 + ROI_SIZE]

    #detección y decodificación
    patron, pasos = detect_pattern(roi)
    resultado_anterior = decoder.estado
    resultado = decoder.update(patron)

    #Guardamos cuando cambia el resultado de la contraseña
    if resultado != resultado_anterior:
        t_estado = time.time()


    """
    DIBUJO
    """
    color = (0, 255, 0) if patron is not None else (255, 255, 255)
    cv2.rectangle(frame, (x0, y0), (x0 + ROI_SIZE, y0 + ROI_SIZE), color, 2)

    #barra de progreso del patrón que se está viendo
    if decoder.contador > 0:
        progreso = int(ROI_SIZE * decoder.contador / decoder.frames_estable)
        cv2.rectangle(frame, (x0, y0 + ROI_SIZE + 5), (x0 + progreso, y0 + ROI_SIZE + 12), (0, 255, 0), -1)

    #enseñamos la imagen de la camara en la pantalla del juego
    camara_completa(canvas, frame)

    #Enseñamos las instrucciones y el patron detectado
    texto(canvas, "Introduce la contrasena con las tarjetas", 60, 1.0)
    texto(canvas, f"Patron: {patron}", alto - 90, 0.8, color)

    #un círculo por cada patrón de la contraseña
    for i in range(len(PASSWORD)):
        centro = (ancho // 2-45 + i*30, alto-50)
        if i < len(decoder.secuencia):
            cv2.circle(canvas, centro, 10, (0, 255, 255), -1)
        else:
            cv2.circle(canvas, centro, 10, (255, 255, 255), 2)

       

    """
    TECLAS
    """
    if tecla == ord("r"):
        decoder.reset()
        return False, time.time()
    elif tecla == ord("s"):
        #secuencia de transformaciones de la imagen
        os.makedirs(RESULTS_FOLDER, exist_ok=True)
        write_image(RESULTS_FOLDER, "0_original.jpg", roi)
        for nombre, img in pasos.items():
            write_image(RESULTS_FOLDER, f"{nombre}.jpg", img)
        print("Pasos guardados en", RESULTS_FOLDER)

    
    if resultado == "CONCEDIDO":
        texto(canvas, "ACCESO CONCEDIDO",alto // 2, 2.0, (0, 255, 0), 4)
        if time.time() - t_estado > 1.5:  #Esperamos un poco antes de preparar el jeugo
            return True, t_estado

    
    elif resultado == "DENEGADO":
        texto(canvas, "ACCESO DENEGADO", alto // 2, 2.0, (0, 0, 255), 4)
        if time.time() - t_estado > 2:
            decoder.reset()

    return False, t_estado

