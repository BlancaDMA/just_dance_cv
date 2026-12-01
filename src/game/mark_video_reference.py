"""
Marca UNA vez la referencia del cuerpo del bailarin del vídeo (centro de los hombros
y centro de la cadera) y la guarda. 
Misma idea que seleccionar_referencia() de compare_choreography.py, 
pero aquí se guarda para no tener que marcarla en cada partida.

Genera: data/choreographies/coreografia_ref.npz
"""

def marcar_referencias():
    import cv2
    import numpy as np
    import os

    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    VIDEO_PATH = os.path.join(ROOT, "data", "choreographies", "coreografia.mp4")
    OUT_PATH = os.path.join(ROOT, "data", "choreographies", "coreografia_ref.npz")

    segundo = 45     #mismo segundo de partida que SEGUNDO_REFERENCIA en compare_choreography.py
    puntos = []   #puntos marcados con el ratón: [hombros, cadera]


    def click(event, x, y, flags, param):
        #solo guardamos el clic izquierdo y como mucho 2 puntos
        if event == cv2.EVENT_LBUTTONDOWN and len(puntos) < 2:
            puntos.append((x, y))


    video = cv2.VideoCapture(VIDEO_PATH)
    fps = video.get(cv2.CAP_PROP_FPS)
    duracion = video.get(cv2.CAP_PROP_FRAME_COUNT) / fps  #duración del vídeo en segundos
    #la ventana tiene que existir antes de asociarle la función del ratón
    cv2.namedWindow("Referencia video")
    cv2.setMouseCallback("Referencia video", click)

    while True:
        #saltamos al frame del segundo actual
        video.set(cv2.CAP_PROP_POS_FRAMES, int(segundo * fps))
        ret, frame = video.read()
        if not ret:
            break
        #dibujamos sobre una copia para no ensuciar el frame original
        dibujo = frame.copy()
        for p in puntos:
            cv2.circle(dibujo, p, 5, (0, 255, 0), -1)
        if len(puntos) == 2:
            cv2.line(dibujo, puntos[0], puntos[1], (0, 255, 0), 2)  #línea hombros-cadera
        #el texto cambia según cuántos puntos llevemos marcados (0, 1 o 2)
        textos = ["Clic: centro de los hombros", "Clic: centro de la cadera", "ESPACIO: guardar  |  r: repetir"]
        cv2.putText(dibujo, f"Segundo {segundo} (a/d)  -  {textos[len(puntos)]}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Referencia video", dibujo)

        tecla = cv2.waitKey(30) & 0xFF
        if tecla == 27:
            print("Cancelado, no se ha guardado nada")
            break

        elif tecla == ord("a"):
            segundo = max(0, segundo - 1) #no bajamos de 0
            puntos.clear()   #al cambiar de frame se borran los puntos

        elif tecla == ord("d"):
            segundo = min(int(duracion) - 1, segundo + 1) #no nos pasamos del final
            puntos.clear()  

        elif tecla == ord("r"):
            puntos.clear()

        elif tecla == 32 and len(puntos) == 2:  #ESPACIO solo si ya hay 2 puntos
            origen = np.array(puntos[0], dtype=float) #centro de los hombros
            escala = np.linalg.norm(np.array(puntos[1]) - origen) #distancia hombros-cadera en píxeles

            if escala < 5:  #si los puntos estan casi encima la escala no sirve
                print("Los puntos están demasiado cerca, repite")
                puntos.clear()
                continue
            np.savez(OUT_PATH, origen=origen, escala=escala)
            print("Referencia guardada en", OUT_PATH, "| escala:", round(escala, 1), "px")
            break

    video.release()
    cv2.destroyAllWindows()