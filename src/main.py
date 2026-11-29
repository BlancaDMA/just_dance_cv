"""
JUST DANCE CV - programa principal.

Flujo (diagrama de bloques del enunciado):
    Calibración (offline, se carga calib.npz)
        -> SISTEMA DE SEGURIDAD: detector de patrones + decodificador de secuencias
        -> SISTEMA PROPUESTO: preparación -> cuenta atrás -> baile (tracker + puntuación) -> resultados
    Salida de vídeo en todo momento, con los FPS en pantalla.

Antes de jugar, una sola vez:
    python src/calibration/calibrate.py          -> data/calibration/calib.npz
    python src/game/extract_choreography.py      -> data/choreographies/coreografia.npz
    python src/game/mark_video_reference.py      -> data/choreographies/coreografia_ref.npz
    python src/game/extract_audio.py             -> data/choreographies/coreografia.wav

Uso:
    python src/main.py

Teclas: q / ESC salir  |  f pantalla completa  |  r resetear (seguridad, preparación y resultados)
"""
import cv2
import numpy as np
import os
import sys
import time
import pygame  #Para la musica
from game.extract_choreography import extraer_coreografia
from game.mark_video_reference import marcar_referencias

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  #Encontramos la carpeta
sys.path.append(os.path.join(ROOT, "src", "seguridad"))

from pattern_detector import detect_pattern
from sequence_decoder import SequenceDecoder
from tracker import seleccionar_color_guante, detectar_guante  #usamos las funciones del tracker


HAY_PYGAME = True
PASSWORD = ["circulo", "triangulo", "circulo", "lineas"]


ANCHO, ALTO = 1280, 720    #Nuestro tamaño de la pantalla del juego
INSET_W, INSET_H = 384, 288      #recuadro de la cámara arriba a la derechadonde nos vemos a nosotros
ROI_SEGURIDAD = 260               #Cuadrado para las imagenes de seguridad
CAJA_GUANTE = 40    #Cuadrado para elegir el color del guante, tenemos que taparlo entero

ROI_VIDEO = (0.25, 0.15, 0.75, 0.85)    #Definimos el mismo ROI que en extract_choreography.py

#Valores que permiten ser mas estricots con la precision del jugador
DISTANCIA_MAX = 1.3                     
VENTANA_MOVIMIENTO = 1.0                
TOLERANCIA_TIEMPO = 0.60                

#Elegimos los tiempos para hacer las fotos
TIEMPO_FOTO = 10
TIEMPO_COLOCACION = 10

#Zona del cuerpo donde no vamos a evaluar el movimiento, de esta forma si en el video esconden la mano detras del cuento no nos penaliza
ANCHO_TORSO = 0.45
TORSO_SUPERIOR = -0.15
TORSO_INFERIOR = 1.8

#Valoraciones de que tan bien hacemos los movimientos y sus puntuaciones
UMBRAL_PERFECT = 68
UMBRAL_GOOD = 30
PUNTOS = {"PERFECT": 100, "GOOD": 50, "MISS": 0}
COLORES = {"PERFECT": (0, 255, 0), "GOOD": (0, 200, 255), "MISS": (0, 0, 255)}

#Guardamos donde se encuentra cada archivo que vamos a utilizar
CALIB_PATH = os.path.join(ROOT, "data", "calibration", "calib.npz")
CHOREO_DIR = os.path.join(ROOT, "data", "choreographies")
VIDEO_PATH = os.path.join(CHOREO_DIR, "coreografia.mp4")
DATA_PATH = os.path.join(CHOREO_DIR, "coreografia.npz")
REF_PATH = os.path.join(CHOREO_DIR, "coreografia_ref.npz")
AUDIO_PATH = os.path.join(CHOREO_DIR, "coreografia.wav")
VENTANA = "Just Dance CV"


"""
FUNCIONES DE LA CAMARA
"""

#Basada en la practica 2 apartado b
def corregir_camara(camara, intrinsics, dist_coeffs):   #Corregimos la imagen de la camabra por si tenia dsitorsion
    ret, frame = camara.read() #capturamos una imagen

    if not ret:  #comprobar si hay imagen
        return None

    #Quitamos el efecto espejo
    frame = cv2.flip(frame, 1)

    #Corregimos la distorsion de la camara
    frame = cv2.undistort(frame, intrinsics, dist_coeffs)

    return frame


"""
PUNTUACION DEL JUST DANCE
"""

def normalizar(punto, origen, escala):  #Normalizacion para que si estamos mas lejos o mas cerca que el bailarion se siga podiendo evaluar donde esta el guante
    return (np.array(punto) - origen) / escala   #retamos donde esta el guante -  el origien que es el centro d elos hombros y dividmos entre la escala que es el torso


def coordenadas_video(x, y, ancho, alto):  #pasamos las coordenadas del guante del ROI al video
    #calculamos las esquinas del recuadro ROI en el que vamos a trabajar
    x0 = ROI_VIDEO[0] * ancho
    y0 = ROI_VIDEO[1] * alto
    x1 = ROI_VIDEO[2] * ancho
    y1 = ROI_VIDEO[3] * alto

    #Calculamos su tamaño
    ancho_roi = x1 - x0
    alto_roi = y1 - y0
    #Queremos ver donde se situa nuestro guante en este recuadro
    return np.array([x0 + x * ancho_roi, y0 + y * alto_roi])


def comparar_manos(mano_video, mano_jugador):  #Comparamos nuestra mano y la del bailarin para ver si lo estamos haciendo bien
    distancia = np.linalg.norm(mano_video - mano_jugador)    #Hacemos la distancia euclidea, cuanta menor distancia mejor
    return max(0, 100 * (1 - distancia / DISTANCIA_MAX))  #Si la distancia es mayor a la establecida como maxima dara 0


def calificar(media):
    #Transform la puntuacion en PERFECT, GOOD y MISS
    if media >= UMBRAL_PERFECT:
        return "PERFECT"
    if media >= UMBRAL_GOOD:
        return "GOOD"
    return "MISS"


def cerca_cuerpo(mano):  
    #Creamos esta funcion para que cuando el bailarin tenga la mano parcialmente visible no nos penalice 
    # si la nuestra se ve un poco mas o un poco menos, usando el rectangulo alrededor del torso
    return (abs(mano[0]) < ANCHO_TORSO and TORSO_SUPERIOR < mano[1] < TORSO_INFERIOR)  #Nos devuelve true o false si esta dentro de dicho rectangulo


def dentro_camara(punto, ancho, alto):
    #comprobamos si el punto azul esta dentro de nuestra camara, si no es asi mas tarde no tendremos en cuenta esos segundos en la comparacion
    return (0 <= punto[0] < ancho and 0 <= punto[1] < alto)


"""
INTERFAZ DE JUEGO
"""

def lienzo():
    return np.zeros((ALTO, ANCHO, 3), np.uint8)


def camara_completa(canvas, frame):
    """Pega la cámara (4:3) centrada en el lienzo (16:9). Devuelve escala y desplazamiento."""
    escala = ALTO / frame.shape[0]
    w = int(frame.shape[1] * escala)
    x0 = (ANCHO - w) // 2
    canvas[:, x0:x0 + w] = cv2.resize(frame, (w, ALTO))
    return escala, x0


def pegar_inset(canvas, frame):
    """Recuadro de la cámara arriba a la derecha."""
    x0, y0 = ANCHO - INSET_W - 20, 20
    canvas[y0:y0 + INSET_H, x0:x0 + INSET_W] = cv2.resize(frame, (INSET_W, INSET_H))
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + INSET_W + 1, y0 + INSET_H + 1), (255, 255, 255), 2)


def texto(canvas, msg, y, tam=1.0, color=(255, 255, 255), grosor=2, x=None):
    """Texto centrado (o en x) con borde negro para que se lea sobre el vídeo."""
    (w, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, tam, grosor)
    if x is None:
        x = (ANCHO - w) // 2
    cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_DUPLEX, tam, (0, 0, 0), grosor + 4)
    cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_DUPLEX, tam, color, grosor)


"""
JUST DANCE
"""

def main():

    #Comprobamos si tenemos las posiciones del guante del bailarin
    if not os.path.exists(DATA_PATH):
        extraer_coreografia()

    #Comprobamos si tenemos las referencias del bailarin
    if not os.path.exists(REF_PATH):
        marcar_referencias()
        
    #Cargamos los datos que vamos a necesitar
    calib = np.load(CALIB_PATH)
    datos = np.load(DATA_PATH)
    xs, ys, detectado = datos["x"], datos["y"], datos["detectado"]  #Tenemos todas las posiciones del guante del bailarin
    fps_video = float(datos["fps"])  #Los FPS que indican cuantas imagenes se reproducen al segundo, para ver la posicion del gunte que tenemos que consultar
    ref = np.load(REF_PATH)  #Referncias que seleccionamos del torso del bailarin
    origen_video, escala_video = ref["origen"], float(ref["escala"])

    camara = cv2.VideoCapture(0, cv2.CAP_DSHOW)  #Abrimos la camara
    #Usamos las medidas que usamos en la calibracion de camara
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    video = cv2.VideoCapture(VIDEO_PATH)  #Para abrir el video en la pantalla

    ok, imag = camara.read()
    cam_h, cam_w = imag.shape[:2]  #Queremos quedarnos con las dimensiones de la imagen

    #Conseguimos los parametros de calibracion
    intrinsics = calib["intrinsics"]
    dist_coeffs = calib["dist_coeffs"]

    ret, primer_frame_video = video.read()  #vemos el primer frame del video
    vid_h, vid_w = primer_frame_video.shape[:2]  #queremos saber cuando mide la imagen para pasar las coordenadas del guante de la ROI al video entero
    n_frames = min(len(xs), int(video.get(cv2.CAP_PROP_FRAME_COUNT)))  #Nos quedamos con el menor numero de frames para saber cuando terminar el juego

    #Comprobamos la musica
    musica = HAY_PYGAME and os.path.exists(AUDIO_PATH)
    if musica:
        pygame.mixer.init()
        pygame.mixer.music.load(AUDIO_PATH)
    else:
        print("Aviso: sin música (falta pygame o", AUDIO_PATH, ")")

    #Creamos la ventana de juego
    cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)  #Ponemos el jeugo en pantalla completa
    pantalla_completa = True

    clics = []  #Creamos una lista para guardar donde se hacen los clicks, se usara para marcar el centro de los hombros y de las caderas
    def guardar_clic(evento, x, y, flags, parametros):
        if evento == cv2.EVENT_LBUTTONDOWN:
            clics.append((x, y))
    cv2.setMouseCallback(VENTANA, guardar_clic)  #Cada vez que hagamos click hay que guardarlo
    

    # ---------- Estado ----------
    estado = "SEGURIDAD"
    decoder = SequenceDecoder(PASSWORD)
    t_estado = time.time()            # cuándo se entró en el estado actual
    hsv_min = hsv_max = None
    congelado = None                  # frame congelado para marcar hombros/cadera
    puntos_jugador = []
    origen_jugador = escala_jugador = None
    prev = time.time()

    def cambiar(nuevo):
        nonlocal estado, t_estado
        estado, t_estado = nuevo, time.time()

    def reiniciar_partida():
        nonlocal i_video, frame_video, puntuacion, conteo, ventana_puntos, inicio_ventana
        nonlocal mensaje, t_mensaje, precision, inicio_reloj
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        i_video, frame_video = -1, primer_frame_video
        puntuacion, conteo = 0, {"PERFECT": 0, "GOOD": 0, "MISS": 0}
        ventana_puntos, inicio_ventana = [], 0.0
        mensaje, t_mensaje, precision = None, 0, []
        inicio_reloj = None

    i_video = frame_video = puntuacion = conteo = ventana_puntos = inicio_ventana = None
    mensaje = t_mensaje = precision = inicio_reloj = None
    reiniciar_partida()

    while True:
        frame = corregir_camara(camara, intrinsics, dist_coeffs)
        if frame is None:
            break
        canvas = lienzo()
        tecla = cv2.waitKey(1) & 0xFF

        # ==================================================
        # 1. SISTEMA DE SEGURIDAD
        # ==================================================
        if estado == "SEGURIDAD":
            x0 = cam_w // 2 - ROI_SEGURIDAD // 2
            y0 = cam_h // 2 - ROI_SEGURIDAD // 2
            roi = frame[y0:y0 + ROI_SEGURIDAD, x0:x0 + ROI_SEGURIDAD]
            patron, _ = detect_pattern(roi)
            resultado = decoder.update(patron)

            color = (0, 255, 0) if patron else (255, 255, 255)
            cv2.rectangle(frame, (x0, y0), (x0 + ROI_SEGURIDAD, y0 + ROI_SEGURIDAD), color, 2)
            if decoder.contador > 0:
                largo = int(ROI_SEGURIDAD * decoder.contador / decoder.frames_estable)
                cv2.rectangle(frame, (x0, y0 + ROI_SEGURIDAD + 5), (x0 + largo, y0 + ROI_SEGURIDAD + 12), (0, 255, 0), -1)
            camara_completa(canvas, frame)

            texto(canvas, "Introduce la contrasena con las tarjetas", 60, 1.0)
            texto(canvas, f"Patron: {patron}", ALTO - 90, 0.8, color)
            for k in range(len(PASSWORD)):
                c = (ANCHO // 2 - 45 + k * 30, ALTO - 50)
                if k < len(decoder.secuencia):
                    cv2.circle(canvas, c, 10, (0, 255, 255), -1)
                else:
                    cv2.circle(canvas, c, 10, (255, 255, 255), 2)

            if resultado == "CONCEDIDO":
                texto(canvas, "ACCESO CONCEDIDO", ALTO // 2, 2.0, (0, 255, 0), 4)
                if time.time() - t_estado > 1.5:
                    clics.clear()
                    cambiar("PREP_COLOR")
            elif resultado == "DENEGADO":
                texto(canvas, "ACCESO DENEGADO", ALTO // 2, 2.0, (0, 0, 255), 4)
                if time.time() - t_estado > 2:
                    decoder.reset()
            else:
                t_estado = time.time()      # el tiempo del mensaje empieza a contar al acertar/fallar
            if tecla == ord("r"):
                decoder.reset()

        # ==================================================
        # 2. PREPARACIÓN: color del guante
        # ==================================================
        elif estado == "PREP_COLOR":
            caja = (cam_w // 2 - CAJA_GUANTE // 2, cam_h // 2 - CAJA_GUANTE // 2, CAJA_GUANTE, CAJA_GUANTE)
            dibujo = frame.copy()
            cv2.rectangle(dibujo, (caja[0], caja[1]), (caja[0] + caja[2], caja[1] + caja[3]), (0, 255, 255), 2)
            camara_completa(canvas, dibujo)
            texto(canvas, "Tapa el recuadro amarillo con el guante", 60, 1.0)
            texto(canvas, "y pulsa ESPACIO", 105, 1.0)
            if tecla == 32:
                colores = seleccionar_color_guante(frame, caja)  #change
                if colores is not None:  #change
                    hsv_min, hsv_max = colores  #change
                    cambiar("PREP_CUERPO")

        # ==================================================
        # 3. PREPARACIÓN: referencia del cuerpo de la jugadora
        # ==================================================
        elif estado == "PREP_CUERPO":
            if congelado is None:
                dibujo = frame.copy()
                detectar_guante(dibujo, hsv_min, hsv_max)
                camara_completa(canvas, dibujo)
                texto(canvas, "Colocate de cuerpo entero", 60, 1.0)
                texto(canvas, "(comprueba que el recuadro verde sigue al guante)", 100, 0.7)
                restante = TIEMPO_FOTO - (time.time() - t_estado)
                if restante > 0:
                    texto(canvas, f"Foto en {int(np.ceil(restante))}", ALTO - 65, 1.5, (0, 255, 255), 3)
                else:
                    congelado = frame.copy()
                    puntos_jugador, clics[:] = [], []
            else:
                escala_c, x0_c = camara_completa(canvas, congelado)
                for (cx, cy) in clics:
                    if len(puntos_jugador) < 2:
                        puntos_jugador.append(np.array([(cx - x0_c) / escala_c, cy / escala_c]))
                clics.clear()
                for p in puntos_jugador:
                    cv2.circle(canvas, (int(p[0] * escala_c + x0_c), int(p[1] * escala_c)), 8, (0, 255, 0), -1)
                pasos = ["Haz clic en el centro de los HOMBROS", "Haz clic en el centro de la CADERA"]
                if len(puntos_jugador) < 2:
                    texto(canvas, pasos[len(puntos_jugador)], 60, 1.0)
                    texto(canvas, "Foto hecha: acercate para marcar | r: repetir", 100, 0.7)
                else:
                    origen_jugador = puntos_jugador[0]
                    escala_jugador = np.linalg.norm(puntos_jugador[1] - origen_jugador)
                    if escala_jugador < 5:
                        puntos_jugador = []
                    else:
                        congelado = None
                        reiniciar_partida()
                        cambiar("CUENTA_ATRAS")
            if tecla == ord("r"):
                congelado, puntos_jugador = None, []
                clics.clear()
                cambiar("PREP_CUERPO")

        # ==================================================
        # 4. CUENTA ATRÁS
        # ==================================================
        elif estado == "CUENTA_ATRAS":
            dibujo = frame.copy()
            detectar_guante(dibujo, hsv_min, hsv_max)
            escala_c, x0_c = camara_completa(canvas, dibujo)

            # dibujamos los puntos de la foto sobre la imagen actual de la camara
            for p in puntos_jugador:
                cv2.circle(canvas, (int(p[0] * escala_c + x0_c), int(p[1] * escala_c)), 8, (0, 255, 0), -1)

            texto(canvas, "Vuelve a colocarte en los puntos verdes", 60, 1.0)
            texto(canvas, "Haz coincidir tus hombros y tu cadera", 100, 0.8)
            texto(canvas, "r: repetir foto", ALTO - 25, 0.7)
            restante = TIEMPO_COLOCACION - (time.time() - t_estado)

            if tecla == ord("r"):
                congelado, puntos_jugador = None, []
                clics.clear()
                cambiar("PREP_CUERPO")
            elif restante > 0:
                texto(canvas, f"Empieza en {int(np.ceil(restante))}", ALTO - 65, 1.5, (0, 255, 255), 3)
            else:
                texto(canvas, "YA!", ALTO - 65, 1.5, (0, 255, 0), 3)
                if musica:
                    pygame.mixer.music.play()
                inicio_reloj = time.perf_counter()
                cambiar("BAILE")

        # ==================================================
        # 5. BAILE
        # ==================================================
        elif estado == "BAILE":
            # El reloj lo marca la música: así el vídeo no se desincroniza aunque vaya lento
            if musica and pygame.mixer.music.get_pos() >= 0:
                tiempo = pygame.mixer.music.get_pos() / 1000
            else:
                tiempo = time.perf_counter() - inicio_reloj
            objetivo = int(tiempo * fps_video)

            if objetivo >= n_frames:
                if musica:
                    pygame.mixer.music.stop()
                cambiar("RESULTADOS")
                continue

            # Avanzar el vídeo hasta el frame que toca (grab salta frames sin decodificarlos)
            nuevo_frame = objetivo > i_video
            while i_video < objetivo - 1:
                video.grab()
                i_video += 1
            if i_video < objetivo:
                ret, f = video.read()
                if ret:
                    frame_video = f
                i_video += 1

            dibujo = frame.copy()
            mano_jugador = detectar_guante(dibujo, hsv_min, hsv_max)
            canvas[:] = cv2.resize(frame_video, (ANCHO, ALTO))

            #change: solo entramos si se ha detectado el guante del bailarin
            if detectado[i_video]:

                mano_video = coordenadas_video(xs[i_video], ys[i_video], vid_w, vid_h)
                mano_video_norm = normalizar(mano_video, origen_video, escala_video)

                # Dónde debería estar el guante de la jugadora (círculo azul en su cámara)
                obj = origen_jugador + mano_video_norm * escala_jugador

                #change: comprobamos si el punto azul esta dentro de nuestra camara
                punto_visible = dentro_camara(obj, cam_w, cam_h)

                #change: comprobamos si el bailarin tiene la mano cerca del torso
                mano_cerca_cuerpo = cerca_cuerpo(mano_video_norm)

                if punto_visible:
                    cv2.circle(dibujo, tuple(obj.astype(int)), 12, (255, 0, 0), 2)

                #change: solo puntuamos si tenemos una referencia visible
                #y la mano del bailarin no esta pegada a su cuerpo
                if nuevo_frame and punto_visible and not mano_cerca_cuerpo:

                    # calculamos cuantos frames de retraso permitimos
                    frames_retraso = int(TOLERANCIA_TIEMPO * fps_video)

                    # calculamos desde que frame empezamos a comparar
                    frame_inicio = max(0, i_video - frames_retraso)

                    puntuaciones = []

                    #change: variable para saber si el bailarin
                    #ha escondido el guante hace poco
                    guante_oculto_recientemente = False

                    if mano_jugador is not None:
                        mano_jugador_norm = normalizar(mano_jugador, origen_jugador, escala_jugador)
                    else:
                        mano_jugador_norm = None

                    # recorremos los frames anteriores para permitir retraso
                    for j in range(frame_inicio, i_video + 1):

                        #change: si no se ha detectado el guante del bailarin
                        #guardamos que ha estado oculto recientemente
                        if not detectado[j]:
                            guante_oculto_recientemente = True
                            continue

                        mano_video_anterior = coordenadas_video(xs[j], ys[j], vid_w, vid_h)
                        mano_video_anterior_norm = normalizar(mano_video_anterior, origen_video, escala_video)

                        #change: calculamos donde estaria ese punto en nuestra camara
                        obj_anterior = origen_jugador + mano_video_anterior_norm * escala_jugador

                        #change: tampoco tenemos en cuenta las posiciones anteriores
                        #si la mano estaba cerca del cuerpo o fuera de nuestra camara
                        if cerca_cuerpo(mano_video_anterior_norm) or not dentro_camara(obj_anterior, cam_w, cam_h):
                            guante_oculto_recientemente = True
                            continue

                        # comparamos las manos si se ha detectado nuestro guante
                        if mano_jugador_norm is not None:
                            puntos = comparar_manos(mano_video_anterior_norm, mano_jugador_norm)
                            puntuaciones.append(puntos)

                    #change: si no se detecta nuestro guante
                    if mano_jugador_norm is None:

                        # si el bailarin ha escondido el guante hace poco
                        #puede que nosotros sigamos con la mano detras
                        if guante_oculto_recientemente:
                            p = None

                        # si el bailarin lleva tiempo mostrando la mano
                        #entonces si lo contamos como un fallo
                        else:
                            p = 0

                    #change: si tenemos la mano cerca del cuerpo y el bailarin
                    #acaba de sacarla damos un margen para no penalizarnos
                    elif cerca_cuerpo(mano_jugador_norm) and guante_oculto_recientemente:
                        p = None

                    else:
                        # nos quedamos con la mejor puntuacion
                        p = max(puntuaciones) if puntuaciones else None

                    #change: solo guardamos los frames que podemos evaluar
                    #None significa que no tenemos suficiente informacion
                    #0 significa que hemos hecho mal el movimiento
                    if p is not None:
                        ventana_puntos.append(p)
                        precision.append(p)

            # Cada VENTANA_MOVIMIENTO segundos se califica el movimiento
            if tiempo - inicio_ventana >= VENTANA_MOVIMIENTO:

                # si no hay puntuaciones no calculamos la media
                #asi no damos un MISS si no hemos podido evaluar nada
                if ventana_puntos:
                    mensaje = calificar(np.mean(ventana_puntos))
                    conteo[mensaje] += 1
                    puntuacion += PUNTOS[mensaje]
                    t_mensaje = time.time()
                else:
                    mensaje = None  #change: no mostramos ninguna calificacion

                ventana_puntos, inicio_ventana = [], tiempo

            pegar_inset(canvas, dibujo)
            texto(canvas, f"{puntuacion} pts", 50, 1.2, (255, 255, 255), 2, x=20)

            if mensaje and time.time() - t_mensaje < 0.8:
                texto(canvas, mensaje, 140, 2.2, COLORES[mensaje], 5)

            cv2.rectangle(canvas, (0, ALTO - 8), (int(ANCHO * objetivo / n_frames), ALTO), (0, 255, 255), -1)

        # ==================================================
        # 6. RESULTADOS
        # ==================================================
        elif estado == "RESULTADOS":
            canvas[:] = (30, 20, 40)
            texto(canvas, "RESULTADOS", 120, 2.0, (0, 255, 255), 4)
            texto(canvas, f"{puntuacion} puntos", 230, 1.6)
            for k, nombre in enumerate(["PERFECT", "GOOD", "MISS"]):
                texto(canvas, f"{nombre}: {conteo[nombre]}", 320 + k * 60, 1.2, COLORES[nombre])
            media = np.mean(precision) if precision else 0
            texto(canvas, f"Precision media: {media:.1f} %", 530, 1.0)
            texto(canvas, "r: jugar otra vez   |   q: salir", 640, 0.8, (200, 200, 200))
            if tecla == ord("r"):
                reiniciar_partida()
                cambiar("CUENTA_ATRAS")

        # ---------- FPS (obligatorio en el vídeo de la demo) ----------
        ahora = time.time()
        fps = 1 / max(ahora - prev, 1e-6)
        prev = ahora
        texto(canvas, f"FPS: {fps:.1f}", ALTO - 25, 0.7, (0, 255, 255), 2, x=20)

        cv2.imshow(VENTANA, canvas)

        if tecla in (ord("q"), 27):
            break
        if tecla == ord("f"):
            pantalla_completa = not pantalla_completa
            modo = cv2.WINDOW_FULLSCREEN if pantalla_completa else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN, modo)

    if musica:
        pygame.mixer.music.stop()
    camara.release()
    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()