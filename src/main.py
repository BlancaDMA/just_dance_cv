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

from security_system import sistema_seguridad, PASSWORD
from sequence_decoder import SequenceDecoder
from tracker import seleccionar_color_guante, detectar_guante  #usamos las funciones del tracker


HAY_PYGAME = True
ANCHO, ALTO = 1280, 720    #Nuestro tamaño de la pantalla del juego
INSET_W, INSET_H = 384, 288      #recuadro de la cámara arriba a la derechadonde nos vemos a nosotros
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

    
    estado = "SEGURIDAD"   #Creamos el estado de seguridad que es el primer requisito para que el juego funcione
    decoder = SequenceDecoder(PASSWORD)
    t_estado = time.time()            #Nos quedamos con cuando entramos para calcular cuanto timpo llevamos
    hsv_min = hsv_max = None    #Para los colores del guante
    congelado = None             
    puntos_jugador = []   #Los puntos de los hombros y caderas de la persona que juega
    origen_jugador = escala_jugador = None
    tiempo_anterior = time.time()

    def cambiar(nuevo):  #Para ir cambiando de estado
        nonlocal estado, t_estado
        estado = nuevo
        t_estado = time.time()

    def reiniciar_partida():   #reiciar la partida sin tener que cerrar el programa
        nonlocal i_video, frame_video, puntuacion, conteo, ventana_puntos, inicio_ventana, mensaje, t_mensaje, precision, inicio_reloj
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        i_video, frame_video = -1, primer_frame_video
        puntuacion = 0
        conteo = {"PERFECT": 0, "GOOD": 0, "MISS": 0}
        ventana_puntos = [] 
        inicio_ventana = 0.0
        mensaje, t_mensaje, precision = None, 0, []
        inicio_reloj = None

    #Definimos todas las variables para poder modificarlas con nonlocal
    i_video = frame_video = puntuacion = conteo = ventana_puntos = inicio_ventana = None
    mensaje = t_mensaje = precision = inicio_reloj = None
    reiniciar_partida()   #inicializamos la partida

    while True:
        frame = corregir_camara(camara, intrinsics, dist_coeffs)   #Vamos cogiendo y corregiendo las imagenes
        if frame is None:   #comprobamos si hay imagen
            break
        canvas = lienzo()   #Crear la pantalla
        tecla = cv2.waitKey(1) & 0xFF   #Ver que tecla hemos presionado, despues veremos que cada tecla se usa para algo

        
        #Sistema de seguridad----------------
        
        if estado == "SEGURIDAD":

            acceso, t_estado = sistema_seguridad(frame, canvas, decoder, tecla, t_estado, camara_completa, texto)  #Comprobamos si pasa el sistema de  seguridad

            #Si se concede el acceso pasamos a preparar el juego
            if acceso:
                clics.clear()
                cambiar("PREP_COLOR")
        
        #COLOR DEL GUANTE ---------------
        elif estado == "PREP_COLOR":
            #Creamos un recuadro centrado en la imagen para seleccionar el color del guante
            caja = (cam_w // 2 - CAJA_GUANTE // 2, cam_h // 2 - CAJA_GUANTE // 2, CAJA_GUANTE, CAJA_GUANTE)
            dibujo = frame.copy()
            cv2.rectangle(dibujo, (caja[0], caja[1]), (caja[0] + caja[2], caja[1] + caja[3]), (0, 255, 255), 2)
            camara_completa(canvas, dibujo)
            texto(canvas, "Tapa el recuadro amarillo con el guante", 60, 1.0)
            texto(canvas, "y pulsa ESPACIO", 105, 1.0)
            if tecla == 32:   #Al pulsar el espacio nos quedamos con el rectangulo de color
                colores = seleccionar_color_guante(frame, caja)  
                if colores is not None:  
                    hsv_min, hsv_max = colores  
                    cambiar("PREP_CUERPO")   #cuando tenemos el color pasamos al sigueinte estado

        #REFERENCIAS DEL JUGADOR ------------
        elif estado == "PREP_CUERPO":  #Pasamos a pedir las medidas del jugador para la comparacion con el video
            if congelado is None:  #mientras que no hayamos hecho la foto
                dibujo = frame.copy()
                detectar_guante(dibujo, hsv_min, hsv_max)
                camara_completa(canvas, dibujo)
                texto(canvas, "Colocate de cuerpo entero", 60, 1.0)
                texto(canvas, "(comprueba que el recuadro verde sigue al guante)", 100, 0.7)
                restante = TIEMPO_FOTO - (time.time() - t_estado)   #Damos un tiempo para colocarse antes de ahcer la foto
                if restante > 0:  
                    texto(canvas, f"Foto en {int(np.ceil(restante))}", ALTO - 65, 1.5, (0, 255, 255), 3)
                else:   #Cuando se termine el tiempo nos quedamos con ese frame
                    congelado = frame.copy()
                    puntos_jugador.clear()
                    clics.clear()
            else:   #ya podemos seleccionar los hombros y cadera
                escala_c, x0_c = camara_completa(canvas, congelado)  #Enseñamos la foto que hemos hecho
                pasos = ["Haz clic en el centro de los hombros", "Haz clic en el centro de la cadera"]
                
                for (cx, cy) in clics:  #Vamos guardando donde hacemos click
                    if len(puntos_jugador) < 2:
                        puntos_jugador.append(np.array([(cx - x0_c) / escala_c, cy / escala_c]))
                clics.clear()

                for p in puntos_jugador:  #pintamos los puntos en la pantalla
                    cv2.circle(canvas, (int(p[0] * escala_c + x0_c), int(p[1] * escala_c)), 8, (0, 255, 0), -1)
                if len(puntos_jugador) < 2:
                    texto(canvas, pasos[len(puntos_jugador)], 60, 1.0)
                    texto(canvas, "Foto hecha, pulsa r para repetir", 100, 0.7)
                else:
                    origen_jugador = puntos_jugador[0]   #el origen sera el centro de los hombros
                    escala_jugador = np.linalg.norm(puntos_jugador[1] - origen_jugador)  #La distancia entre caderas y hombros sera la escala del jugador
                    if escala_jugador < 5:  #Si estan demasiado juntos volvemos a seleccionar
                        puntos_jugador = []
                    else:   #Cuando tenemos todo pasamos colocarnos
                        congelado = None
                        reiniciar_partida()
                        cambiar("CUENTA_ATRAS")
            if tecla == ord("r"):   #Si pulsamos r volvemos a empezar este proceso
                congelado, puntos_jugador = None, []
                clics.clear()
                cambiar("PREP_CUERPO")

        #COLOCACION ----------------
        elif estado == "CUENTA_ATRAS":  #Damos tiempo para que el jugador se ponga en sus puntos
            dibujo = frame.copy()
            detectar_guante(dibujo, hsv_min, hsv_max)
            escala_c, x0_c = camara_completa(canvas, dibujo)

            #Dibujamos los puntos de la foto sobre la imagen actual de la camara
            for p in puntos_jugador:
                cv2.circle(canvas, (int(p[0] * escala_c + x0_c), int(p[1] * escala_c)), 8, (0, 255, 0), -1)

            #Damos las instrucciones
            texto(canvas, "Vuelve a colocarte en los puntos verdes", 60, 1.0)
            texto(canvas, "Haz coincidir tus hombros y tu cadera", 100, 0.8)
            texto(canvas, "r: repetir foto", ALTO - 25, 0.7)
            restante = TIEMPO_COLOCACION - (time.time() - t_estado)

            if tecla == ord("r"):  #Volvemos a hacer la foto de las medidas
                congelado, puntos_jugador = None, []
                clics.clear()
                cambiar("PREP_CUERPO")
            elif restante > 0:
                texto(canvas, f"Empieza en {int(np.ceil(restante))}", ALTO - 65, 1.5, (0, 255, 255), 3)
            else:  #Cuando se termina el tiempo empieza el juego, activamos la musica
                texto(canvas, "YA!", ALTO - 65, 1.5, (0, 255, 0), 3)
                if musica:
                    pygame.mixer.music.play()
                inicio_reloj = time.perf_counter()
                cambiar("BAILE")

        #BAILE -----------------
        elif estado == "BAILE":
            #Vemos calculando cuanto tiempo llevamos en funcion de la musica
            if musica and pygame.mixer.music.get_pos() >= 0:
                tiempo = pygame.mixer.music.get_pos() / 1000
            else:
                tiempo = time.perf_counter() - inicio_reloj
            
            objetivo = int(tiempo * fps_video)  #Calculamos que parte del video deberiamos de estar reproduciendo

            #Si llegamos al final del video paramos la musica y vamos a resultados
            if objetivo >= n_frames:
                if musica:
                    pygame.mixer.music.stop()
                cambiar("RESULTADOS")
                continue  #Para pasar a la proxima iteracion y no continuar con esta

            #Avanzamos el vídeo hasta el frame que toca 
            nuevo_frame = objetivo > i_video
            while i_video < objetivo - 1:   #Si vamos atrasados nos saltamos esos frames para que el video vaya sincronizado a la musica
                video.grab()
                i_video += 1
            if i_video < objetivo:   #leemos el frame que nos interesa
                ret, f = video.read()
                if ret:
                    frame_video = f
                i_video += 1

            dibujo = frame.copy()
            #Detectamos la posicion del guante en la camara
            mano_jugador = detectar_guante(dibujo, hsv_min, hsv_max)
            canvas[:] = cv2.resize(frame_video, (ANCHO, ALTO))  

            #Si detectamos el guante del bailarin
            if detectado[i_video]:

                #Pasamos las coordenadas del guante de la ROI al video entero y normalizamos
                mano_video = coordenadas_video(xs[i_video], ys[i_video], vid_w, vid_h)
                mano_video_norm = normalizar(mano_video, origen_video, escala_video)

                #Donde deberia estar el guante del jugador
                obj = origen_jugador + mano_video_norm * escala_jugador
                #Comprobamos si el punto que nos piden esta dentro de nuestra camara
                punto_visible = dentro_camara(obj, cam_w, cam_h)

                #Comprobamos si el bailarin tiene la mano cerca del torso
                mano_cerca_cuerpo = cerca_cuerpo(mano_video_norm)

                if punto_visible:   #Si el punto del bailarin esta dentro de nuestra camara vemos donde deberia de estar nuestro guante
                    cv2.circle(dibujo, tuple(obj.astype(int)), 12, (255, 0, 0), 2)

                #Parapuntutar necesitamos tener un frame nuevo, que el guante del bailin sea visible y que no este muy cerca de su torso
                if nuevo_frame and punto_visible and not mano_cerca_cuerpo:

                    #Calculamos cuantos frames de retraso permitimos
                    frames_retraso = int(TOLERANCIA_TIEMPO * fps_video)
                    frame_inicio = max(0, i_video - frames_retraso)

                    puntuaciones = []  #Vamos a ir guardando las puntuaciones

                    guante_oculto_recientemente = False  #Si por ejemplo esconde el guante detras de la espalda

                    mano_jugador_norm = None
                    if mano_jugador is not None:
                        #Normalizamos la posicion de nuestro guante si se ha detectado
                        mano_jugador_norm = normalizar(mano_jugador, origen_jugador, escala_jugador)
                                            

                    # Recorremos los frames anteriores para permitir retraso, necesitamos ver donde esstaba la mano del jugador para poder comparar la nuestra en el pasado
                    for j in range(frame_inicio, i_video + 1):

                        #Si no detectamos el guante del bailarin ignoramos el frame
                        if not detectado[j]:
                            guante_oculto_recientemente = True
                            continue

                        #Obtenemos y normalizamos la posicion anterior del guante del bailarin
                        mano_video_anterior = coordenadas_video(xs[j], ys[j], vid_w, vid_h)
                        mano_video_anterior_norm = normalizar(mano_video_anterior, origen_video, escala_video)

                        #calculamos donde estaria ese punto en nuestra camara
                        obj_anterior = origen_jugador + mano_video_anterior_norm * escala_jugador

                        if cerca_cuerpo(mano_video_anterior_norm) or not dentro_camara(obj_anterior, cam_w, cam_h):  #mismo criterio que antes para no tener en cuenta el guante
                            guante_oculto_recientemente = True
                            continue

                        #Comparamos las manos si se ha detectado nuestro guante
                        if mano_jugador_norm is not None:
                            puntos = comparar_manos(mano_video_anterior_norm, mano_jugador_norm)
                            puntuaciones.append(puntos)

                    if mano_jugador_norm is None:  #Si no detectamos nuestro guante, si tampoco esta el guante del bailarin esta bien si si que esta estamos fallando
                        if guante_oculto_recientemente:  
                            p = None
                        else:
                            p = 0

                    elif cerca_cuerpo(mano_jugador_norm) and guante_oculto_recientemente:   #Si tenemos la mano cerca del torso y el bailin escondida no se cuenta pero no penaliza
                        p = None

                    else:
                        #Nos quedamos con la mejor puntuacion
                        p = max(puntuaciones) if puntuaciones else None

                    if p is not None: #Si existe puntuacion 
                        ventana_puntos.append(p)  #Guardamos la puntuacion
                        precision.append(p)

            
            if tiempo - inicio_ventana >= VENTANA_MOVIMIENTO:   #Vamos a dar puntuacion al movimiento cada segundo
                if ventana_puntos:  #Si tenemos algun valor calculamos
                    mensaje = calificar(np.mean(ventana_puntos))   #Hacemos la media de las puntuaciones y vemos si tenemeos PERFECT, GOOD O MISS
                    conteo[mensaje] += 1   #Actualizamos los resultados
                    puntuacion += PUNTOS[mensaje]
                    t_mensaje = time.time()
                else:
                    mensaje = None  #Si no tenemos valores no mostramos ninguna calificacion

                ventana_puntos, inicio_ventana = [], tiempo   #Reiniciamos la lista que ocntiene nuestras calificaciones

            #Parte de la interfaz con las puntuaciones
            pegar_inset(canvas, dibujo)
            texto(canvas, f"{puntuacion} pts", 50, 1.2, (255, 255, 255), 2, x=20)

            if mensaje and time.time() - t_mensaje < 0.8:
                texto(canvas, mensaje, 140, 2.2, COLORES[mensaje], 5)

            cv2.rectangle(canvas, (0, ALTO - 8), (int(ANCHO * objetivo / n_frames), ALTO), (0, 255, 255), -1)

        #RESULTADOS ---------------
        elif estado == "RESULTADOS":
            #Ponemos el fondo negro y los resultados de colores
            canvas[:] = (30, 20, 40)
            texto(canvas, "RESULTADOS", 120, 2.0, (0, 255, 255), 4)
            texto(canvas, f"{puntuacion} puntos", 230, 1.6)

            #Mostramos cuantos PERFECT, GOOD y MISS ha conseguido el jugador
            y = 320
            for nombre in conteo:
                texto(canvas, f"{nombre}: {conteo[nombre]}", y, 1.2, COLORES[nombre])
                y += 60

            #Calculamos la precision media de la partida
            media = 0 
            if precision:
                media = np.mean(precision) 

            
            texto(canvas, f"Precision media: {media:.1f} %", 530, 1.0)
            texto(canvas, "r: jugar otra vez   |   q: salir", 640, 0.8, (200, 200, 200))
            if tecla == ord("r"):   #Si pulsamos r reiniciamos la partida
                reiniciar_partida()
                cambiar("CUENTA_ATRAS")

        #FPS -----------------
        #Calculamos los FPS del juego a partir de los frames consecutivos
        ahora = time.time()
        fps = 1 / max(ahora - tiempo_anterior, 1e-6)  #Dividimos el tiempo ahora - el del frame anterior
        tiempo_anterior = ahora
        texto(canvas, f"FPS: {fps:.1f}", ALTO - 25, 0.7, (0, 255, 255), 2, x=20)
        #Enseñamos los FPS
        cv2.imshow(VENTANA, canvas)

        #Para cerrar el juego
        if tecla in (ord("q"), 27):
            break
        

    if musica:
        pygame.mixer.music.stop()  #Paramos la musica
    #Finalizamos todas las ventanas
    camara.release()
    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()