# JUST DANCE – Computer Vision

Proyecto final de Visión por Ordenador I – ICAI

## 1. Descripción del proyecto

El objetivo de nuestro proyecto es desarrollar un videojuego inspirado en Just Dance utilizando técnicas de visión por ordenador.

El juego reproduce un vídeo con una coreografía mientras captura los movimientos del jugador a través de una webcam. Mediante un guante de color llamativo, detectamos la posición de la mano del jugador y la comparamos con la del bailarín para asignar una puntuación en tiempo real.

Además, hemos incorporado un sistema de seguridad mediante el reconocimiento de patrones geométricos para acceder al videojuego.

Todo el proyecto se ha desarrollado en Python utilizando principalmente OpenCV y aplicando las técnicas aprendidas durante las prácticas de la asignatura.

## 2. Materiales y requisitos

### Materiales físicos

- Ordenador con webcam.
- Guante de un color llamativo, preferiblemente fosforito.
- Tablero de ajedrez para la calibración de la cámara.
- Tarjetas blancas con figuras geométricas negras.
- Espacio suficiente para realizar la coreografía.

### Software y librerías

- Python.
- OpenCV: procesamiento de imágenes y vídeos.
- NumPy: operaciones matemáticas y tratamiento de coordenadas.
- Pygame: reproducción de la música.
- MoviePy: extracción del audio del vídeo original.

Para instalar las librerías necesarias:

```bash
pip install opencv-python numpy pygame moviepy
```

Se recomienda utilizar el entorno de trabajo de las prácticas de Visión por Ordenador (`voi-lab`).

## 3. Estructura del proyecto

```text
just_dance_cv/
│
├── data/
│   ├── calibration/
│   │   └── calib.npz
│   │
│   ├── calibration_images/
│   │   └── Imágenes del tablero de calibración
│   │
│   └── choreographies/
│       ├── coreografia.mp4
│       ├── coreografia.wav
│       ├── coreografia.npz
│       └── coreografia_ref.npz
│
├── src/
│   ├── calibration/
│   │   ├── capture_images.py
│   │   └── calibrate.py
│   │
│   ├── game/
│   │   ├── extract_audio.py
│   │   ├── extract_choreography.py
│   │   └── mark_video_reference.py
│   │
│   ├── seguridad/
│   │   ├── pattern_detector.py
│   │   ├── sequence_decoder.py
│   │   └── security_system.py
│   │
│   ├── tracker.py
│   ├── main.py
│   └── test.py
│
├── results/
│   └── security/
│
├── assets/
├── template/
├── Lab_Project.pdf
└── README.md
```

## 4. Funcionamiento del proyecto

### Calibración de la cámara

Realizamos una calibración mediante fotografías de un tablero de ajedrez para obtener los parámetros intrínsecos de la cámara y corregir la distorsión de las imágenes capturadas por la webcam.

### Sistema de seguridad

Para acceder al videojuego, el usuario debe mostrar una serie de tarjetas con figuras geométricas. Mediante el procesamiento de imágenes, la detección de contornos y la transformada de Hough, reconocemos los patrones y comprobamos que la secuencia introducida sea correcta.

La contraseña es:

**Círculo → Triángulo → Círculo → Líneas**

### Extracción de la coreografía

Procesamos previamente el vídeo original para obtener las coordenadas del guante del bailarín en cada frame. Guardamos esta información para evitar tener que procesar el vídeo durante la partida.

### Seguimiento del jugador

Al iniciar el juego, el usuario selecciona el color de su guante. Mediante segmentación en HSV, operaciones morfológicas y detección de contornos, obtenemos la posición de su mano en tiempo real.

### Comparación de movimientos

Seleccionamos dos referencias corporales, los hombros y la cadera, tanto del bailarín como del jugador. Esto nos permite normalizar las coordenadas y comparar las posiciones independientemente de las diferencias iniciales de tamaño y distancia a la cámara.

Además, hemos introducido una tolerancia temporal para permitir pequeños retrasos y determinadas condiciones para evitar penalizar al jugador cuando el guante queda oculto detrás del cuerpo.

### Sistema de puntuación

Comparamos las posiciones de ambos guantes mediante la distancia euclídea y asignamos una calificación en función de su similitud.

| Calificación | Puntos |
|--------------|--------|
| PERFECT | 100 |
| GOOD | 50 |
| MISS | 0 |

Al finalizar la canción, se muestra la puntuación total y las estadísticas de la partida.

## 5. Técnicas de visión por ordenador utilizadas

- Calibración de cámara y corrección de distorsión.
- Selección de regiones de interés (ROI).
- Conversión entre espacios de color.
- Segmentación mediante máscaras HSV.
- Filtrado gaussiano y binarización de Otsu.
- Operaciones morfológicas.
- Detección y aproximación de contornos.
- Cálculo de centroides mediante momentos.
- Detector de bordes de Canny.
- Transformada de Hough.
- Normalización e interpolación de coordenadas.

Estas técnicas están basadas principalmente en los contenidos y prácticas realizadas durante la asignatura.

## 6. Cómo ejecutar el proyecto

Desde la carpeta principal del proyecto, activamos el entorno de trabajo:

```bash
conda activate voi-lab
```

Si utilizamos la calibración y la coreografía incluidas en el proyecto, únicamente es necesario ejecutar:

```bash
python src/main.py
```

Una vez iniciado el programa:

1. Introducir la contraseña mediante las tarjetas.
2. Seleccionar el color del guante.
3. Colocarse delante de la cámara para realizar la fotografía.
4. Seleccionar el centro de los hombros y de la cadera.
5. Volver a colocarse utilizando los puntos verdes como referencia.
6. Esperar a que termine la cuenta atrás y comenzar a bailar.
7. Consultar los resultados al finalizar la canción.

### Controles

| Tecla | Función |
|-------|---------|
| ESPACIO | Seleccionar el color del guante |
| Clic izquierdo | Seleccionar las referencias corporales |
| R | Reiniciar o repetir |
| S | Guardar imágenes intermedias del sistema de seguridad |
| Q / ESC | Salir del programa |

## 7. Limitaciones y posibles mejoras

Durante el desarrollo del proyecto hemos encontrado diferentes dificultades relacionadas con la iluminación, las oclusiones del guante, las diferencias corporales y los retrasos del jugador respecto al bailarín.

Aunque hemos introducido diferentes soluciones para reducir estos problemas, planteamos las siguientes mejoras:

- Seguimiento de ambas manos.
- Detección automática de las referencias corporales.
- Incorporación de diferentes canciones.
- Diferentes niveles de dificultad.
- Posibilidad de jugar con varios jugadores.
- Mayor robustez frente a cambios de iluminación.
