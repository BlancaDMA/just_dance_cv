# JUST DANCE – Computer Vision

Proyecto final de Visión por Ordenador I  
Ingeniería Matemática – ICAI, Universidad Pontificia Comillas

## 1. Descripción del proyecto

El objetivo de nuestro proyecto es desarrollar un videojuego inspirado en Just Dance utilizando técnicas de visión por ordenador.

El juego reproduce un vídeo con una coreografía mientras captura los movimientos del jugador a través de una webcam. Para detectar estos movimientos, el jugador lleva un guante de un color llamativo que permite identificar fácilmente la posición de su mano mediante técnicas de segmentación por color y detección de contornos.

A partir de las posiciones del guante del bailarín y del jugador, comparamos sus movimientos para evaluar su similitud y asignar una puntuación en tiempo real.

Además, hemos incorporado un sistema de seguridad mediante el reconocimiento de patrones geométricos, de forma que el usuario debe introducir una contraseña utilizando tarjetas físicas antes de poder acceder al videojuego.

Todo el proyecto se ha desarrollado en Python, utilizando principalmente OpenCV y aplicando diferentes técnicas aprendidas durante las prácticas de la asignatura.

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

El proyecto se divide en diferentes etapas. Algunas se realizan previamente y solo es necesario repetirlas cuando cambiamos de cámara o de coreografía. El resto se ejecuta en tiempo real durante la partida.

### 4.1. Calibración de la cámara

Antes de utilizar el videojuego realizamos una calibración de la cámara para corregir las posibles distorsiones introducidas por la lente.

Para ello utilizamos un tablero de ajedrez de 7 x 10 esquinas interiores y capturamos diferentes imágenes desde distintas posiciones y orientaciones.

El proceso consiste en:

1. Capturar imágenes del tablero.
2. Detectar las esquinas mediante `cv2.findChessboardCorners()`.
3. Mejorar la precisión de las esquinas con `cv2.cornerSubPix()`.
4. Obtener las coordenadas tridimensionales de los puntos del tablero.
5. Calcular los parámetros de calibración mediante `cv2.calibrateCamera()`.
6. Guardar la matriz de parámetros intrínsecos y los coeficientes de distorsión.

Los resultados se almacenan en `calib.npz`, evitando tener que repetir la calibración cada vez que iniciamos el juego.

Durante la ejecución del programa, corregimos las imágenes capturadas por la webcam mediante `cv2.undistort()`.

También aplicamos una transformación horizontal para obtener una imagen en espejo, haciendo que resulte más intuitivo seguir los movimientos del bailarín.

Esta parte está basada principalmente en la Práctica 2 de la asignatura.

### 4.2. Sistema de seguridad

Antes de acceder al videojuego, el usuario debe introducir una contraseña formada por una secuencia de patrones geométricos.

El sistema es capaz de reconocer cuatro tipos de tarjetas:

- Círculo.
- Triángulo.
- Cuadrado.
- Líneas.

La contraseña establecida para acceder al juego es:

**Círculo → Triángulo → Círculo → Líneas**

Para detectar los patrones, el usuario debe colocar las tarjetas dentro del recuadro central que aparece en la pantalla.

El procesamiento de las imágenes sigue los siguientes pasos:

1. Selección de una región de interés (ROI) de la imagen.
2. Conversión a escala de grises.
3. Aplicación de un filtro gaussiano para reducir el ruido.
4. Binarización invertida mediante el método de Otsu.
5. Apertura morfológica para eliminar pequeñas manchas.
6. Detección de contornos.
7. Eliminación de contornos demasiado pequeños o que tocan los bordes de la región.
8. Clasificación de las figuras.

Para distinguir entre círculos, triángulos y cuadrados utilizamos la aproximación poligonal de los contornos, el número de vértices y la circularidad.

La circularidad se calcula mediante:

C = 4 · π · Área / Perímetro²

En el caso de las tarjetas con líneas, utilizamos el detector de bordes de Canny y la transformada probabilística de Hough para detectar los diferentes segmentos.

Para evitar que un error puntual de detección introduzca una figura incorrecta, exigimos que el mismo patrón se detecte durante 15 frames consecutivos antes de almacenarlo.

Además, es necesario retirar cada tarjeta antes de introducir la siguiente, evitando que una misma figura se contabilice varias veces.

Una vez introducidos los cuatro patrones, se comprueba si coinciden con la contraseña establecida. Si es correcta, se concede el acceso al videojuego. En caso contrario, se deniega el acceso y se permite volver a intentarlo.

### 4.3. Extracción de la coreografía

Para evitar tener que detectar simultáneamente el guante del bailarín y el del jugador durante la partida, procesamos previamente el vídeo de la coreografía.

Este procesamiento se realiza mediante el archivo `extract_choreography.py`.

En cada frame del vídeo realizamos los siguientes pasos:

1. Seleccionamos una región de interés alrededor del bailarín.
2. Convertimos la imagen del espacio de color BGR a HSV.
3. Aplicamos una máscara para seleccionar el color amarillo del guante.
4. Eliminamos de la máscara la zona correspondiente al marcador de puntuación del vídeo.
5. Aplicamos una apertura morfológica para reducir el ruido.
6. Detectamos los contornos de las regiones obtenidas.
7. Seleccionamos el contorno de mayor área.
8. Calculamos el centro del guante utilizando los momentos de la imagen.

La selección de una región de interés permite evitar posibles detecciones incorrectas provocadas por las puntuaciones, los pictogramas, las letras y otros elementos presentes en el vídeo original.

Las coordenadas obtenidas se normalizan respecto al tamaño de la región de interés.

En aquellos frames en los que no conseguimos detectar el guante, almacenamos inicialmente valores NaN. Posteriormente, utilizamos una interpolación lineal para completar la trayectoria entre las posiciones detectadas.

Sin embargo, también guardamos un vector booleano que indica en qué frames se ha detectado realmente el guante, para poder ignorar los frames sin detección durante la evaluación del jugador.

Toda esta información se almacena en `coreografia.npz`:

- `t`: instante de tiempo de cada frame.
- `x`: coordenada horizontal del guante.
- `y`: coordenada vertical del guante.
- `detectado`: indica si el guante se ha detectado realmente.
- `fps`: número de frames por segundo del vídeo.

De esta forma reducimos el procesamiento necesario durante la partida.

### 4.4. Selección de las referencias del bailarín

Uno de los principales problemas que encontramos es que el jugador y el bailarín del vídeo pueden tener tamaños diferentes o encontrarse a distintas distancias de la cámara.

Por este motivo, no podemos comparar directamente las coordenadas en píxeles de ambas manos.

Para solucionar este problema, seleccionamos dos puntos de referencia del cuerpo del bailarín:

- Centro de los hombros.
- Centro de la cadera.

Utilizamos el centro de los hombros como origen de coordenadas y la distancia entre los hombros y la cadera como factor de escala.

Estos valores se seleccionan manualmente mediante `mark_video_reference.py` y se almacenan en `coreografia_ref.npz`.

Esta selección solamente se realiza una vez por coreografía.

### 4.5. Selección del color del guante del jugador

Para detectar el guante del jugador, primero necesitamos conocer su color.

En lugar de establecer un color fijo, permitimos que el usuario seleccione su propio guante al comenzar la partida.

Para ello, aparece un recuadro amarillo en el centro de la pantalla que el jugador debe cubrir completamente con el guante y pulsar la tecla ESPACIO.

Convertimos la región seleccionada al espacio de color HSV y calculamos la mediana de sus componentes:

- H: tono.
- S: saturación.
- V: valor o luminosidad.

A partir de estos valores establecemos un rango de colores que permite detectar el guante incluso cuando existen pequeñas variaciones en la iluminación.

La utilización del espacio HSV facilita la segmentación por color frente al espacio BGR.

### 4.6. Seguimiento del guante del jugador

Una vez seleccionado el color, utilizamos las funciones desarrolladas en `tracker.py` para detectar la posición de la mano del jugador en tiempo real.

Para cada imagen capturada por la webcam:

1. Convertimos la imagen al espacio de color HSV.
2. Aplicamos una máscara utilizando el rango de colores seleccionado.
3. Realizamos una apertura morfológica para eliminar el ruido.
4. Detectamos los contornos de las zonas del color seleccionado.
5. Seleccionamos el contorno de mayor área.
6. Comprobamos que supera un área mínima.
7. Calculamos el centro del contorno mediante momentos.

Las coordenadas del centro se calculan como:

cx = M10 / M00

cy = M01 / M00

Además, dibujamos un rectángulo verde alrededor del guante detectado para que el jugador pueda comprobar que el seguimiento se está realizando correctamente.

En caso de no detectar ningún contorno válido, la función devuelve `None`.

### 4.7. Selección de las referencias del jugador

Al igual que con el bailarín del vídeo, necesitamos obtener dos puntos de referencia del cuerpo del jugador.

Para que el usuario pueda realizar este proceso sin ayuda de otra persona, hemos implementado un sistema de captura automática de fotografías.

El funcionamiento es el siguiente:

1. El jugador dispone de 10 segundos para colocarse delante de la cámara.
2. Se captura una fotografía automáticamente.
3. El jugador se acerca al ordenador y selecciona el centro de sus hombros y de su cadera sobre la fotografía.
4. Los puntos seleccionados se muestran en verde sobre la imagen de la cámara en tiempo real.
5. El jugador dispone de otros 10 segundos para volver a colocarse en la posición inicial.
6. Una vez finalizada la cuenta atrás, comienza la partida.

Esto permite establecer las referencias corporales sin necesidad de que otra persona maneje el ordenador.

### 4.8. Normalización y comparación de movimientos

Una vez obtenidas las referencias corporales del bailarín y del jugador, normalizamos las coordenadas de ambos guantes.

La normalización consiste en restar el origen de coordenadas y dividir entre la distancia entre los hombros y la cadera:

P_normalizado = (P - Origen) / Escala

De esta forma, podemos comparar las posiciones relativas de las manos respecto al cuerpo, independientemente de las diferencias iniciales de tamaño y posición entre el bailarín y el jugador.

Para comparar ambas posiciones utilizamos la distancia euclídea:

d = ||P_bailarín - P_jugador||

Cuanto menor sea la distancia obtenida, mayor será la similitud entre ambas posiciones.

A partir de esta distancia calculamos una puntuación entre 0 y 100:

Puntuación = max(0, 100 · (1 - d / DISTANCIA_MAX))

La variable `DISTANCIA_MAX` permite modificar la exigencia del videojuego.

También transformamos las coordenadas normalizadas del bailarín al sistema de coordenadas de la cámara del jugador. De esta manera podemos dibujar un punto azul indicando dónde debería encontrarse el guante del jugador en cada momento.

### 4.9. Tolerancia temporal

Durante las primeras pruebas observamos que comparar únicamente las posiciones de las manos en el mismo frame resultaba demasiado estricto.

El jugador puede realizar correctamente un movimiento, pero con un pequeño retraso respecto al bailarín, especialmente en las coreografías más rápidas.

Para solucionar este problema, hemos introducido una tolerancia temporal de 0,60 segundos.

En lugar de comparar la posición actual del jugador únicamente con la posición actual del bailarín, también la comparamos con las posiciones del bailarín durante los frames anteriores incluidos en ese intervalo.

Finalmente, nos quedamos con la mejor puntuación obtenida.

De esta forma permitimos pequeños retrasos en los movimientos sin penalizar excesivamente al jugador.

### 4.10. Gestión de oclusiones y detecciones incorrectas

Otro de los problemas encontrados durante el desarrollo es que, en determinados movimientos, el bailarín esconde la mano detrás del cuerpo o el guante queda fuera de la región de interés.

Además, dependiendo de la ropa del jugador y del bailarín, puede ocurrir que uno de los guantes sea parcialmente visible mientras que el otro no.

Para reducir las penalizaciones incorrectas hemos introducido diferentes condiciones:

- Si no se ha detectado el guante del bailarín, no se evalúa ese frame.
- Si la posición esperada del guante queda fuera de la imagen de la webcam, no se evalúa el movimiento.
- Si el guante del bailarín está cerca del torso, se ignora ese frame.
- Si el guante del bailarín ha estado recientemente oculto, se flexibiliza la evaluación del jugador.

Para ello hemos definido una región rectangular alrededor del torso utilizando coordenadas normalizadas.

Esta región se extiende también por debajo de la cadera para tener en cuenta movimientos en los que la mano queda parcialmente oculta por la ropa.

Si no detectamos el guante del jugador cuando el movimiento sí es evaluable y no existe una oclusión reciente del bailarín, se asigna una puntuación de cero.

Estas condiciones permiten obtener una evaluación más justa y hacen que el videojuego resulte más entretenido.

### 4.11. Sistema de puntuación

En lugar de mostrar una calificación en cada frame, agrupamos las puntuaciones obtenidas durante intervalos de un segundo.

Calculamos la media de las puntuaciones válidas del intervalo y clasificamos el movimiento en tres categorías:

| Calificación | Precisión | Puntos |
|--------------|-----------|--------|
| PERFECT | Mayor o igual al 68 % | 100 |
| GOOD | Entre el 30 % y el 68 % | 50 |
| MISS | Inferior al 30 % | 0 |

Si durante un intervalo no se ha obtenido ninguna puntuación válida, no se asigna ninguna calificación.

Los puntos se van acumulando durante la partida y se muestran en tiempo real.

Una vez finalizada la coreografía, se muestra una pantalla de resultados con:

- Puntuación total.
- Número de PERFECT.
- Número de GOOD.
- Número de MISS.
- Precisión media de las comparaciones evaluadas.

### 4.12. Reproducción del vídeo y del audio

Para reproducir la música de la coreografía, extraemos previamente el audio del vídeo original mediante MoviePy y lo almacenamos en formato WAV.

Durante la partida utilizamos Pygame para reproducir este archivo.

Uno de los problemas que pueden aparecer al procesar imágenes en tiempo real es que el vídeo se reproduzca más lentamente que la música.

Para evitarlo, utilizamos el tiempo transcurrido de la reproducción del audio para calcular qué frame del vídeo debería mostrarse en cada instante.

Si el procesamiento se retrasa, avanzamos hasta el frame correspondiente para mantener la sincronización entre el vídeo y la música.

En caso de no disponer del archivo de audio, el juego utiliza un reloj interno para controlar el avance del vídeo.

## 5. Interfaz del videojuego

La interfaz se ha desarrollado utilizando OpenCV y tiene una resolución de 1280 x 720 píxeles.

Durante la partida se muestran:

- El vídeo original de la coreografía.
- La imagen de la webcam en la esquina superior derecha.
- Un rectángulo verde alrededor del guante del jugador.
- Un punto azul indicando la posición esperada de la mano.
- La puntuación acumulada.
- La calificación del último movimiento.
- Una barra de progreso de la canción.
- Los FPS del programa.

El programa se organiza mediante diferentes estados, permitiendo controlar las distintas etapas del videojuego desde un único archivo principal.

```text
SEGURIDAD
    │
    ▼
PREP_COLOR
    │
    ▼
PREP_CUERPO
    │
    ▼
CUENTA_ATRAS
    │
    ▼
BAILE
    │
    ▼
RESULTADOS
```

Desde la pantalla de resultados es posible volver a jugar sin necesidad de cerrar el programa ni volver a introducir la contraseña.

## 6. Técnicas de las prácticas utilizadas

Durante el desarrollo del proyecto hemos intentado reutilizar al máximo las técnicas y funciones implementadas durante las prácticas de la asignatura, adaptándolas al funcionamiento en tiempo real del videojuego.

| Práctica | Técnicas utilizadas | Aplicación en el proyecto |
|----------|---------------------|--------------------------|
| Práctica 1 | Espacios de color, escala de grises, segmentación HSV y almacenamiento de imágenes | Detección de los guantes y procesamiento de las tarjetas |
| Práctica 2 | Calibración de cámara, detección de esquinas y corrección de distorsión | Corrección de las imágenes capturadas por la webcam |
| Práctica 3 | Filtro gaussiano, binarización, erosión, dilatación y apertura morfológica | Eliminación de ruido y detección de patrones y guantes |
| Práctica 4 | Detector de bordes de Canny y transformada de Hough | Reconocimiento de las tarjetas con líneas |
| Práctica 5 | Lectura de vídeos y selección de regiones de interés | Extracción de la coreografía y selección del color del guante |

Además, hemos incorporado otras técnicas necesarias para el funcionamiento del videojuego:

- Detección y aproximación de contornos.
- Cálculo de áreas y perímetros.
- Circularidad de figuras geométricas.
- Cálculo de centroides mediante momentos.
- Interpolación lineal.
- Normalización de coordenadas.
- Distancia euclídea.
- Comparación de posiciones con tolerancia temporal.
- Sincronización de vídeo y audio.

En algunos casos hemos utilizado las funciones implementadas durante las prácticas y, en otros, las funciones equivalentes de OpenCV para mejorar la velocidad de procesamiento.

## 7. Cómo ejecutar el proyecto

Todos los comandos deben ejecutarse desde la carpeta principal `just_dance_cv`.

### Paso 1. Activar el entorno de trabajo

Si se utiliza el entorno de las prácticas:

```bash
conda activate voi-lab
```

### Paso 2. Calibrar la cámara

Si se utiliza una cámara diferente a la empleada durante el desarrollo, es recomendable volver a calibrarla.

Primero capturamos las imágenes del tablero:

```bash
python src/calibration/capture_images.py
```

Pulsamos ESPACIO para guardar cada fotografía y `q` cuando hayamos terminado.

Posteriormente realizamos la calibración:

```bash
python src/calibration/calibrate.py
```

Este programa genera el archivo:

```text
data/calibration/calib.npz
```

### Paso 3. Preparar la coreografía

El vídeo debe encontrarse en:

```text
data/choreographies/coreografia.mp4
```

Si queremos utilizar una nueva coreografía, será necesario actualizar los archivos que contienen la trayectoria del guante, las referencias corporales y el audio.

Para extraer las posiciones del guante:

```bash
python -c "from src.game.extract_choreography import extraer_coreografia; extraer_coreografia()"
```

Para seleccionar las referencias corporales del bailarín:

```bash
python -c "from src.game.mark_video_reference import marcar_referencias; marcar_referencias()"
```

Para extraer el audio:

```bash
python src/game/extract_audio.py
```

Si cambiamos de coreografía, también puede ser necesario modificar el rango HSV del guante del bailarín y la región de interés del vídeo.

### Paso 4. Iniciar el videojuego

Una vez preparados los archivos necesarios, ejecutamos:

```bash
python src/main.py
```

Si utilizamos la coreografía y la calibración ya incluidas en el proyecto, podemos ejecutar directamente este último comando.

### Paso 5. Jugar

1. Introducir la contraseña utilizando las tarjetas.
2. Seleccionar el color del guante.
3. Colocarse delante de la cámara.
4. Seleccionar el centro de los hombros y de la cadera.
5. Volver a colocarse sobre los puntos verdes.
6. Esperar a que termine la cuenta atrás.
7. Seguir los movimientos de la coreografía.
8. Consultar los resultados obtenidos.

## 8. Controles

### Durante el videojuego

| Control | Función |
|---------|---------|
| ESPACIO | Seleccionar el color del guante |
| Clic izquierdo | Seleccionar las referencias corporales |
| R | Reiniciar la contraseña, repetir la fotografía o volver a jugar, dependiendo del estado |
| S | Guardar las imágenes intermedias del sistema de seguridad |
| Q | Salir del programa |
| ESC | Salir del programa |

### Durante la selección de las referencias del bailarín

| Control | Función |
|---------|---------|
| A | Retroceder un segundo en el vídeo |
| D | Avanzar un segundo en el vídeo |
| Clic izquierdo | Seleccionar los puntos de referencia |
| ESPACIO | Guardar las referencias |
| R | Repetir la selección |
| ESC | Salir sin guardar |

## 9. Parámetros modificables

Para facilitar el ajuste de la dificultad y del funcionamiento del videojuego, hemos definido diferentes parámetros en `main.py`.

| Parámetro | Valor actual | Función |
|-----------|--------------|---------|
| DISTANCIA_MAX | 1.3 | Distancia máxima para obtener una puntuación positiva |
| VENTANA_MOVIMIENTO | 1.0 s | Intervalo de tiempo entre calificaciones |
| TOLERANCIA_TIEMPO | 0.60 s | Retraso permitido respecto al bailarín |
| UMBRAL_PERFECT | 68 | Precisión mínima para obtener PERFECT |
| UMBRAL_GOOD | 30 | Precisión mínima para obtener GOOD |
| TIEMPO_FOTO | 10 s | Tiempo para colocarse antes de la fotografía |
| TIEMPO_COLOCACION | 10 s | Tiempo para volver a la posición inicial |
| ANCHO_TORSO | 0.45 | Semianchura de la región de exclusión del torso |
| TORSO_SUPERIOR | -0.15 | Límite superior de la región del torso |
| TORSO_INFERIOR | 1.8 | Límite inferior de la región del torso |
| ROI_VIDEO | (0.25, 0.15, 0.75, 0.85) | Región de interés de la coreografía |

Estos parámetros nos permiten adaptar la exigencia del juego a la velocidad de la canción y reducir las penalizaciones provocadas por problemas de detección.

## 10. Resultados y dificultades encontradas

Durante el desarrollo hemos ido realizando diferentes pruebas para mejorar el funcionamiento del videojuego.

En el archivo de la coreografía utilizado en el proyecto disponemos de 6436 frames a 30 FPS, de los cuales aproximadamente el 77,92 % contiene una detección del guante.

Este porcentaje corresponde a la detección del guante del bailarín en el vídeo original, no a la precisión del jugador durante una partida.

Las principales dificultades que hemos encontrado han sido:

- Las variaciones de iluminación durante la detección del guante.
- La aparición de elementos del mismo color en el vídeo.
- Las diferencias de tamaño entre el jugador y el bailarín.
- Los pequeños retrasos del jugador al realizar los movimientos.
- La ocultación del guante detrás del cuerpo.
- Las diferencias en la ropa del bailarín y del jugador.
- La sincronización del vídeo con la música.
- La necesidad de seleccionar las referencias corporales sin ayuda de otra persona.

Para solucionar estos problemas hemos utilizado regiones de interés, normalización de coordenadas, tolerancia temporal, regiones de exclusión alrededor del cuerpo y procesamiento previo de la coreografía.

Estas modificaciones permiten reducir el número de penalizaciones incorrectas y conseguir un funcionamiento más adecuado para un videojuego.

## 11. Limitaciones y posibles mejoras

Aunque hemos conseguido desarrollar un videojuego que integra diferentes técnicas de visión por ordenador, existen algunas limitaciones:

- Solamente se realiza el seguimiento de una mano.
- La detección depende del color del guante y de la iluminación.
- Pueden producirse detecciones incorrectas si aparecen objetos del mismo color.
- Las referencias corporales se seleccionan manualmente.
- El jugador debe mantener aproximadamente la posición y distancia establecidas al comienzo de la partida.
- El sistema está preparado para una coreografía concreta.

Como posibles mejoras futuras planteamos:

- Incorporar diferentes canciones y niveles de dificultad.
- Detectar ambas manos y otras partes del cuerpo.
- Obtener automáticamente las referencias corporales.
- Actualizar las referencias del jugador durante la partida.
- Mejorar la detección del guante en condiciones de iluminación variables.
- Incorporar un sistema de almacenamiento de puntuaciones.
- Permitir partidas con varios jugadores.

## 12. Conclusiones

Con este proyecto hemos conseguido integrar diferentes técnicas aprendidas durante las prácticas de Visión por Ordenador en una aplicación interactiva.

Hemos desarrollado un videojuego inspirado en Just Dance que permite reconocer patrones geométricos para acceder al sistema, detectar y seguir el movimiento de un guante, comparar las posiciones del jugador con las de una coreografía y proporcionar una puntuación en tiempo real.

Durante el desarrollo hemos comprobado la importancia de adaptar las técnicas de procesamiento de imágenes a las condiciones reales de funcionamiento, teniendo en cuenta factores como la iluminación, las oclusiones, las diferencias de escala y el tiempo de reacción del jugador.

El resultado es un videojuego que combina diferentes técnicas de visión por ordenador sin necesidad de utilizar modelos de aprendizaje profundo, aprovechando principalmente los conocimientos adquiridos durante la asignatura.
