"""
Extrae la música del vídeo de la coreografía a un .wav para que pygame la pueda reproducir
Se ejecuta UNA vez por coreografia, para tener los datos de esta

Instalar: moviepy pygame
"""
import os

#depende de como este muviepy
try:
    from moviepy import VideoFileClip            #si moviepy 2.x
except ImportError:
    from moviepy.editor import VideoFileClip     #si moviepy 1.x

#sube de src/game/ a la raíz del proyecto
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIDEO_PATH = os.path.join(ROOT, "data", "choreographies", "coreografia.mp4")
AUDIO_PATH = os.path.join(ROOT, "data", "choreographies", "coreografia.wav")

clip = VideoFileClip(VIDEO_PATH)
clip.audio.write_audiofile(AUDIO_PATH) #guarda solo el audio
clip.close()  #libera el archivo
print("Audio guardado en", AUDIO_PATH)
