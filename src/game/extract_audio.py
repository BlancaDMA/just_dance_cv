"""
Extrae la música del vídeo de la coreografía a un .wav para que pygame la pueda reproducir.
Se ejecuta UNA vez (offline). No necesita tener ffmpeg instalado: moviepy trae el suyo.

Instalar antes (con voi-lab activado):
    pip install moviepy pygame
"""
import os

try:
    from moviepy import VideoFileClip            # moviepy 2.x
except ImportError:
    from moviepy.editor import VideoFileClip     # moviepy 1.x

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIDEO_PATH = os.path.join(ROOT, "data", "choreographies", "coreografia.mp4")
AUDIO_PATH = os.path.join(ROOT, "data", "choreographies", "coreografia.wav")

clip = VideoFileClip(VIDEO_PATH)
clip.audio.write_audiofile(AUDIO_PATH)
clip.close()
print("Audio guardado en", AUDIO_PATH)
