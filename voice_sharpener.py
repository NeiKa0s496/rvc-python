# Instalar librerías necesarias
!pip install pedalboard noisereduce soundfile

import numpy as np
from pedalboard.io import AudioFile
from pedalboard import *
import noisereduce as nr
import soundfile as sf
from IPython.display import Audio, display
import os

# Crear directorio para audios si no existe
os.makedirs('audios', exist_ok=True)

sr = 44100  # Tasa de muestreo

# Leer archivo de audio (

try:
    with AudioFile('aqui va el nombre ').resampled_to(sr) as f:
        audio = f.read(f.frames)
except FileNotFoundError:
    print("¡Por favor sube el archivo a Colab primero!")
    # Alternativa: usar un widget de subida de archivos
    from google.colab import files
    uploaded = files.upload()
    filename = list(uploaded.keys())[0]
    with AudioFile(filename).resampled_to(sr) as f:
        audio = f.read(f.frames)

# Eliminar ruido
reduced_noise = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.75)

# Aplicar efectos
board = Pedalboard([
    NoiseGate(threshold_db=-30, ratio=1.5, release_ms=250),  # Compuerta de ruido
    Compressor(threshold_db=-16, ratio=2.5),                 # Compresor
    LowShelfFilter(cutoff_frequency_hz=400, gain_db=10, q=1), # Filtro de graves
    Gain(gain_db=10)                                         # Ganancia
])

effected = board(reduced_noise, sr)

# Guardar audio procesado
with AudioFile('', 'w', sr, effected.shape[0]) as f:
    f.write(effected)

print("¡Procesamiento de audio completo!")
print("Audio original guardado como ''")
print("Audio mejorado guardado como ''")

# Reproducir audio en Colab
print("\nAudio original:")
display(Audio(audio[0], rate=sr))

print("Audio mejorado:")
display(Audio(effected[0], rate=sr))

# Descargar el archivo de audio mejorado
from google.colab import files
files.download('')