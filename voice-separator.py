import os
import torch
import numpy as np
import IPython.display as ipd
from scipy import signal
from scipy.signal import butter, filtfilt, iirfilter
import warnings
warnings.filterwarnings('ignore')

# @markdown # **1. Instala los paquetes Requeridos**

!pip install -q demucs torchaudio soundfile librosa noisereduce ffmpeg-python yt-dlp pydub

print("¡Todos los paquetes se instalaron correctamente!")

# Verificar y configurar GPU
def configurar_gpu():
    """Configurar GPU para máximo rendimiento"""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        nombre_gpu = torch.cuda.get_device_name(0)
        memoria_gpu = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU detectada: {nombre_gpu}")
        print(f"Memoria GPU: {memoria_gpu:.1f} GB")
        torch.cuda.empty_cache()
        return True
    else:
        print("No se detectó GPU, usando CPU (será más lento)")
        return False

gpu_disponible = configurar_gpu()

# @markdown # **2. Elige el método de Entrada**

# @markdown ### **Selecciona cómo quieres cargar tu audio:**
metodo_entrada = "Subir Archivo"  # @param ["YouTube", "Subir Archivo"]

def descargar_audio_youtube_avanzado(url, ruta_salida="/content"):
    """Descargar audio desde YouTube con múltiples métodos"""
    import yt_dlp
    import random

    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    ]

    opciones_ydl = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(ruta_salida, '%(title)s.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'no_warnings': False,
        'ignoreerrors': True,
        'quiet': False,
        'user_agent': random.choice(user_agents),
    }

    # Método 1: Configuración estándar
    try:
        print("Intentando descarga...")
        with yt_dlp.YoutubeDL(opciones_ydl) as ydl:
            info = ydl.extract_info(url, download=True)
            nombre_archivo = ydl.prepare_filename(info)
            nombre_base = os.path.splitext(nombre_archivo)[0]
            nombre_wav = nombre_base + '.wav'
            return nombre_wav, info.get('title', 'audio_youtube')
    except Exception as e:
        print(f"⚠️ Método 1 falló: {e}")

    # Método 2: Formato m4a
    try:
        print("🔄 Intentando con formato m4a...")
        opciones_ydl['format'] = 'bestaudio[ext=m4a]/bestaudio'
        with yt_dlp.YoutubeDL(opciones_ydl) as ydl:
            info = ydl.extract_info(url, download=True)
            nombre_archivo = ydl.prepare_filename(info)
            if nombre_archivo.endswith('.m4a'):
                nombre_wav = nombre_archivo.replace('.m4a', '.wav')
                !ffmpeg -i "{nombre_archivo}" "{nombre_wav}" -y
                os.remove(nombre_archivo)
                return nombre_wav, info.get('title', 'audio_youtube')
    except Exception as e:
        print(f"⚠️ Método 2 falló: {e}")

    return None, None

# Interfaz para YouTube
if metodo_entrada == "YouTube":
    print("Modo: Descargar desde YouTube")
    print("\n" + "="*50)

    # @markdown ### **Pega tu URL de YouTube aquí:**
    url_youtube = ""  # @param {type:"string"}
    # @markdown *Ejemplos: https://www.youtube.com/watch?v=... o https://youtu.be/...*

    if url_youtube and any(dominio in url_youtube for dominio in ['youtube.com', 'youtu.be']):
        print(f"Descargando: {url_youtube}")
        archivo_entrada, nombre_base = descargar_audio_youtube_avanzado(url_youtube)

        if archivo_entrada and os.path.exists(archivo_entrada):
            print(f"✅ Descargado exitosamente: {nombre_base}")
        else:
            print("❌ No se pudo descargar el audio de YouTube")
            print("Usando archivo de ejemplo...")
            !wget -q https://github.com/facebookresearch/demucs/releases/download/v3.0.4/sample.mp3
            archivo_entrada = "sample.mp3"
            nombre_base = "ejemplo"
    else:
        print("❌ No se proporcionó URL válida de YouTube")
        print("Descargando archivo de ejemplo...")
        !wget -q https://github.com/facebookresearch/demucs/releases/download/v3.0.4/sample.mp3
        archivo_entrada = "sample.mp3"
        nombre_base = "ejemplo"

# Interfaz para Subir Archivo
else:
    print("Modo: Subir Archivo Local")
    print("\n" + "="*50)
    print("**Haz clic en el botón para examinar y seleccionar tu archivo:**")

    from google.colab import files
    import time

    uploaded = files.upload()

    if uploaded:
        archivo_entrada = list(uploaded.keys())[0]
        nombre_base = os.path.splitext(archivo_entrada)[0]

        with open(archivo_entrada, 'wb') as f:
            f.write(uploaded[archivo_entrada])

        print(f"✅ Archivo subido exitosamente: {archivo_entrada}")
        print(f" Tamaño del archivo: {len(uploaded[archivo_entrada]) / 1024 / 1024:.2f} MB")
    else:
        print("❌ No se subió ningún archivo")
        print("Descargando archivo de ejemplo...")
        !wget -q https://github.com/facebookresearch/demucs/releases/download/v3.0.4/sample.mp3
        archivo_entrada = "sample.mp3"
        nombre_base = "ejemplo"

# Mostrar información del archivo
print(f"\nArchivo a procesar: {archivo_entrada}")
print(f"Nombre: {nombre_base}")

# Reproducir audio original
print("\n🎧 Audio Original:")
try:
    ipd.display(ipd.Audio(archivo_entrada))
except Exception as e:
    print(f"⚠️ No se pudo reproducir el audio: {e}")

# @markdown # **Paso 3: Configuración de Procesamiento**

# @markdown ### **Ajustes de Procesamiento:**
eliminar_reverb = True  # @param {type:"boolean"}
reducir_ruido = True  # @param {type:"boolean"}
mejorar_claridad = True  # @param {type:"boolean"}
eliminar_silencios = True  # @param {type:"boolean"}
umbral_silencios = -40  # @param {type:"slider", min:-60, max:-20, step:5}
formato_salida = "WAV"  # @param ["WAV", "MP3"]

print("\n⚙️ Configuración de procesamiento:")
print(f"   • Eliminar reverb: {'✅' if eliminar_reverb else '❌'}")
print(f"   • Reducir ruido: {'✅' if reducir_ruido else '❌'}")
print(f"   • Mejorar claridad: {'✅' if mejorar_claridad else '❌'}")
print(f"   • Eliminar silencios: {'✅' if eliminar_silencios else '❌'}")
if eliminar_silencios:
    print(f"   • Umbral de silencio: {umbral_silencios} dB")
print(f"   • Formato de salida: {formato_salida}")

class SeparadorVocalesColab:
    def __init__(self):
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n Usando dispositivo: {self.dispositivo}")
        if self.dispositivo == "cuda":
            torch.backends.cudnn.benchmark = True

    def separar_vocales_demucs(self, ruta_entrada, directorio_salida="/content/salida"):
        """Separar vocales usando Demucs"""
        print("\n Iniciando separación de vocales...")

        os.makedirs(directorio_salida, exist_ok=True)

        import time
        inicio = time.time()

        # Ejecutar Demucs
        !demucs --two-stems=vocals -d "{self.dispositivo}" --float32 "{ruta_entrada}" -o "{directorio_salida}"

        tiempo = time.time() - inicio
        print(f"Tiempo de separación: {tiempo:.2f} segundos")

        # Encontrar archivos de salida
        nombre_base = os.path.splitext(os.path.basename(ruta_entrada))[0]
        directorio_modelo = os.path.join(directorio_salida, "htdemucs", nombre_base)

        ruta_vocales = os.path.join(directorio_modelo, "vocals.wav")
        ruta_instrumental = os.path.join(directorio_modelo, "no_vocals.wav")

        if os.path.exists(ruta_vocales):
            print("Separación completada exitosamente")
            return ruta_vocales, ruta_instrumental
        else:
            raise FileNotFoundError("La separación de vocales falló")

    def eliminar_silencios(self, ruta_audio, ruta_salida, umbral_db=-40, silencio_min_ms=500, padding_ms=300):
        """
        Eliminar silencios y sonidos vacíos del audio

        Args:
            ruta_audio: Ruta del archivo de audio
            ruta_salida: Ruta donde guardar el audio sin silencios
            umbral_db: Umbral en dB para considerar como silencio (más negativo = más sensible)
            silencio_min_ms: Duración mínima en ms para considerar un segmento como silencio
            padding_ms: Tiempo extra para mantener antes/después de segmentos de voz
        """
        import soundfile as sf
        from pydub import AudioSegment, silence
        import tempfile

        print(f"   🔇 Eliminando silencios (umbral: {umbral_db}dB)...")

        # Cargar audio con pydub
        if ruta_audio.endswith('.wav'):
            audio = AudioSegment.from_wav(ruta_audio)
        elif ruta_audio.endswith('.mp3'):
            audio = AudioSegment.from_mp3(ruta_audio)
        else:
            # Convertir a wav temporalmente
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
            !ffmpeg -i "{ruta_audio}" "{temp_path}" -y
            audio = AudioSegment.from_wav(temp_path)
            os.unlink(temp_path)

        # Detectar segmentos no silenciosos
        segmentos_no_silencio = silence.detect_nonsilent(
            audio,
            min_silence_len=silencio_min_ms,
            silence_thresh=umbral_db
        )

        if not segmentos_no_silencio:
            print("   ⚠️ No se encontraron segmentos con audio, guardando archivo original")
            audio.export(ruta_salida, format="wav")
            return ruta_salida

        # Aplicar padding a los segmentos
        segmentos_con_padding = []
        for start, end in segmentos_no_silencio:
            start = max(0, start - padding_ms)
            end = min(len(audio), end + padding_ms)
            segmentos_con_padding.append((start, end))

        # Combinar segmentos superpuestos
        segmentos_combinados = []
        segmentos_con_padding.sort(key=lambda x: x[0])

        current_start, current_end = segmentos_con_padding[0]
        for start, end in segmentos_con_padding[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                segmentos_combinados.append((current_start, current_end))
                current_start, current_end = start, end
        segmentos_combinados.append((current_start, current_end))

        # Crear audio sin silencios
        segmentos_audio = []
        for start, end in segmentos_combinados:
            segmentos_audio.append(audio[start:end])

        if segmentos_audio:
            audio_sin_silencios = segmentos_audio[0]
            for segmento in segmentos_audio[1:]:
                audio_sin_silencios = audio_sin_silencios + segmento

            duracion_original = len(audio) / 1000.0
            duracion_final = len(audio_sin_silencios) / 1000.0
            reduccion = (1 - duracion_final/duracion_original) * 100

            print(f"   📏 Duración: {duracion_original:.1f}s → {duracion_final:.1f}s")
            print(f"   🗑️  Reducción: {reduccion:.1f}% de silencios eliminados")

            # Exportar audio sin silencios
            audio_sin_silencios.export(ruta_salida, format="wav")
            return ruta_salida
        else:
            print("   ⚠️ No quedaron segmentos después de eliminar silencios")
            audio.export(ruta_salida, format="wav")
            return ruta_salida

    def mejorar_vocales(self, ruta_vocales, ruta_salida, eliminar_reverb=True, reducir_ruido=True,
                       mejorar_claridad=True, eliminar_silencios=True, umbral_silencios=-40):
        """Mejorar calidad de vocales"""
        import soundfile as sf
        import noisereduce as nr

        print("🔧 Aplicando mejoras a las vocales...")

        # Cargar audio
        audio, sr = sf.read(ruta_vocales)

        # Convertir a mono si es estéreo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
            print("   🔊 Convertido a mono")

        audio_limpio = audio.copy()

        # Reducción de ruido
        if reducir_ruido:
            print("    Reduciendo ruido...")
            audio_limpio = nr.reduce_noise(y=audio_limpio, sr=sr, stationary=True, prop_decrease=0.7)

        # Reducir reverb
        if eliminar_reverb:
            print("    Reduciendo reverb...")
            audio_limpio = self._reducir_reverb(audio_limpio, sr)

        # Mejorar claridad
        if mejorar_claridad:
            print("    Mejorando claridad vocal...")
            audio_limpio = self._ecualizar_vocales(audio_limpio, sr)

        # Guardar temporalmente para eliminar silencios
        if eliminar_silencios:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
            sf.write(temp_path, audio_limpio, sr)

            # Eliminar silencios
            ruta_temp_sin_silencios = temp_path.replace('.wav', '_nosilence.wav')
            self.eliminar_silencios(temp_path, ruta_temp_sin_silencios, umbral_db=umbral_silencios)

            # Cargar audio sin silencios
            audio_limpio, sr = sf.read(ruta_temp_sin_silencios)

            # Limpiar archivos temporales
            os.unlink(temp_path)
            os.unlink(ruta_temp_sin_silencios)

        # Normalizar
        audio_limpio = self._normalizar_audio(audio_limpio)

        # Guardar vocales mejoradas
        sf.write(ruta_salida, audio_limpio, sr)
        print("Vocales mejoradas guardadas")

        return ruta_salida

    def _reducir_reverb(self, audio, sr, fuerza=0.6):
        """Reducir reverb"""
        nyquist = sr / 2
        b, a = butter(4, 100/nyquist, btype='high')
        señal_seca = filtfilt(b, a, audio)
        return (1 - fuerza) * audio + fuerza * señal_seca

    def _ecualizar_vocales(self, audio, sr):
        """Mejorar claridad vocal con EQ"""
        nyquist = sr / 2

        # (2-4 kHz)
        b, a = iirfilter(4, [2000/nyquist, 4000/nyquist], btype='bandpass')
        presencia = filtfilt(b, a, audio)
        audio = audio + 0.3 * presencia

        return audio

    def _normalizar_audio(self, audio):
        """Normaliza el audio """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.9
        return audio

# @markdown # **4. Inicia el procesamiento**

# @markdown ### **Haz clic en el botón para iniciar el procesamiento:**
iniciar_procesamiento = True  # @param {type:"boolean"}

if iniciar_procesamiento:
    print("\n INICIANDO PROCESAMIENTO...")
    print("="*60)

    # Configurar directorios
    directorio_salida = "/content/resultados"
    os.makedirs(directorio_salida, exist_ok=True)

    # Inicializar separador
    separador = SeparadorVocalesColab()

    try:
        # Paso 1: Separar vocales
        ruta_vocales, ruta_instrumental = separador.separar_vocales_demucs(archivo_entrada, directorio_salida)

        # Paso 2: Mejorar vocales
        ruta_vocales_mejoradas = os.path.join(directorio_salida, f"{nombre_base}_vocales_mejoradas.wav")
        separador.mejorar_vocales(
            ruta_vocales,
            ruta_vocales_mejoradas,
            eliminar_reverb=eliminar_reverb,
            reducir_ruido=reducir_ruido,
            mejorar_claridad=mejorar_claridad,
            eliminar_silencios=eliminar_silencios,
            umbral_silencios=umbral_silencios
        )

        # También eliminar silencios del instrumental si se solicita
        if eliminar_silencios:
            print("\n Aplicando eliminación de silencios al instrumental...")
            ruta_instrumental_sin_silencios = os.path.join(directorio_salida, f"{nombre_base}_instrumental_sin_silencios.wav")
            separador.eliminar_silencios(ruta_instrumental, ruta_instrumental_sin_silencios, umbral_db=umbral_silencios)
            ruta_instrumental = ruta_instrumental_sin_silencios

        # Convertir a MP3 si se solicita
        if formato_salida == "MP3":
            print("\n Convirtiendo a MP3...")
            ruta_mp3_vocales = os.path.join(directorio_salida, f"{nombre_base}_vocales_mejoradas.mp3")
            ruta_mp3_instrumental = os.path.join(directorio_salida, f"{nombre_base}_instrumental.mp3")

            !ffmpeg -i "{ruta_vocales_mejoradas}" -codec:a libmp3lame -qscale:a 2 "{ruta_mp3_vocales}" -y
            !ffmpeg -i "{ruta_instrumental}" -codec:a libmp3lame -qscale:a 2 "{ruta_mp3_instrumental}" -y

            ruta_vocales_mejoradas = ruta_mp3_vocales
            ruta_instrumental = ruta_mp3_instrumental

        print("\n" + "="*60)
        print(" ¡PROCESAMIENTO COMPLETADO!")
        print("="*60)

        # Mostrar resultados
        print("\n VOCALES SEPARADAS (Crudas):")
        ipd.display(ipd.Audio(ruta_vocales))

        print("\n VOCALES MEJORADAS (Sin silencios):")
        ipd.display(ipd.Audio(ruta_vocales_mejoradas))

        print("\n VERSIÓN INSTRUMENTAL:")
        ipd.display(ipd.Audio(ruta_instrumental))

        # Descargas
        print("\n DESCARGAS DISPONIBLES:")
        from google.colab import files

        files.download(ruta_vocales)
        print("Vocales descargadas")

        files.download(ruta_vocales_mejoradas)
        print("Vocales mejoradas descargadas")

        files.download(ruta_instrumental)
        print(" Instrumental descargado")

        print(f"\n Archivos guardados en: {directorio_salida}")

    except Exception as e:
        print(f"Error durante el procesamiento: {e}")
        import traceback
        traceback.print_exc()

else:
    print("Procesamiento en pausa. Cambia 'iniciar_procesamiento' a True para comenzar.")

# @markdown ---
# @markdown ### **Configuración de Eliminación de Silencios:**
# @markdown - **Umbral más bajo** (ej: -50 dB): Elimina solo silencios muy profundos
# @markdown - **Umbral más alto** (ej: -30 dB): Elimina más sonidos bajos
# @markdown - **Recomendado:** -40 dB para un balance óptimo

print("\n Para procesar otro archivo, ejecuta la celda nuevamente")
print(" Ajusta el 'umbral_silencios' para controlar qué tan agresiva es la eliminación")