import sounddevice as sd
from scipy.io.wavfile import write
import speech_recognition as sr
import tempfile, os

SRTATE = 16000  # tasa de muestreo en Hz (16k recomendado para reconocimiento de voz)
DUR = 5         # duración de la grabación en segundos

print("Grabando audio...")
# grabar audio durante DUR segundos a la tasa de muestreo SRTATE
# devuelve un array de NumPy con los datos de audio
audio = sd.rec(int(DUR*SRTATE), samplerate=SRTATE, channels=1, dtype='int16')
sd.wait()  # espera hasta que termine la grabación
print("Listo, procesando...")

# crea un archivo temporal con extensión .wav para guardar la grabación
tmp_wav = tempfile.mktemp(suffix=".wav")
# guarda el audio en el archivo temporal
write(tmp_wav, SRTATE, audio)

# inicializa el reconocedor de voz
r = sr.Recognizer()
# abre el archivo de audio temporal
with sr.AudioFile(tmp_wav) as source:
    # lee todo el contenido del archivo de audio en memoria
    data = r.record(source)

try:
    # intenta reconocer el audio usando la API de Google en español (España)
    text = r.recognize_google(data, language="es-ES")
    print("Audio a texto: " + text)
except sr.UnknownValueError:
    # error si el motor no entiende lo que se dijo
    print("No se entendió el audio")
except sr.RequestError as e:
    # error si falla la conexión o el servicio de Google
    print("Error: ", e)
finally:
    # elimina el archivo temporal para no dejar basura en el sistema
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
