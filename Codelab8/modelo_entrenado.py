import joblib
import re

# --- Función de limpieza (igual que en el entrenamiento) ---
def limpiar(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-záéíóúñü0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# --- Cargar vectorizador y modelo ---
vec = joblib.load("tfidf.joblib")     # TF-IDF entrenado
model = joblib.load("modelo.joblib")  # Clasificador entrenado

# joblib.dump(objeto, "archivo.joblib") → guarda.
# joblib.load("archivo.joblib") → carga.

# --- Textos nuevos ---
textos_nuevos = [
    "El producto llegó rápido y en perfecto estado",
    "Demoraron y además vino roto",
    "EL MEJOR PRODUCTO de MI jodida VIDA",
    "NO RECOMIENDO AL NEGRO DE CRISTIAN, PESIMO SERVICIO"
]

# --- Limpiar y transformar ---
tx = [limpiar(t) for t in textos_nuevos]
# tx texto limpio
Xn = vec.transform(tx)
# Xn matriz numerica

# --- Predecir ---
predicciones = model.predict(Xn)
etiquetas = ["positivo" if i == 1 else "negativo" for i in predicciones]
# 1==positivo, 0==negativo

# --- Mostrar resultados ---
for t, e in zip(textos_nuevos, etiquetas):
    print(f"- {t} -> {e}")
# zip junta cada frase con su etiqueta.

# Imprime la frase y su clasificación.

# Ejemplo de salida:


'''
TF = Term Frequency (frecuencia del término)

Cuántas veces aparece una palabra en el documento.

Normaliza por la longitud del texto.

IDF = Inverse Document Frequency (frecuencia inversa del documento)

Mide qué tan rara es una palabra en todo el corpus.

Palabras muy comunes (ej. “el”, “de”, “la”) reciben un peso más bajo.

Palabras poco comunes (ej. “excelente”, “horrible”) reciben un peso más alto.

TF-IDF = TF × IDF

Si una palabra aparece mucho en un texto pero poco en otros, su valor será alto.

Si es muy común en todos los textos, su valor será bajo.
'''