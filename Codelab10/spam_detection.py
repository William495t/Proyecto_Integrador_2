import re, random, numpy as np, pandas as pd
# Fijar semillas para reproducibilidad
random.seed(42); np.random.seed(42)

# --- Frases base para cada clase ---
spam = [
    "Gana dinero fácil en 24 horas, haz clic aquí",
    "Has sido seleccionado para un premio, comparte tus datos",
    "Tu cuenta será cerrada, verifica en este enlace",
    "Crypto inversión garantizada 10% diario",
    "Último aviso: paga ahora para evitar bloqueo de cuenta",
    "Te transfiero 1000 USD si completas este formulario",
    "Promoción exclusiva solo hoy, ingresa tu tarjeta",
    "Recarga gratis, solo confirma tu contraseña",
    "WhatsApp Premium sin costo, descarga aquí",
    "Factura vencida, ingresa a este link para pagar"
]

legit = [
    "Hola, necesito soporte para iniciar sesión",
    "¿Cuánto cuesta el plan anual y medios de pago?",
    "El pedido llegó tarde, ¿pueden ayudarme?",
    "Estoy interesado en una demo del producto",
    "¿Tienen descuento por volumen para empresas?",
    "Se cierra la app al abrir el carrito, por favor apoyo",
    "El envío llegó bien, gracias por la atención",
    "Deseo actualizar mi método de pago",
    "¿Cuál es el tiempo de entrega estimado?",
    "Quiero cambiar la contraseña de mi cuenta"
]

# --- Función para variar los textos y simular mensajes reales ---
def variar(s):
    extras = ["", "!", "!!", " urgente", " por favor", " ahora", " hoy", " gratis"]
    return s + random.choice(extras)

# --- Generar dataset sintético ---
data = []
for _ in range(25):  # repetir 25 veces para aumentar datos
    # Añade 25 versiones variadas de cada frase spam (etiqueta=1)
    data += [(variar(x), 1) for x in spam]
    # Añade 25 versiones variadas de cada frase legítima (etiqueta=0)
    data += [(variar(x), 0) for x in legit]

# Crear DataFrame con texto y etiqueta
df = pd.DataFrame({
    "texto": [t for t,_ in data],
    "etiqueta": [y for _,y in data]
}).sample(frac=1, random_state=42).reset_index(drop=True)  # mezclar filas al azar

# --- Imprimir resumen del dataset ---
print("Muestras:", len(df),
      " | Spam:", int(df['etiqueta'].sum()),          # suma de etiquetas=1 = spam
      " | Legítimos:", int((1-df['etiqueta']).sum()))  # el resto = legítimos

############### LIMPIAR TEXTO ###############
def limpiar(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-záéíóúñü0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

df["texto_clean"] = df["texto"].apply(limpiar)

############### SPLIT ESTRATIFICADO ###############
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df["texto_clean"], df["etiqueta"], test_size=0.2, random_state=42, stratify=df["etiqueta"]
)

################ Pipeline TF‑IDF + Regresión Logística ################

from sklearn.pipeline import make_pipeline                 # Permite encadenar transformaciones y un modelo en un solo objeto
from sklearn.feature_extraction.text import TfidfVectorizer # Convierte texto en vectores numéricos TF-IDF
from sklearn.linear_model import LogisticRegression         # Clasificador de regresión logística

# Crear un pipeline: primero TF-IDF, luego Regresión Logística
pipe = make_pipeline(
    TfidfVectorizer(
        max_features=30000,      # Limita el vocabulario a las 30 000 características más frecuentes
        ngram_range=(1,2),       # Usa unigramas (1 palabra) y bigramas (2 palabras consecutivas)
        min_df=2                 # Ignora términos que aparezcan en menos de 2 documentos
    ),
    LogisticRegression(
        max_iter=200,            # Aumenta el número de iteraciones para asegurar convergencia
        class_weight="balanced", # Ajusta pesos automáticamente si las clases están desbalanceadas
        n_jobs=-1,               # Usa todos los núcleos disponibles para acelerar el cálculo
        solver="liblinear"       # Solucionador robusto para datasets pequeños/medianos y datos dispersos
    )
)

############ Evaluación y ajuste de umbral ############
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_curve, average_precision_score
)
import pandas as pd
import matplotlib.pyplot as plt

# --- Entrenar y predecir ---
pipe.fit(X_train, y_train)                  # Ajusta el pipeline (TF-IDF + modelo) con datos de entrenamiento
pred = pipe.predict(X_test)                 # Predice etiquetas en el conjunto de prueba

# --- Métricas básicas con umbral 0.5 ---
acc = accuracy_score(y_test, pred)          # Calcula porcentaje de aciertos
print(f"\nAccuracy test (umbral 0.5): {acc:.3f}\n")
print("Reporte por clase:\n", classification_report(y_test, pred, digits=3))  # precision/recall/F1 por clase

# --- Matriz de confusión ---
cm = confusion_matrix(y_test, pred, labels=[0,1])  # Calcula matriz de confusión (0=legit, 1=spam)
print("\nMatriz de confusión:\n", pd.DataFrame(
    cm,
    index=["real_legit(0)","real_spam(1)"],       # Filas: clases reales
    columns=["pred_legit(0)","pred_spam(1)"]      # Columnas: clases predichas
))

# --- Probabilidades y curva Precisión–Recall ---
probs = pipe.predict_proba(X_test)[:, 1]   # Probabilidad estimada de la clase 1 (spam)
ap = average_precision_score(y_test, probs) # Área bajo la curva precisión–recall
precision, recall, thresholds = precision_recall_curve(y_test, probs) # Puntos para curva
print(f"\nAverage Precision (área precisión-recall): {ap:.3f}")

# --- Ajustar umbral de decisión ---
umbral = 0.7                                # Nuevo umbral (en vez de 0.5) para considerar spam
pred_u = (probs >= umbral).astype(int)       # Predicciones con umbral personalizado
print(f"\nAccuracy con umbral {umbral}: {accuracy_score(y_test, pred_u):.3f}")
print("Reporte con umbral ajustado:\n", classification_report(y_test, pred_u, digits=3))

# --- Dibujar curva Precisión–Recall ---
plt.figure()
plt.step(recall, precision, where="post")   # Traza curva precisión–recall
plt.xlabel("Recall (sensibilidad para spam)")    # Eje X: recall = sensibilidad
plt.ylabel("Precision (acierto cuando digo spam)") # Eje Y: precisión
plt.title("Curva Precisión–Recall (elige umbral)") # Título
plt.show()                                # Muestra el gráfico

############ Validación Cruzada ############
from sklearn.model_selection import cross_val_score

scores = cross_val_score(pipe, df["texto_clean"], df["etiqueta"], cv=5, scoring="f1_macro")
print(f"\nCV 5-fold F1_macro: media={scores.mean():.3f} ±{scores.std():.3f}")

########## Prediccion en nuevos mensajes y guardado del modelo ##########
import joblib

def clasificar_mensajes(textos, threshold=0.7):
    tx = [limpiar(t) for t in textos]
    prob = pipe.predict_proba(tx)[:, 1]
    yhat = (prob >= threshold).astype(int)
    etiqueta = ["spam/estafa" if i==1 else "legítimo" for i in yhat]
    return list(zip(textos, prob.round(3), etiqueta))

nuevos = [
    "Has sido seleccionado para un premio, comparte tus datos aquí",
    "Necesito recuperar acceso a mi cuenta, me pueden ayudar?",
    "Gana dinero rápido hoy, sin riesgo, solo ingresa tu tarjeta",
    "Hola, ¿cuál es el precio del plan anual y si aceptan tarjeta?"
]
print("\nMensajes nuevos (umbral 0.7):")
for t, p, e in clasificar_mensajes(nuevos, threshold=0.7):
    print(f"- '{t}' -> prob_spam={p} | clase={e}")

joblib.dump(pipe, "pipeline_spam.joblib")
print("\nPipeline guardado en pipeline_spam.joblib")

loaded = joblib.load("pipeline_spam.joblib")
print("Test carga:", loaded.predict(["Gana dinero fácil completando este formulario"])[0])