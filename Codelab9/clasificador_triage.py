import re, random, numpy as np, pandas as pd
random.seed(42); np.random.seed(42)

ventas = [ 
    "Quiero saber el precio del plan premium",
    "¿Tienen descuentos por volumen para empresas?",
    "¿Cómo puedo pagar? ¿Tarjeta o transferencia?",
    "Estoy interesado en comprar 10 unidades",
    "¿Cuánto cuesta el plan anual y cómo se factura?"
]   
soporte = [
    "No puedo iniciar sesión, sale error 403",
    "La app se cierra al abrir el carrito",
    "La impresora no conecta por wifi, ya reinicié",
    "Se perdió mi pedido en la app, ayuda",
    "No me llega el código de verificación"
]
queja = [
    "El pedido llegó incompleto y nadie responde",
    "Muy mala atención, llegó tarde y mal empacado",
    "Estoy inconforme, el producto vino dañado",
    "Demasiada demora, pésimo servicio",
    "Me trataron mal por WhatsApp, muy groseros"
]

def variar(s):
    extras = ["", "!", "!!", " por favor", " urgente", " de verdad", " gracias"]
    return s + random.choice(extras)

data = []
for _ in range(20):
    data += [(variar(x), "ventas") for x in ventas]
    data += [(variar(x), "soporte") for x in soporte]
    data += [(variar(x), "queja")   for x in queja]

df = pd.DataFrame(data, columns=["texto","etiqueta"]).sample(frac=1, random_state=42).reset_index(drop=True)
print("Muestras:", len(df), df["etiqueta"].value_counts().to_dict())

# Convierte la lista data en un DataFrame con dos columnas:
#
# texto → la frase generada.
#
# etiqueta → “ventas”, “soporte” o “queja”.
#
#.sample(frac=1) mezcla (baraja) las filas al azar.
#
# random_state=42 garantiza reproducibilidad.
#
# .reset_index(drop=True) reinicia los índices del DataFrame.
#####Ver DataFrame ######
# Muestra las primeras 10 filas
print(df.head(10))

# O ver todo en formato tabla en Jupyter / VSCode
df.head(10)
#############################
########### LIMPIADOR ###########

def limpiar(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-záéíóúñü0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

df["texto_clean"] = df["texto"].apply(limpiar)

########## DIVIDIR DATOS/SPLIT ESTRATIFICADO ########## 
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df["texto_clean"], df["etiqueta"], test_size=0.2, random_state=42, stratify=df["etiqueta"]
)
# Train: el modelo aprende.
# Test: datos "nuevos" para medir desempeño real.

########## PIPELINE: TF‑IDF + LinearSVC ##########
from sklearn.pipeline import make_pipeline            # Para encadenar pasos (vectorizador + modelo)
from sklearn.feature_extraction.text import TfidfVectorizer  # Convierte texto en vectores TF-IDF
from sklearn.svm import LinearSVC                    # Clasificador SVM lineal rápido

# Crear un pipeline: primero TF-IDF, luego SVM
pipe = make_pipeline(
    TfidfVectorizer(
        max_features=30000,      # Limita vocabulario a 30 000 términos más frecuentes
        ngram_range=(1,2),       # Usa unigramas (1 palabra) y bigramas (2 palabras)
        min_df=2                 # Ignora términos que aparezcan en menos de 2 documentos
    ),
    LinearSVC(
        class_weight="balanced", # Ajusta pesos automáticamente según frecuencia de clases
        random_state=42          # Semilla para reproducibilidad
    )
)

'''
Parámetros clave del vectorizador:

ngram_range=(1,2): unigrams y bigrams.
min_df=2: ignora términos raros.
max_features=30000: tope de vocabulario.

Por qué Pipeline: garantiza el mismo procesamiento en train/test, evita fugas y facilita guardado/carga.
'''

################ ENTRENAR Y EVALUAR MODELO ################
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd

pipe.fit(X_train, y_train)                   # Entrena pipeline (TF-IDF + modelo) con datos de entrenamiento
pred = pipe.predict(X_test)                  # Predice etiquetas en datos de prueba

acc = accuracy_score(y_test, pred)           # Calcula porcentaje de aciertos
print(f"\nAccuracy test: {acc:.3f}\n")       # Imprime Accuracy

# Imprime métricas detalladas por clase: precision, recall, f1-score
print("Reporte por clase:\n", classification_report(y_test, pred, digits=3))

# Calcula matriz de confusión (filas = clases reales, columnas = predichas)
cm = confusion_matrix(y_test, pred, labels=["ventas","soporte","queja"])

# La convierte en DataFrame con nombres claros y la imprime
print("\nMatriz de confusión (filas=real, cols=pred):\n", pd.DataFrame(cm,
      index=["real_ventas","real_soporte","real_queja"],
      columns=["pred_ventas","pred_soporte","pred_queja"]))

################ VALIDACIÓN CRUZADA (F1 macro) ################

from sklearn.model_selection import cross_val_score

scores = cross_val_score(pipe, df["texto_clean"], df["etiqueta"], cv=5, scoring="f1_macro")
print(f"\nCV 5-fold F1_macro: media={scores.mean():.3f} ±{scores.std():.3f}")

############ ENRUTAMIENTO DE MENSAJES NUEVOS ############

def enrutar_mensajes(textos):
    # Limpia cada texto nuevo con la misma función usada en entrenamiento
    tx = [limpiar(t) for t in textos]
    
    # Predice la etiqueta de cada mensaje usando el pipeline entrenado (TF-IDF + SVM)
    etiquetas = pipe.predict(tx)
    
    # Diccionario que mapea cada etiqueta a un departamento interno
    area = {
        "ventas": "Equipo Ventas",
        "soporte": "Mesa Soporte",
        "queja": "Atención al Cliente"
    }
    
    # Obtiene la ruta (departamento) correspondiente a cada etiqueta
    rutas = [area[e] for e in etiquetas]
    
    # Devuelve lista de tuplas con (texto original, etiqueta predicha, ruta asignada)
    return list(zip(textos, etiquetas, rutas))


# Mensajes nuevos a clasificar y enrutar
nuevos = [
    "Se dañó el botón de encendido, necesito ayuda urgentemente",
    "¿Hacen descuento si compro 15 licencias?",
    "Estoy muy molesto: llegó tarde y la caja rota, pésimo servicio"
]

print("\nEnrutamiento de mensajes nuevos:")
# Recorre los resultados de enrutar_mensajes y muestra texto, clase y ruta
for texto, etiqueta, ruta in enrutar_mensajes(nuevos):
    print(f"- '{texto}' -> clase: {etiqueta} | ruta: {ruta}")

############ GUARDAR Y CARGAR PIPELINE ############

import joblib

joblib.dump(pipe, "pipeline_triage.joblib")
print("\nPipeline guardado en pipeline_triage.joblib")

loaded = joblib.load("pipeline_triage.joblib")
print("Test carga:", loaded.predict(["No puedo entrar a mi cuenta, sale error 500"])[0])