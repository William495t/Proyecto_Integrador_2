import numpy as np  
from tensorflow.keras.models import Sequential  
from tensorflow.keras.layers import Dense, Input

# ------------------------------  
# 1. Datos de entrenamiento (XOR)  
# ------------------------------  
# Entradas (todas las combinaciones posibles)  
X = np.array([  
    [0, 0],  
    [0, 1],  
    [1, 0],  
    [1, 1]  
])  
  
# Salidas esperadas (tabla XOR)  
y = np.array([  
    [0],  
    [1],  
    [1],  
    [0]  
])

# ------------------------------  
# 2. Definir el modelo  
# ------------------------------  
model = Sequential([              # Sequential: diseñada para construir las capas de redes y me devuelve la matriz
    Input(shape=(2,)),            # 2 entradas (x1, x2)  
    Dense(4, activation="relu"),  # capa oculta con 4 neuronas ReLU = Unidad Lineal Rectificada
    Dense(1, activation="sigmoid") # salida con activación Sigmoid  
])

# ------------------------------  
# 3. Compilar el modelo  
# ------------------------------  
model.compile(  
    optimizer="adam",  
    loss="binary_crossentropy",  
    metrics=["accuracy"]  
)
# optimizer: cómo aprende la red (Adam ajusta los pesos inteligentemente).
# loss: qué tan mal lo está haciendo en cada predicción (Binary Crossentropy mide error binario).  
# metrics: cómo medimos el rendimiento (Accuracy muestra el % de aciertos).

# ------------------------------  
# 4. Entrenar el modelo  
# ------------------------------  

history = model.fit(
    X, y,
    epochs=5000,
    verbose=0
)
# - Entrena el modelo con los datos X (entradas) y y (salidas):
# - epochs=500: número de iteraciones sobre todo el dataset
# - verbose=0: no mostrar salida del progreso (1 para ver entrenamiento)



# ------------------------------  
# 5. Evaluar y predecir  
# ------------------------------  
print("\nEvaluación final:")  
loss, acc = model.evaluate(X, y, verbose=0)  
print(f"Loss: {loss:.3f}, Accuracy: {acc:.3f}")  
  
print("\nPredicciones XOR:")  
for a, b in X:  
    pred = model.predict(np.array([[a, b]]), verbose=0)  
    print(f"{a} XOR {b} = {round(pred.item(), 3)}")

#loss: indica cuánto se equivoca el modelo (pérdida). Valores pequeños son mejores.
#acc (accuracy): porcentaje de predicciones correctas. Valores cercanos a 1.0 (o 100%) indican muy buena precisión.
#model.evaluate: calcula ambos sobre todo el dataset.
#model.predict: da la salida estimada para cada entrada nueva.
#model.evaluate → evalúa pérdida y métricas en datos dados.
#model.predict → obtiene predicciones para nuevas entradas.
#np.array([[a,b]]) → da el formato correcto para la red (2D).
#.item() → convierte el array de 1 elemento en un número normal.
#round(...,3) → redondea la salida para mostrarla más clara.

'''
---TensorFlow es el motor de cálculo.
Keras facilita la construcción de modelos de deep learning.
La red 2 → 4 → 1 logra aprender la función XOR, mostrando cómo una red neuronal puede resolver problemas no lineales.
A partir de aquí, se pueden usar las mismas bases para resolver problemas reales de clasificación, regresión y predicción de series de tiempo.
'''