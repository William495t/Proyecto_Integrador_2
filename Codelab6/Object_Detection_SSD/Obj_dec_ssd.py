'''
1. Introducción
En este codelab aprenderás a:

Usar SSD300 (VGG16) y YOLO-lite en Python.
Comparar detecciones en imágenes reales.
Medir tiempo de inferencia y número de objetos detectados.
Calcular métricas como IoU y mAP en ejemplos simples.
Esto te permitirá elegir conscientemente qué modelo usar en tu proyecto.
'''

# Importar librerías necesarias
import torchvision                  # Para modelos pre-entrenados
from torchvision import transforms  # Para transformaciones de imágenes
from PIL import Image               # Para abrir imágenes
import torch                        # Para tensores e inferencia con PyTorch

# Cargar el modelo SSD300 con VGG16 preentrenado en COCO
model = torchvision.models.detection.ssd300_vgg16(pretrained=True)
model.eval()  # Poner el modelo en modo evaluación (inferencia)

# Definir transformaciones para la imagen
transform = transforms.Compose([
    transforms.Resize((300, 300)),  # Redimensionar a 300x300 (tamaño requerido por SSD300)
    transforms.ToTensor(),          # Convertir la imagen a tensor PyTorch (valores [0,1])
])

# Abrir la imagen PNG y convertirla a RGB (3 canales)
# Si la imagen tiene canal alfa (RGBA), lo eliminamos
img = Image.open("bot.png").convert("RGB")

# Aplicar transformaciones y añadir dimensión batch
x = transform(img).unsqueeze(0)  # unsqueeze(0) → pasa de [3,300,300] a [1,3,300,300]

# Desactivar cálculo de gradientes para acelerar la inferencia
with torch.no_grad():
    preds = model(x)  # Realizar detección de objetos

# Imprimir las predicciones (diccionario con boxes, labels y scores)
print(preds)


# boxes: coordenadas de cada objeto.
# labels: clase detectada.
# scores: confianza.