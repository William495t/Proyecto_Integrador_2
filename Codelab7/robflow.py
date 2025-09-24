import os
from roboflow import Roboflow
from dotenv import load_dotenv
load_dotenv()

# Leer la clave
api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key)
project = rf.workspace("uvalle9t").project("people-detection-o4rdr-frtwz")
dataset = project.version(1).download("yolov8")  # revisa la versión disponible

# En el Bash/cmd:yolo detect train data=COLOCAR RUTA DEL DATA.YAML/data.yaml model=yolov8n.pt epochs=50 imgsz=640
# yolo detect train data=People-Detection-1/data.yaml model=yolov8n.pt epochs=5 imgsz=416                     batch=8 workers=2



'''
Crear proyecto propio y usar workflow
Si quieres anotar o modificar el dataset:

En el dashboard: Create Project → Object Detection (Bounding Box).
Te pedirá un workflow. Asegúrate de tener los nodos mínimos:
Upload (subir imágenes o importar desde un enlace).
Annotate (etiquetar con cajas y clases).
Generate Dataset (split + augmentations).
Export (YOLOv8).
Upload: arrastra imágenes o importa por URL.
Annotate: dibuja cajas y asigna clases.
Generate Dataset:
Split recomendado: 80% train / 20% val.
Activa Augmentations (flip horizontal, brillo/contraste, rotaciones leves).
Clic en Generate → se crea Version 1 del dataset.
Export: elige YOLOv8 PyTorch y copia el snippet que te da Roboflow (usa tu api_key y los slugs de tu workspace/proyecto).
Puedes Fork desde Universe a tu workspace y luego seguir estos pasos para generar tu propia versión con augmentations.
'''