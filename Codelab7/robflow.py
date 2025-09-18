import os
from roboflow import Roboflow
from dotenv import load_dotenv
load_dotenv()

# Leer la clave
api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key)
project = rf.workspace("uvalle9t").project("people-detection-o4rdr-frtwz")
dataset = project.version(1).download("yolov8")  # revisa la versión disponible