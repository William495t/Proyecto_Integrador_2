import cv2                     # Librería OpenCV para capturar vídeo y mostrar imágenes
from ultralytics import YOLO    # Clase YOLO de Ultralytics para cargar y usar modelos YOLOv8

# Cargar el modelo YOLOv8 "nano" (rápido y liviano, ideal para webcam)
model = YOLO("yolov8n.pt")

# Abrir la cámara (0 = cámara web por defecto)
cap = cv2.VideoCapture(0)

while True:  # Bucle infinito para leer cada frame de la cámara
    ret, frame = cap.read()      # Leer un frame de la cámara
    if not ret:                  # Si no se pudo leer, salir del bucle
        break

    # Pasar el frame al modelo para obtener detecciones
    results = model(frame)

    # Dibujar cajas, etiquetas y confidencias sobre la imagen original
    annotated = results[0].plot()

    # Mostrar en ventana la imagen con las detecciones dibujadas
    cv2.imshow("Detección YOLOv8", annotated)

    # Si se presiona la tecla 'q', salir del bucle
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Liberar la cámara
cap.release()

# Cerrar todas las ventanas de OpenCV
cv2.destroyAllWindows()



#Revisar como esta el dataser para entendder por que muestra persona por ejemplo