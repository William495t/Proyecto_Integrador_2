import cv2, dlib, time

# Detector de rostros HOG
detector = dlib.get_frontal_face_detector()

# Predictor de landmarks (68 puntos)
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# ---------------------------
# PARTE 1: Procesar video
# ---------------------------
cap = cv2.VideoCapture('video_rostros.mp4')  # tu video
prev = time.time(); frames = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)  # 0 = sin upsampling

    for r in rects:
        x, y, w, h = r.left(), r.top(), r.width(), r.height()
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Landmarks
        shape = predictor(gray, r)
        for i in range(68):
            lx, ly = shape.part(i).x, shape.part(i).y
            cv2.circle(frame, (lx, ly), 1, (0, 0, 255), -1)

    frames += 1
    if frames % 10 == 0:
        now = time.time()
        fps = 10 / (now - prev)
        prev = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Para notebooks (ejemplo Colab), codificamos en buffer
    _, buf = cv2.imencode('.jpg', frame)

cap.release()

# ---------------------------
# PARTE 2: Webcam en vivo
# ---------------------------
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for r in rects:
        x, y, w, h = r.left(), r.top(), r.width(), r.height()
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Landmarks
        shape = predictor(gray, r)
        for i in range(68):
            lx, ly = shape.part(i).x, shape.part(i).y
            cv2.circle(frame, (lx, ly), 1, (0, 0, 255), -1)

    cv2.imshow("dlib HOG + Landmarks", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC para salir
        break

cap.release()
cv2.destroyAllWindows()
