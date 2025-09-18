from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
results = model("bot.jpg")
results[0].show()