
import cv2
import base64
import requests
from ultralytics import YOLO

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3-vl:2b"

yolo = YOLO("yolov8n.pt")

def encode_frame(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    return base64.b64encode(buffer).decode("utf-8")

def analyze_crowd(frame, people_count):
    img_b64 = encode_frame(frame)
    payload = {
        "model": MODEL_NAME,
        "prompt": f"Describe the crowd and any safety risks. People count: {people_count}",
        "images": [img_b64],
        "stream": False
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=60)
    return r.json()["response"]

cap = cv2.VideoCapture(0)
cv2.namedWindow("Crowd Monitor",cv2.WINDOW_NORMAL)
cv2.resizeWindow("Crowd Monitor", 800, 600)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, classes=[0])
    boxes = results[0].boxes
    people_count = len(boxes) if boxes is not None else 0

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    text = analyze_crowd(frame, people_count) if people_count > 0 else "No people detected"

    cv2.putText(frame, f"People: {people_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Crowd Monitor",frame)
    print(text)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
