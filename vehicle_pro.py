import cv2
import numpy as np
from ultralytics import YOLO
from scipy.spatial import distance

# ==============================
# CONFIG
# ==============================
VIDEO_PATH = "C:/Users/phihh/Downloads/vehicle_counter/traffic.mp4"
LINE_Y = 250


CONF = 0.25
DIST_THRESHOLD = 100
MAX_AGE = 20
BUFFER = 35

CLASS_NAMES = {
    2: "car",
    3: "motorbike",
    5: "bus"
}

# ==============================
# COLOR THEO ID
# ==============================
def get_color(id):
    np.random.seed(id)
    return tuple(int(x) for x in np.random.randint(0, 255, 3))

# ==============================
# INIT
# ==============================
model = YOLO("yolov8n.pt")  #  nhẹ + đủ dùng
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Không mở được video")
    exit()

next_id = 0
tracks = {}

counts = {
    "car": 0,
    "motorbike": 0,
    "bus": 0
}

cv2.namedWindow("Vehicle System", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Vehicle System", 900, 650)

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 size vừa đủ (không lag + vẫn nhận tốt)
    frame = cv2.resize(frame, (640, 480))

    # 🔥 detect mỗi frame (không miss xe)
    results = model(frame, conf=CONF)[0]
    detections = []

    # ==========================
    # DETECT
    # ==========================
    if results.boxes is not None:
        for box, cls in zip(results.boxes.xyxy.cpu().numpy(),
                            results.boxes.cls.cpu().numpy()):

            cls = int(cls)

            # bỏ class không cần
            if cls not in [2, 3, 5]:
                continue

            x1, y1, x2, y2 = map(int, box)

            # fix bus (dựa vào hình dạng)
            w = x2 - x1
            h = y2 - y1
            ratio = w / (h + 1)

            if cls == 2 and ratio > 2.5:
                cls = 5  # bus

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detections.append((cx, cy, x1, y1, x2, y2, cls))

    updated_tracks = {}

    # ==========================
    # TRACKING + ĐẾM
    # ==========================
    for (cx, cy, x1, y1, x2, y2, cls) in detections:
        matched_id = None

        for tid, data in tracks.items():
            px, py = data["pos"]

            if distance.euclidean((cx, cy), (px, py)) < DIST_THRESHOLD:
                matched_id = tid
                break

        if matched_id is None:
            matched_id = next_id
            next_id += 1

            tracks[matched_id] = {
                "pos": (cx, cy),
                "box": (x1, y1, x2, y2),
                "prev_y": cy,
                "counted": False,
                "class": cls,
                "age": 0
            }

        track = tracks[matched_id]
        track["pos"] = (cx, cy)
        track["box"] = (x1, y1, x2, y2)
        track["age"] = 0

        # 🔥 đếm xe
        if not track["counted"]:
            if abs(cy - LINE_Y) < BUFFER:
                track["counted"] = True
                label = CLASS_NAMES[track["class"]]
                counts[label] += 1

        track["prev_y"] = cy
        updated_tracks[matched_id] = track

    # ==========================
    # GIỮ TRACK (không nhấp nháy)
    # ==========================
    for tid, data in tracks.items():
        if tid not in updated_tracks:
            data["age"] += 1
            if data["age"] < MAX_AGE:
                updated_tracks[tid] = data

    tracks = updated_tracks

    # ==========================
    # VẼ (ổn định)
    # ==========================
    for tid, data in tracks.items():
        x1, y1, x2, y2 = data["box"]
        cx, cy = data["pos"]
        label = CLASS_NAMES[data["class"]]

        color = get_color(tid)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(frame, f"{label} ID:{tid}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

    # ==========================
    # UI
    # ==========================
    total = sum(counts.values())

    cv2.line(frame, (0, LINE_Y), (frame.shape[1], LINE_Y), (0,0,255), 2)

    y = 40
    for k, v in counts.items():
        cv2.putText(frame, f"{k}: {v}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        y += 30

    cv2.putText(frame, f"TOTAL: {total}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

    frame = cv2.resize(frame, (900, 650))
    cv2.imshow("Vehicle System", frame)

    if cv2.waitKey(1) == 27:
        break

# ==============================
# END
# ==============================
cap.release()
cv2.destroyAllWindows()

print("TOTAL:", total)