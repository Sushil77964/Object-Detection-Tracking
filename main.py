import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

print("Press Q or ESC to exit")

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Failed to read frame.")
        break

    # Detection + Tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.70,
        verbose=False
    )
    # Print tracking IDs
    boxes = results[0].boxes

    if boxes.id is not None:
        ids = boxes.id.int().cpu().tolist()
   

    # Draw results
    annotated_frame = results[0].plot()
    cv2.namedWindow("YOLOv8 Detection + Tracking", cv2.WINDOW_NORMAL)
    cv2.imshow("YOLOv8 Detection + Tracking", annotated_frame)

    key = cv2.waitKey(30)

    if key == ord("q") or key == ord("Q") or key == 27:
        print("Closing...")
        break

cap.release()
cv2.destroyAllWindows()