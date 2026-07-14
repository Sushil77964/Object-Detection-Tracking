import cv2

# Webcam open
cap = cv2.VideoCapture(0)

# Check webcam opened
if not cap.isOpened():
    print("Webcam not found!")
    exit()

while True:

    # Read frame
    ret, frame = cap.read()

    if not ret:
        break

    # Show frame
    cv2.imshow("Object Detection Project", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()