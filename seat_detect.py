from ultralytics import YOLO
import cv2

print("Starting seat detection...")

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(
    source="test4.jpg",
    save=True,
    show=False,
    exist_ok=True
)

print("Detection completed ✅")

output_path = "runs/detect/predict/test4.jpg"

image = cv2.imread(output_path)

cv2.imshow("Detected Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()