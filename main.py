from model_comparison import compare_models
import cv2
import time
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

# Vehicle classes in COCO dataset
VEHICLE_CLASSES = [2, 3, 5, 7]

# Load pretrained models
print("Loading YOLO model...")
yolo = YOLO("yolov8n.pt")

print("Loading Faster R-CNN model...")
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
faster_rcnn = fasterrcnn_resnet50_fpn(weights=weights)
faster_rcnn.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
faster_rcnn.to(device)


def detect_yolo(image):
    start = time.time()

    results = yolo(image, verbose=False)
    output = image.copy()
    count = 0

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])

            if cls in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = result.names[cls]

                cv2.rectangle(output, (x1, y1),
                              (x2, y2), (0, 255, 0), 2)
                cv2.putText(output, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                count += 1

    return output, count, time.time() - start


def detect_faster_rcnn(image):
    start = time.time()

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    tensor = tensor.to(device)

    with torch.no_grad():
        prediction = faster_rcnn([tensor])[0]

    output = image.copy()
    count = 0

    for box, label, score in zip(
        prediction["boxes"],
        prediction["labels"],
        prediction["scores"]
    ):
        cls = int(label)

        if cls in VEHICLE_CLASSES and score > 0.5:
            x1, y1, x2, y2 = map(int, box.cpu().tolist())

            cv2.rectangle(output, (x1, y1),
                          (x2, y2), (255, 0, 0), 2)

            name = weights.meta["categories"][cls]
            cv2.putText(output, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 0, 0), 2)
            count += 1

    return output, count, time.time() - start


def main():
    path = input("Enter image path: ").strip().strip('"')
    image = cv2.imread(path)

    if image is None:
        print("Error: Image not found!")
        return

    print("Running YOLO...")
    yolo_img, yolo_count, yolo_time = detect_yolo(image)

    print("Running Faster R-CNN...")
    faster_img, faster_count, faster_time = detect_faster_rcnn(image)

    print("\n----- RESULTS -----")
    print("YOLO Vehicles:", yolo_count)
    print("YOLO Time:", round(yolo_time, 3), "seconds")

    print("Faster R-CNN Vehicles:", faster_count)
    print("Faster R-CNN Time:", round(faster_time, 3), "seconds")

    cv2.imwrite("yolo_result.jpg", yolo_img)
    cv2.imwrite("faster_rcnn_result.jpg", faster_img)
    compare_models(
    yolo_count,
    faster_count,
    yolo_time,
    faster_time
)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(yolo_img, cv2.COLOR_BGR2RGB))
    plt.title("YOLO Detection")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(faster_img, cv2.COLOR_BGR2RGB))
    plt.title("Faster R-CNN Detection")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
