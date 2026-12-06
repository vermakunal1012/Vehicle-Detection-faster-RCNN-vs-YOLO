import matplotlib.pyplot as plt

def compare_models(yolo_count, faster_count,
                   yolo_time, faster_time):

    models = ["YOLO", "Faster R-CNN"]

    vehicle_counts = [yolo_count, faster_count]
    detection_times = [yolo_time, faster_time]

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.bar(models, vehicle_counts)
    plt.title("Vehicle Detection Comparison")
    plt.ylabel("Vehicles Detected")

    plt.subplot(1, 2, 2)
    plt.bar(models, detection_times)
    plt.title("Processing Time Comparison")
    plt.ylabel("Time (Seconds)")

    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.show()
