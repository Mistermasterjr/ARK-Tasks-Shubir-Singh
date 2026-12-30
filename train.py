from ultralytics import YOLO

def main():
    
    model = YOLO("yolo11n.pt")

    
    model.train(
        data="Dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="smart_meter_baseline"
    )

    
    best_model = YOLO("runs/detect/smart_meter_baseline/weights/best.pt")
    best_model.export(format="tflite", int8=True, data="Dataset/data.yaml")

if __name__ == "__main__":
    main()
