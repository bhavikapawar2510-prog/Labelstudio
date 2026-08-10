from ultralytics import YOLO


def main():
    # Load pretrained YOLO11n model
    model = YOLO("yolo11n.pt")

    # Train on ONLY the 23 training images
    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        patience=50,
        cache=True,
        val=True,
        name="helmet_detection_23_imgsz640"
    )


if __name__ == "__main__":
    main()