from ultralytics import YOLO

# Load our trained model
model = YOLO(
    r"C:\Users\Admin\Desktop\ananth\runs\detect\runs\helmet_detection\weights\best.pt"
)

# Run prediction on a NEW, unlabelled image
results = model.predict(
    source=r"C:\Users\Admin\Desktop\ananth\image\doomdooma_warehouse9950.jpg",
    conf=0.25,
    save=True,
    save_txt=True
)

print("Prediction complete!")
print("Predicted labels and image have been saved.")