from ultralytics import YOLO

# Load the best model produced during training
model = YOLO(
    r"C:\Users\Admin\Desktop\ananth\runs\detect\runs\helmet_detection\weights\best.pt"
)

# Evaluate on the completely unseen test dataset
results = model.val(
    data="data.yaml",
    split="test"
)

print("\nFinal test evaluation complete!")