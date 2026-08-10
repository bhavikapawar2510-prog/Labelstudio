import os
import shutil
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================
IMAGE_DIR = "image"
TRAIN_IMAGE_DIR = os.path.join("train", "images")
OUTPUT_DIR = "auto_annotate"
OUTPUT_IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
OUTPUT_LABELS_DIR = os.path.join(OUTPUT_DIR, "labels")
OUTPUT_VISUALS_DIR = os.path.join(OUTPUT_DIR, "visuals")

# Find the best model path
MODEL_PATHS = [
    r"runs\detect\helmet_detection_23_imgsz640\weights\best.pt",
    r"runs\detect\runs\helmet_detection\weights\best.pt",
    r"runs\detect\helmet_detection_23\weights\best.pt"
]

# ============================================================
# MAIN INITIALIZATION
# ============================================================
def main():
    # Find active model weights
    model_path = None
    for path in MODEL_PATHS:
        if os.path.exists(path):
            model_path = path
            break

    if not model_path:
        raise FileNotFoundError("Could not find any trained model weights under runs/detect/...")

    print("=" * 60)
    print(f"Loading YOLO model from: {model_path}")
    print("=" * 60)
    model = YOLO(model_path)

    # Create output directories
    os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)
    os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_VISUALS_DIR, exist_ok=True)

    # Get training images to exclude (already seen during training)
    train_images = set()
    if os.path.exists(TRAIN_IMAGE_DIR):
        train_images = {
            f for f in os.listdir(TRAIN_IMAGE_DIR)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        }
    print(f"Excluded {len(train_images)} training images to prevent data leakage.")

    # Get all source images in 'image' folder
    all_images = [
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    print(f"Found {len(all_images)} total images in source folder.")

    # Filter out training images to get raw unseen images
    raw_images = [f for f in all_images if f not in train_images]
    print(f"Found {len(raw_images)} raw (unseen) images available.")

    # Select exactly 60 images
    selected_images = raw_images[:60]
    print(f"Selected exactly {len(selected_images)} images for auto-annotation.")
    print("-" * 60)

    # Annotate images
    annotated_count = 0
    for idx, filename in enumerate(selected_images):
        src_img_path = os.path.join(IMAGE_DIR, filename)
        dest_img_path = os.path.join(OUTPUT_IMAGES_DIR, filename)
        
        # 1. Copy raw image to auto_annotate/images/
        shutil.copy2(src_img_path, dest_img_path)
        
        # 2. Run prediction
        results = model.predict(source=src_img_path, conf=0.15, imgsz=1280, verbose=False)
        
        if len(results) > 0:
            result = results[0]
            
            # 3. Save labels to auto_annotate/labels/ in YOLO format
            label_filename = os.path.splitext(filename)[0] + ".txt"
            label_path = os.path.join(OUTPUT_LABELS_DIR, label_filename)
            
            with open(label_path, "w") as f:
                if result.boxes is not None:
                    lines = []
                    for box in result.boxes:
                        cls_id = int(box.cls[0].item())
                        x, y, w, h = box.xywhn[0].cpu().tolist()
                        lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                    f.write("\n".join(lines))
            
            # 4. Save visualization to auto_annotate/visuals/
            visual_path = os.path.join(OUTPUT_VISUALS_DIR, filename)
            result.save(filename=visual_path)
            
            annotated_count += 1
            if (idx + 1) % 10 == 0 or (idx + 1) == len(selected_images):
                print(f"Progress: {idx + 1}/{len(selected_images)} images processed.")

    print("=" * 60)
    print(f"Auto-annotation completed! Successfully processed {annotated_count} images.")
    print(f"  - Images directory: {OUTPUT_IMAGES_DIR}")
    print(f"  - Labels directory: {OUTPUT_LABELS_DIR}")
    print(f"  - Visual overlays directory: {OUTPUT_VISUALS_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
