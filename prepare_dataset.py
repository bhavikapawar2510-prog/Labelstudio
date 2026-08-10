import os
import random
import shutil
import xml.etree.ElementTree as ET

# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_DIR = "image"
ANNOTATION_DIR = "annotate"

TRAIN_DIR = "train"
TEST_DIR = "test"

TRAIN_COUNT = 23
RANDOM_SEED = 42

# Classes we want to train
CLASSES = {
    "person": 0,
    "with_helmet": 1
}

# ============================================================
# CREATE DIRECTORIES
# ============================================================

for folder in [
    f"{TRAIN_DIR}/images",
    f"{TRAIN_DIR}/labels",
    f"{TEST_DIR}/images",
    f"{TEST_DIR}/labels"
]:
    os.makedirs(folder, exist_ok=True)

# ============================================================
# FIND IMAGE/XML PAIRS
# ============================================================

pairs = []

for xml_file in os.listdir(ANNOTATION_DIR):

    if not xml_file.lower().endswith(".xml"):
        continue

    xml_path = os.path.join(ANNOTATION_DIR, xml_file)

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.find("filename").text

        image_path = os.path.join(IMAGE_DIR, filename)

        if os.path.exists(image_path):
            pairs.append((image_path, xml_path, filename))

    except Exception as e:
        print(f"Error reading {xml_file}: {e}")

# ============================================================
# RANDOMIZE DATASET
# ============================================================

random.seed(RANDOM_SEED)
random.shuffle(pairs)

print(f"Total usable image/XML pairs: {len(pairs)}")

# ============================================================
# SPLIT
# ============================================================

train_pairs = pairs[:TRAIN_COUNT]
test_pairs = pairs[TRAIN_COUNT:]

print(f"Training : {len(train_pairs)}")
print(f"Testing  : {len(test_pairs)}")
print("Validation: 0")

# ============================================================
# FUNCTION TO CONVERT XML → YOLO
# ============================================================

def convert_xml_to_yolo(xml_path, label_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    width = int(root.find("size/width").text)
    height = int(root.find("size/height").text)

    labels = []

    for obj in root.findall("object"):

        class_name = obj.find("name").text

        # Ignore forklift
        if class_name not in CLASSES:
            continue

        box = obj.find("bndbox")

        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)

        # Convert to YOLO format
        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height

        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        class_id = CLASSES[class_name]

        labels.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

    with open(label_path, "w") as f:
        f.write("\n".join(labels))


# ============================================================
# COPY TRAINING DATA
# ============================================================

print("\nPreparing training data...")

for image_path, xml_path, filename in train_pairs:

    # Copy image
    shutil.copy2(
        image_path,
        os.path.join(TRAIN_DIR, "images", filename)
    )

    # Create YOLO label
    label_filename = os.path.splitext(filename)[0] + ".txt"

    label_path = os.path.join(
        TRAIN_DIR,
        "labels",
        label_filename
    )

    convert_xml_to_yolo(xml_path, label_path)

# ============================================================
# COPY TEST IMAGES
# ============================================================

print("Preparing test data...")

for image_path, xml_path, filename in test_pairs:

    # IMPORTANT:
    # Only copy the images.
    #
    # We DO NOT give YOLO the XML/labels for these images.
    # These images are going to be used for self-annotation.

    shutil.copy2(
        image_path,
        os.path.join(TEST_DIR, "images", filename)
    )

print("\n========================================")
print("DATASET PREPARATION COMPLETE")
print("========================================")
print(f"Total images : {len(pairs)}")
print(f"Training     : {len(train_pairs)}")
print(f"Self-test    : {len(test_pairs)}")
print("Validation   : 0")
print("========================================")