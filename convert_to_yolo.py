import os
import shutil
import xml.etree.ElementTree as ET

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = "."

SPLITS = {
    "train": 23,
    "test": 67
}

CLASSES = {
    "person": 0,
    "with_helmet": 1
}


# ============================================================
# FIND XML FOR IMAGE
# ============================================================

def find_xml(image_path):
    image_name = os.path.splitext(os.path.basename(image_path))[0]

    # Original annotation folder
    xml_path = os.path.join(
        "annotate",
        image_name + ".xml"
    )

    if os.path.exists(xml_path):
        return xml_path

    return None


# ============================================================
# CONVERT XML → YOLO
# ============================================================

def convert_xml(xml_path, image_path, label_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")

    image_width = int(size.find("width").text)
    image_height = int(size.find("height").text)

    labels = []

    for obj in root.findall("object"):

        class_name = obj.find("name").text.strip()

        if class_name not in CLASSES:
            continue

        bbox = obj.find("bndbox")

        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Convert to YOLO format
        x_center = ((xmin + xmax) / 2) / image_width
        y_center = ((ymin + ymax) / 2) / image_height

        width = (xmax - xmin) / image_width
        height = (ymax - ymin) / image_height

        class_id = CLASSES[class_name]

        labels.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    os.makedirs(os.path.dirname(label_path), exist_ok=True)

    with open(label_path, "w") as f:
        f.write("\n".join(labels))


# ============================================================
# PROCESS SPLIT
# ============================================================

def convert_split(split):

    image_dir = os.path.join(
        split,
        "images"
    )

    label_dir = os.path.join(
        split,
        "labels"
    )

    os.makedirs(label_dir, exist_ok=True)

    images = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    converted = 0
    missing_xml = 0

    for image_name in images:

        image_path = os.path.join(
            image_dir,
            image_name
        )

        xml_path = find_xml(image_path)

        if xml_path is None:
            print(
                f"WARNING: XML not found for {image_name}"
            )
            missing_xml += 1
            continue

        label_name = os.path.splitext(image_name)[0] + ".txt"

        label_path = os.path.join(
            label_dir,
            label_name
        )

        convert_xml(
            xml_path,
            image_path,
            label_path
        )

        converted += 1

    print(
        f"{split}: converted {converted} XML files"
    )

    if missing_xml:
        print(
            f"{split}: missing XML files = {missing_xml}"
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Starting YOLO conversion...\n")

    convert_split("train")
    convert_split("test")

    print("\nYOLO conversion complete!")

    print("\nClasses:")
    print("0 = person")
    print("1 = with_helmet")