import os
import xml.etree.ElementTree as ET
from collections import Counter

XML_DIR = r"C:\Users\Admin\Desktop\ananth\annotate"

stats = Counter()

for xml_file in os.listdir(XML_DIR):

    if not xml_file.endswith(".xml"):
        continue

    root = ET.parse(os.path.join(XML_DIR, xml_file)).getroot()

    labels = {
        obj.findtext("name")
        for obj in root.findall("object")
    }

    has_person = "person" in labels
    has_helmet = "with_helmet" in labels

    if has_person and has_helmet:
        stats["person + helmet"] += 1
    elif has_person:
        stats["person only"] += 1
    elif has_helmet:
        stats["helmet only"] += 1

print("\n========== CLASS DISTRIBUTION ==========\n")

for key, value in stats.items():
    print(f"{key:20} : {value}")

print("\n========================================")