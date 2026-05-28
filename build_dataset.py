import os
import json
import random
import shutil
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = r"C:\Users\fivia\Downloads\new"

DATASETS = [
    {
        "name": "giraffe",
        "image_dir": os.path.join(BASE_DIR, "Giraffes"),
        "json_dir": os.path.join(BASE_DIR, "Giraffe_JSON"),
        "class_id": 0
    },
    {
        "name": "animal",
        "image_dir": os.path.join(BASE_DIR, "Other_Animals"),
        "json_dir": os.path.join(BASE_DIR, "Other_Animals_JSON"),
        "class_id": 1
    },
    {
        "name": "human",
        "image_dir": os.path.join(BASE_DIR, "Human_activities"),
        "json_dir": os.path.join(BASE_DIR, "Human_activities_JSON"),
        "class_id": 2
    }
]

OUTPUT_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_RATIO = 0.8

SUPPORTED_FORMATS = (
    ".jpg",
    ".jpeg",
    ".png"
)

# =========================================================
# CREATE YOLO DIRECTORY STRUCTURE
# =========================================================

for split in ["train", "val"]:

    os.makedirs(
        os.path.join(OUTPUT_DIR, "images", split),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(OUTPUT_DIR, "labels", split),
        exist_ok=True
    )

# =========================================================
# COLLECT ALL VALID FILES
# =========================================================

all_items = []

print("\n======================================")
print("SCANNING DATASETS")
print("======================================")

for dataset in DATASETS:

    image_dir = dataset["image_dir"]
    json_dir = dataset["json_dir"]
    class_id = dataset["class_id"]

    images = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith(SUPPORTED_FORMATS)
    ]

    print(f"\nFound {len(images)} images in {dataset['name']}")

    for image_name in images:

        image_path = os.path.join(
            image_dir,
            image_name
        )

        json_name = f"{Path(image_name).stem}.json"

        json_path = os.path.join(
            json_dir,
            json_name
        )

        # Skip missing JSON
        if not os.path.exists(json_path):

            print(f"Missing JSON: {json_name}")

            continue

        all_items.append({
            "image_path": image_path,
            "json_path": json_path,
            "class_id": class_id
        })

# =========================================================
# SHUFFLE + SPLIT DATA
# =========================================================

random.shuffle(all_items)

split_index = int(
    len(all_items) * TRAIN_RATIO
)

train_items = all_items[:split_index]
val_items = all_items[split_index:]

print("\n======================================")
print(f"TRAIN IMAGES: {len(train_items)}")
print(f"VAL IMAGES:   {len(val_items)}")
print("======================================")

# =========================================================
# PROCESS FUNCTION
# =========================================================

def process_items(items, split):

    success_count = 0
    skipped_count = 0

    for idx, item in enumerate(items):

        image_path = item["image_path"]
        json_path = item["json_path"]
        forced_class_id = item["class_id"]

        image_name = os.path.basename(image_path)

        # Unique filename
        output_name = f"{split}_{idx}_{image_name}"

        output_image_path = os.path.join(
            OUTPUT_DIR,
            "images",
            split,
            output_name
        )

        output_label_path = os.path.join(
            OUTPUT_DIR,
            "labels",
            split,
            f"{Path(output_name).stem}.txt"
        )

        try:

            # =================================================
            # COPY IMAGE
            # =================================================

            shutil.copy(
                image_path,
                output_image_path
            )

            # =================================================
            # LOAD JSON
            # =================================================

            with open(
                json_path,
                "r",
                encoding="utf-8"
            ) as f:

                data = json.load(f)

            # =================================================
            # SUPPORT MULTIPLE JSON FORMATS
            # =================================================

            if "predictions" in data:

                root = data["predictions"]

            elif "model_output" in data:

                root = data["model_output"]

            else:

                print(
                    f"Skipping unknown JSON format: "
                    f"{json_path}"
                )

                skipped_count += 1

                continue

            # =================================================
            # VALIDATE STRUCTURE
            # =================================================

            if "image" not in root:

                print(
                    f"Missing image info: "
                    f"{json_path}"
                )

                skipped_count += 1

                continue

            if "predictions" not in root:

                print(
                    f"Missing predictions: "
                    f"{json_path}"
                )

                skipped_count += 1

                continue

            image_width = root["image"]["width"]
            image_height = root["image"]["height"]

            predictions = root["predictions"]

            # =================================================
            # SKIP EMPTY PREDICTIONS
            # =================================================

            if len(predictions) == 0:

                print(
                    f"Skipping empty predictions: "
                    f"{json_path}"
                )

                skipped_count += 1

                continue

            yolo_lines = []

            # =================================================
            # CONVERT TO YOLO FORMAT
            # =================================================

            for pred in predictions:

                x = pred["x"]
                y = pred["y"]

                width = pred["width"]
                height = pred["height"]

                # Normalize
                x_center = x / image_width
                y_center = y / image_height

                w = width / image_width
                h = height / image_height

                line = (
                    f"{forced_class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{w:.6f} "
                    f"{h:.6f}"
                )

                yolo_lines.append(line)

            # =================================================
            # SAVE LABEL FILE
            # =================================================

            with open(
                output_label_path,
                "w"
            ) as f:

                f.write(
                    "\n".join(yolo_lines)
                )

            success_count += 1

            print(
                f"[{split}] "
                f"{output_name}"
            )

        except Exception as e:

            skipped_count += 1

            print(
                f"\nERROR processing:"
            )

            print(image_name)

            print(str(e))

    # =====================================================
    # SPLIT SUMMARY
    # =====================================================

    print("\n--------------------------------------")
    print(f"{split.upper()} SUMMARY")
    print("--------------------------------------")
    print(f"Processed : {success_count}")
    print(f"Skipped   : {skipped_count}")

# =========================================================
# PROCESS TRAIN DATA
# =========================================================

print("\n======================================")
print("BUILDING TRAIN DATASET")
print("======================================")

process_items(
    train_items,
    "train"
)

# =========================================================
# PROCESS VALIDATION DATA
# =========================================================

print("\n======================================")
print("BUILDING VALIDATION DATASET")
print("======================================")

process_items(
    val_items,
    "val"
)

# =========================================================
# CREATE YAML FILE
# =========================================================

yaml_content = f"""
path: {OUTPUT_DIR}

train: images/train
val: images/val

names:
  0: giraffe
  1: animal
  2: human
"""

yaml_path = os.path.join(
    OUTPUT_DIR,
    "data.yaml"
)

with open(
    yaml_path,
    "w"
) as f:

    f.write(yaml_content)

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n======================================")
print("DATASET BUILD COMPLETE")
print("======================================")

print(f"\nDataset saved at:")
print(OUTPUT_DIR)

print(f"\nYAML file:")
print(yaml_path)

print("\nClasses:")
print("0 = giraffe")
print("1 = animal")
print("2 = human")

print("\nREADY FOR YOLO TRAINING")
print("======================================")