import json
import pandas as pd
from pathlib import Path
import argparse

def process_coco(coco_json, output_csv, images_dir=None):
    # Load COCO JSON
    with open(coco_json, "r") as f:
        data = json.load(f)

    # Map category_id → category_name
    categories = {c["id"]: c["name"] for c in data["categories"]}

    rows = []
    for img in data["images"]:
        img_id = img["id"]
        img_name = img["file_name"]

        # Add base path if provided
        if images_dir:
            img_path = str(Path(images_dir) / img_name)
        else:
            img_path = img_name

        # Find all annotations for this image
        anns = [a for a in data.get("annotations", []) if a["image_id"] == img_id]

        if anns:
            for ann in anns:
                label = categories[ann["category_id"]]
                rows.append([img_path, label])
        else:
            # If no annotation, skip (or label as 'unknown')
            print(f"⚠️ No annotation for {img_name}, skipping...")

    # Save to CSV
    df = pd.DataFrame(rows, columns=["image", "label"])
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved {len(df)} samples to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", type=str, required=True, help="Path to _annotations.coco.json")
    parser.add_argument("--out", type=str, default="dataset.csv", help="Output CSV filename")
    parser.add_argument("--images", type=str, default=None, help="Base directory of images")
    args = parser.parse_args()

    process_coco(args.coco, args.out, args.images)
