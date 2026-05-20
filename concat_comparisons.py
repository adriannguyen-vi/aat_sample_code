import cv2
import os
import argparse
import glob
from pathlib import Path
import numpy as np

def draw_text_with_background(img, text, position, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1.0, text_color=(255, 255, 255), bg_color=(0, 0, 0), thickness=2):
    x, y = position
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Draw background rectangle for better text visibility
    cv2.rectangle(img, (x, y - text_h - 5), (x + text_w, y + baseline + 5), bg_color, -1)
    
    # Draw text
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness)
    return img

def process_directory(base_folder):
    cargo_folder = os.path.join(base_folder, 'cargo')
    detection_folder = os.path.join(base_folder, 'cargo_detection')
    non_floor_mask_folder = os.path.join(base_folder, 'non_floor_mask')
    output_folder = os.path.join(base_folder, 'comparison_result')

    if not os.path.isdir(cargo_folder) or not os.path.isdir(detection_folder) or not os.path.isdir(non_floor_mask_folder):
        return False

    print(f"Processing folder: {base_folder}")
    os.makedirs(output_folder, exist_ok=True)

    image_exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    cargo_images = []
    for ext in image_exts:
        cargo_images.extend(glob.glob(os.path.join(cargo_folder, ext)))
        cargo_images.extend(glob.glob(os.path.join(cargo_folder, ext.upper())))
    
    for c_img_path in cargo_images:
        filename = os.path.basename(c_img_path)
        d_img_path = os.path.join(detection_folder, filename)
        n_img_path = os.path.join(non_floor_mask_folder, filename)

        if not os.path.isfile(d_img_path):
            print(f"  Warning: Corresponding image missing in cargo_detection: {filename}")
            continue
            
        if not os.path.isfile(n_img_path):
            print(f"  Warning: Corresponding image missing in non_floor_mask: {filename}")
            continue

        # Load images
        img1 = cv2.imread(c_img_path)
        img2 = cv2.imread(d_img_path)
        img3 = cv2.imread(n_img_path)

        if img1 is None or img2 is None or img3 is None:
            print(f"  Error loading images for {filename}")
            continue

        # Resize img2 and img3 to match img1 height if necessary (keep side-by-side balanced)
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        h3, w3 = img3.shape[:2]

        if h1 != h2:
            new_w2 = int(w2 * (h1 / h2))
            img2 = cv2.resize(img2, (new_w2, h1))

        if h1 != h3:
            new_w3 = int(w3 * (h1 / h3))
            img3 = cv2.resize(img3, (new_w3, h1))
            
        if len(img3.shape) == 2:
            img3 = cv2.cvtColor(img3, cv2.COLOR_GRAY2BGR)

        # Calculate font scale and thickness based on image height for responsiveness
        font_scale = max(0.5, h1 / 1000.0)
        thickness = max(1, int(font_scale * 2))

        # Add text
        pos = (20, int(40 + 20 * font_scale))
        draw_text_with_background(img1, "cargo mask", pos, font_scale=font_scale, thickness=thickness)
        draw_text_with_background(img2, "cargo detection", pos, font_scale=font_scale, thickness=thickness)
        draw_text_with_background(img3, "non floor mask", pos, font_scale=font_scale, thickness=thickness)

        # Concatenate horizontally
        concat_img = cv2.hconcat([img1, img2, img3])

        # Save result
        out_path = os.path.join(output_folder, filename)
        cv2.imwrite(out_path, concat_img)
        print(f"  Saved {out_path}")

    return True

def main():
    parser = argparse.ArgumentParser(description="Concatenate cargo mask and cargo detection images side by side.")
    parser.add_argument("--input", type=str, default="data", help="Root folder to process. Can be the actual folder containing 'cargo'/'cargo_detection' or a parent directory containing multiple subdirectories.")
    args = parser.parse_args()

    root_path = Path(args.input)
    if not root_path.exists():
        print(f"Error: {args.input} does not exist.")
        return
    if not root_path.is_dir():
        print(f"Error: {args.input} is not a directory.")
        return

    # Check if the root path itself has the folders
    if process_directory(str(root_path)):
        pass
    else:
        processed_any = False
        for item in root_path.iterdir():
            if item.is_dir():
                if process_directory(str(item)):
                    processed_any = True
        
        if not processed_any:
            print(f"No 'cargo' and 'cargo_detection' directories found in {args.input} or its immediate subdirectories.")
            print("Please provide a path that contains these directories, e.g. --data-root my_archive/data")

if __name__ == "__main__":
    main()
