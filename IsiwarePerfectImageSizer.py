# -*- coding: utf-8 -*-
# point IsiwarePerfectImageResizer
import os
import time
import sys
from PIL import Image

def process_single_image(image_path):
    try:
        with Image.open(image_path) as img:
            resized_img = img.resize((256, 256))
            output_dir = os.path.dirname(image_path)
            
            # Split filename and extension, then format with custom suffix and short timestamp
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            short_timestamp = int(time.time())
            new_filename = f"{base_name}IsiWarePerfectImageSizer_{short_timestamp}.png"
            output_path = os.path.join(output_dir, new_filename)
            
            resized_img.save(output_path)
            
            pixel_data = list(resized_img.getdata())
            grid_array = [pixel_data[i * 256:(i + 1) * 256] for i in range(256)]
            return grid_array
    except Exception:
        sys.exit(1)

def run_pydroid_selection():
    pydroid_docs_path = "/storage/emulated/0/Documents/Pydroid3"
    if not os.path.exists(pydroid_docs_path):
        pydroid_docs_path = os.path.expanduser("~/Documents")
        if not os.path.exists(pydroid_docs_path):
            pydroid_docs_path = "."
            
    try:
        all_files = os.listdir(pydroid_docs_path)
        png_files = [f for f in all_files if f.lower().endswith('.png')]
    except Exception:
        sys.exit(1)

    if png_files:
        for idx, filename in enumerate(png_files):
            print(f"[{idx}] {filename}")
    else:
        sys.exit(1)

    user_input = input("Selection: ").strip()
    if not user_input or not user_input.isdigit():
        sys.exit(1)
        
    idx = int(user_input)
    if 0 <= idx < len(png_files):
        target_path = os.path.join(pydroid_docs_path, png_files[idx])
        process_single_image(target_path)
    else:
        sys.exit(1)

if __name__ == "__main__":
    run_pydroid_selection()
